"""Stage B tagger: shared fine-tuned lower layers, frozen upper layers with per-M LoRA, 4 CRF heads.

Forward pass: embeddings -> layers 1..k (shared, trainable) -> for each M: layers k+1..12 with
that M's LoRA adapter active (backbone weights frozen) -> Linear -> CRF over segment-A tokens.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import torch
from torch import nn
from transformers import AutoConfig, AutoModel

from .crf import CRF
from .lora import MultiLoRALinear, set_active_adapter

log = logging.getLogger(__name__)


def _attention_mask(bert, attention_mask, embeddings):
    """Build the mask the encoder layers expect, across transformers v4 and v5."""
    if hasattr(bert, "_create_attention_masks"):
        try:
            mask, _ = bert._create_attention_masks(attention_mask=attention_mask, encoder_attention_mask=None,
                                                   embedding_output=embeddings, encoder_hidden_states=None,
                                                   cache=None)
            return mask
        except TypeError as exc:
            if not getattr(bert, "_m4m_mask_warned", False):
                log.warning("transformers' _create_attention_masks rejected the call (%s); using "
                            "get_extended_attention_mask instead", exc)
                bert._m4m_mask_warned = True
    return bert.get_extended_attention_mask(attention_mask, attention_mask.shape)


def _run_layer(layer, hidden, mask):
    out = layer(hidden, attention_mask=mask)
    return out[0] if isinstance(out, (tuple, list)) else out


class FourMTagger(nn.Module):
    def __init__(self, bert: nn.Module, labels: tuple[str, ...], shared_layers: int = 8, lora_rank: int = 8,
                 lora_alpha: float = 16, lora_dropout: float = 0.05, lora_targets=("query", "value"),
                 freeze_embeddings: bool = False, dropout: float = 0.1):
        super().__init__()
        self.bert = bert
        self.labels = tuple(labels)
        self.hparams = dict(labels=list(labels), shared_layers=shared_layers, lora_rank=lora_rank,
                            lora_alpha=lora_alpha, lora_dropout=lora_dropout, lora_targets=list(lora_targets),
                            freeze_embeddings=freeze_embeddings, dropout=dropout)
        layers = bert.encoder.layer
        if not 0 < shared_layers < len(layers):
            raise ValueError(f"shared_layers must be between 1 and {len(layers) - 1}")
        self.shared_layers = shared_layers
        for layer in layers[shared_layers:]:
            for p in layer.parameters():
                p.requires_grad = False
            attn = layer.attention.self
            for name in lora_targets:
                setattr(attn, name, MultiLoRALinear(getattr(attn, name), list(labels), lora_rank,
                                                    lora_alpha, lora_dropout))
        if getattr(bert, "pooler", None) is not None:
            for p in bert.pooler.parameters():
                p.requires_grad = False
        if freeze_embeddings:
            for p in bert.embeddings.parameters():
                p.requires_grad = False
        hidden = bert.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.heads = nn.ModuleList([nn.Linear(hidden, 3) for _ in labels])
        self.crfs = nn.ModuleList([CRF(3) for _ in labels])

    def emissions(self, input_ids, attention_mask, token_type_ids=None) -> list[torch.Tensor]:
        """Per-M emissions over positions 1..L-1 (the [CLS] position is dropped)."""
        emb = self.bert.embeddings(input_ids=input_ids, token_type_ids=token_type_ids)
        mask = _attention_mask(self.bert, attention_mask, emb)
        h = emb
        layers = self.bert.encoder.layer
        for layer in layers[: self.shared_layers]:
            h = _run_layer(layer, h, mask)
        outs = []
        for m in self.labels:
            set_active_adapter(self, m)
            hm = h
            for layer in layers[self.shared_layers:]:
                hm = _run_layer(layer, hm, mask)
            outs.append(self.heads[self.labels.index(m)](self.dropout(hm))[:, 1:, :])
        set_active_adapter(self, None)
        return outs

    def loss(self, batch: dict, m_weights: torch.Tensor, mode: str = "weighted", gamma: float = 2.0):
        ems = self.emissions(batch["input_ids"], batch["attention_mask"], batch.get("token_type_ids"))
        crf_mask = batch["crf_mask"]
        L = crf_mask.size(1)
        total, per_m = 0.0, {}
        for k, em in enumerate(ems):
            em = em[:, :L]
            nll = self.crfs[k].nll(em, batch["tags"][:, k, :L], crf_mask)
            if mode == "focal":
                p = torch.exp(-nll.detach()).clamp(max=1.0)
                nll = ((1 - p) ** gamma) * nll
            lm = (nll * batch["weight"]).sum() / batch["weight"].sum().clamp(min=1e-6)
            per_m[self.labels[k]] = float(lm.detach())
            total = total + m_weights[k] * lm
        return total, per_m

    @torch.no_grad()
    def predict(self, batch: dict, with_marginals: bool = True):
        ems = self.emissions(batch["input_ids"], batch["attention_mask"], batch.get("token_type_ids"))
        crf_mask = batch["crf_mask"]
        L = crf_mask.size(1)
        paths, probs = [], []
        for k, em in enumerate(ems):
            em = em[:, :L]
            paths.append(self.crfs[k].decode(em, crf_mask))
            if with_marginals:
                probs.append(self.crfs[k].marginals(em, crf_mask))
        return paths, probs

    def param_groups(self, lr: float, lora_lr: float, head_lr: float, weight_decay: float):
        lora, head, backbone = [], [], []
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if "lora_" in n:
                lora.append(p)
            elif n.startswith(("heads.", "crfs.")):
                head.append(p)
            else:
                backbone.append(p)
        return [{"params": backbone, "lr": lr, "weight_decay": weight_decay},
                {"params": lora, "lr": lora_lr, "weight_decay": 0.0},
                {"params": head, "lr": head_lr, "weight_decay": 0.0}]

    # ----- persistence -----
    def save(self, path: str | Path, tokenizer=None) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.bert.config.save_pretrained(path)
        torch.save(self.state_dict(), path / "tagger.pt")
        (path / "tagger_config.json").write_text(json.dumps(self.hparams, indent=2), encoding="utf-8")
        if tokenizer is not None:
            tokenizer.save_pretrained(path)

    @classmethod
    def load(cls, path: str | Path, map_location="cpu") -> "FourMTagger":
        path = Path(path)
        hp = json.loads((path / "tagger_config.json").read_text(encoding="utf-8"))
        config = AutoConfig.from_pretrained(path)
        bert = AutoModel.from_config(config, add_pooling_layer=False)
        model = cls(bert, tuple(hp.pop("labels")), **hp)
        model.load_state_dict(torch.load(path / "tagger.pt", map_location=map_location))
        return model

    @classmethod
    def from_pretrained_backbone(cls, path: str, labels, **kw) -> "FourMTagger":
        bert = AutoModel.from_pretrained(path, add_pooling_layer=False)
        return cls(bert, tuple(labels), **kw)
