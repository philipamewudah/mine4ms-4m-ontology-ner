"""Stage A model: masked language model + optional span-domain head (4 Ms + none)."""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from transformers import AutoModelForMaskedLM

from .. import LABELS


class StageAModel(nn.Module):
    def __init__(self, backbone: str | nn.Module, span_head: bool = True, span_loss_weight: float = 0.5):
        super().__init__()
        self.mlm = AutoModelForMaskedLM.from_pretrained(backbone) if isinstance(backbone, (str, Path)) else backbone
        hidden = self.mlm.config.hidden_size
        self.span_loss_weight = span_loss_weight
        self.span_head = nn.Sequential(nn.Dropout(0.1), nn.Linear(hidden, hidden), nn.GELU(),
                                       nn.Linear(hidden, len(LABELS) + 1)) if span_head else None

    def forward(self, input_ids, attention_mask, token_type_ids, labels,
                span_batch=None, span_index=None, span_label=None):
        out = self.mlm(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
                       labels=labels, output_hidden_states=self.span_head is not None)
        loss_mlm = out.loss
        loss_span = torch.zeros((), device=input_ids.device)
        if self.span_head is not None and span_index is not None and span_index.numel():
            h = out.hidden_states[-1]                              # [B, L, H]
            valid = span_index >= 0
            idx = span_index.clamp(min=0)
            gathered = h[span_batch.unsqueeze(1).expand_as(idx), idx]   # [S, W, H]
            pooled = (gathered * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True).clamp(min=1)
            loss_span = nn.functional.cross_entropy(self.span_head(pooled), span_label)
        loss = loss_mlm + self.span_loss_weight * loss_span
        return {"loss": loss, "loss_mlm": loss_mlm.detach(), "loss_span": loss_span.detach()}

    def save_backbone(self, path: str | Path, tokenizer=None) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.mlm.save_pretrained(path)
        if tokenizer is not None:
            tokenizer.save_pretrained(path)
        if self.span_head is not None:
            torch.save(self.span_head.state_dict(), path / "span_head.pt")
