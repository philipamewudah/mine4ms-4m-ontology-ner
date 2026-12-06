"""Training loops for Stage A (domain-adaptive pretraining) and Stage B (4M fine-tuning)."""
from __future__ import annotations

import json
import logging
import math
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

from .data.labels import encode_record, tags_to_spans
from .evaluate import evaluate
from .masking import HybridMaskingCollator
from .models.pretrain import StageAModel
from .models.tagger import FourMTagger

log = logging.getLogger(__name__)


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ------------------------------ Stage A ------------------------------

def train_stage_a(texts: list[str], tokenizer, lexicon, cfg, backbone: str | torch.nn.Module,
                  out_dir: str | Path, seed: int = 42, random_only: bool = False) -> dict:
    """random_only=True is the no-taxonomy baseline: plain random-token masking with the full
    budget, no lexicon spans, no "none" spans and no span-domain head."""
    sa = cfg.stage_a
    dev = device()
    if random_only:
        lexicon = None
    elif lexicon is None:
        raise ValueError("Hybrid masking needs a lexicon; use random_only=True for the no-taxonomy baseline")
    span_share = 0.0 if random_only else sa.span_mask_share
    n_none = 0 if random_only else sa.none_span_examples
    use_span_head = bool(sa.span_head) and not random_only
    coll = HybridMaskingCollator(tokenizer, lexicon, cfg.model.max_length, sa.mask_prob, span_share,
                                 n_none, seed=seed)
    encoded = [coll.encode(t) for t in texts if t and t.strip()]
    n_lex = sum(len(e["lex_tok_spans"]) for e in encoded)
    n_trunc = sum(len(e["input_ids"]) >= cfg.model.max_length for e in encoded)
    loader = DataLoader(encoded, batch_size=sa.batch_size, shuffle=True, collate_fn=coll,
                        generator=torch.Generator().manual_seed(seed))
    model = StageAModel(backbone, span_head=use_span_head, span_loss_weight=sa.span_loss_weight).to(dev)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=sa.lr,
                            weight_decay=sa.weight_decay)
    steps = max(1, len(loader) * sa.epochs)
    sched = get_linear_schedule_with_warmup(opt, int(sa.warmup_ratio * steps), steps)
    history = []
    model.train()
    for epoch in range(sa.epochs):
        agg = Counter()
        for batch in tqdm(loader, desc=f"stage A epoch {epoch + 1}", leave=False):
            batch = {k: v.to(dev) for k, v in batch.items()}
            out = model(**batch)
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), sa.grad_clip)
            opt.step(); sched.step(); opt.zero_grad()
            agg["loss"] += float(out["loss"].detach()); agg["mlm"] += float(out["loss_mlm"])
            agg["span"] += float(out["loss_span"]); agg["n"] += 1
        row = {"epoch": epoch + 1, **{k: agg[k] / max(1, agg["n"]) for k in ("loss", "mlm", "span")}}
        history.append(row)
        log.info("Stage A %s", row)
    out_dir = Path(out_dir)
    model.save_backbone(out_dir / "backbone", tokenizer)
    report = {"masking_mode": "random (no taxonomy)" if random_only else "hybrid (random + 4M lexicon spans)",
              "lexicon_version": getattr(lexicon, "version", None), "lexicon_terms": len(lexicon) if lexicon else 0,
              "span_head": use_span_head, "mask_prob": sa.mask_prob, "span_mask_share": span_share,
              "texts": len(encoded), "texts_truncated": n_trunc, "lexicon_spans_found": n_lex,
              "history": history}
    (out_dir / "stage_a_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


# ------------------------------ Stage B ------------------------------

class TaggerCollator:
    def __init__(self, pad_id: int, n_labels: int):
        self.pad = pad_id
        self.k = n_labels

    def __call__(self, feats: list[dict]) -> dict:
        L = max(len(f["input_ids"]) for f in feats)
        C = max(1, max(f["crf_len"] for f in feats))
        out = {"input_ids": [], "attention_mask": [], "token_type_ids": [], "crf_mask": [], "tags": [], "weight": []}
        for f in feats:
            n = len(f["input_ids"])
            out["input_ids"].append(f["input_ids"] + [self.pad] * (L - n))
            out["attention_mask"].append(f["attention_mask"] + [0] * (L - n))
            out["token_type_ids"].append(list(f["token_type_ids"]) + [0] * (L - n))
            out["crf_mask"].append([True] * f["crf_len"] + [False] * (C - f["crf_len"]))
            out["tags"].append([t + [0] * (C - len(t)) for t in f["tags"]])
            out["weight"].append(f["weight"])
        batch = {k: torch.tensor(v) for k, v in out.items()}
        batch["weight"] = batch["weight"].float()
        batch["meta"] = [{"id": f["id"], "offsets": f["offsets"], "crf_len": f["crf_len"]} for f in feats]
        return batch


def m_weights(records: list[dict], labels, power: float) -> torch.Tensor:
    gold = [r for r in records if r.get("source") != "silver"]
    c = Counter(s["label"] for r in (gold or records) for s in r["spans"])   # silver-only: weight by silver
    counts = torch.tensor([max(1, c.get(m, 0)) for m in labels], dtype=torch.float)
    w = (counts.max() / counts) ** power
    return w / w.mean()


def predict_records(model: FourMTagger, tokenizer, records: list[dict], cfg, batch_size: int = 32) -> list[dict]:
    dev = next(model.parameters()).device
    labels = model.labels
    feats = [encode_record(tokenizer, r, labels, cfg.model.max_length, cfg.data.use_thread_context) for r in records]
    coll = TaggerCollator(tokenizer.pad_token_id, len(labels))
    by_id = {r["id"]: r for r in records}
    results = []
    model.eval()
    for i in range(0, len(feats), batch_size):
        batch = coll(feats[i: i + batch_size])
        meta = batch.pop("meta")
        batch = {k: v.to(dev) for k, v in batch.items()}
        paths, probs = model.predict(batch)
        for b, mt in enumerate(meta):
            rec = by_id[mt["id"]]
            spans = []
            for k, m in enumerate(labels):
                tags = paths[k][b]
                tag_prob = [float(probs[k][b, j, tags[j]]) for j in range(len(tags))]
                spans += tags_to_spans(tags, mt["offsets"], rec["text"], m, tag_prob)
            results.append({"id": mt["id"], "text": rec["text"], "context": rec.get("context"), "spans": spans,
                            "timestamp": rec.get("timestamp"), "source": rec.get("source"),
                            "nursing_home": rec.get("nursing_home"), "resident_id": rec.get("resident_id")})
    return results


def train_stage_b(train_recs: list[dict], dev_recs: list[dict], tokenizer, cfg, init_from: str,
                  out_dir: str | Path, seed: int = 42) -> dict:
    sb = cfg.stage_b
    labels = tuple(cfg.labels)
    dev = device()
    model = FourMTagger.from_pretrained_backbone(
        init_from, labels, shared_layers=sb.shared_layers, lora_rank=sb.lora_rank, lora_alpha=sb.lora_alpha,
        lora_dropout=sb.lora_dropout, lora_targets=tuple(sb.lora_targets),
        freeze_embeddings=sb.freeze_embeddings).to(dev)
    feats = [encode_record(tokenizer, r, labels, cfg.model.max_length, cfg.data.use_thread_context) for r in train_recs]
    lost = sum(f["lost_spans"] for f in feats)
    coll = TaggerCollator(tokenizer.pad_token_id, len(labels))
    loader = DataLoader(feats, batch_size=sb.batch_size, shuffle=True, collate_fn=coll,
                        generator=torch.Generator().manual_seed(seed))
    mw = m_weights(train_recs, labels, sb.m_weight_power).to(dev)
    opt = torch.optim.AdamW(model.param_groups(sb.lr, sb.lora_lr, sb.head_lr, sb.weight_decay))
    steps = max(1, len(loader) * sb.epochs)
    sched = get_linear_schedule_with_warmup(opt, int(sb.warmup_ratio * steps), steps)
    out_dir = Path(out_dir)
    best, bad, history = -1.0, 0, []
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    log.info("Stage B trainable parameters: %d / %d", n_train, n_total)
    for epoch in range(sb.epochs):
        model.train()
        agg = Counter()
        for batch in tqdm(loader, desc=f"stage B epoch {epoch + 1}", leave=False):
            batch.pop("meta")
            batch = {k: v.to(dev) for k, v in batch.items()}
            loss, per_m = model.loss(batch, mw, sb.loss, sb.focal_gamma)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], sb.grad_clip)
            opt.step(); sched.step(); opt.zero_grad()
            agg["loss"] += float(loss.detach()); agg["n"] += 1
        preds = predict_records(model, tokenizer, dev_recs, cfg) if dev_recs else []
        metrics = evaluate(dev_recs, preds, n_boot=0, labels=labels) if dev_recs else None
        score = metrics["strict"]["micro"]["f1"] if metrics else -agg["loss"]
        row = {"epoch": epoch + 1, "train_loss": agg["loss"] / max(1, agg["n"]),
               "dev_strict_micro_f1": metrics["strict"]["micro"]["f1"] if metrics else None,
               "dev_partial_micro_f1": metrics["partial"]["micro"]["f1"] if metrics else None}
        history.append(row)
        log.info("Stage B %s", row)
        if score > best + 1e-6:
            best, bad = score, 0
            model.save(out_dir / "best", tokenizer)
        else:
            bad += 1
            if bad >= sb.early_stopping_patience:
                log.info("Early stopping at epoch %d", epoch + 1)
                break
    report = {"train_messages": len(train_recs), "dev_messages": len(dev_recs),
              "silver_messages": sum(1 for r in train_recs if r.get("source") == "silver"),
              "spans_lost_to_truncation": lost, "m_weights": dict(zip(labels, mw.tolist())),
              "trainable_params": n_train, "total_params": n_total, "best_dev_score": best,
              "history": history}
    (out_dir / "stage_b_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
