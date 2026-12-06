"""Leave-one-facility-out (LOFO) sensitivity analysis for Stage B.

For each nursing home f: test = all gold messages from f; the remaining facilities are split
into train/dev (grouped by resident, stratified by M); Stage B is trained from the same initial
backbone and evaluated on f. The main resident-grouped split is not used or modified.

Caveat to report: if the initial backbone is the Stage A checkpoint, Stage A saw the gold
train/dev texts as unlabelled text, which can include texts from the held-out facility. Run
once with `--init base` to measure that effect.
"""
from __future__ import annotations

import csv
import json
import logging
import shutil
import statistics
from collections import Counter
from pathlib import Path

from .data.splits import _fold, drop_test_context
from .evaluate import evaluate
from .models.tagger import FourMTagger
from .training import device, predict_records, train_stage_b

log = logging.getLogger(__name__)


def facility_folds(gold: list[dict], min_test: int, facilities: list[str] | None = None) -> tuple[list[str], dict]:
    counts = Counter(r.get("nursing_home") for r in gold)
    missing = counts.pop(None, 0)
    keep = sorted(f for f, n in counts.items() if n >= min_test and (not facilities or f in facilities))
    skipped = {f: n for f, n in counts.items() if f not in keep and (not facilities or f in facilities)}
    return keep, {"messages_without_facility": missing, "skipped_small_facilities": skipped,
                  "messages_by_facility": dict(sorted(counts.items()))}


def _row(fac: str, res: dict, labels) -> dict:
    row = {"facility": fac, "test_messages": res["n_messages"]}
    for mode in ("strict", "partial"):
        for m in list(labels) + ["micro"]:
            row[f"{mode}_{m}_f1"] = res[mode][m]["f1"]
            if m != "micro":
                row[f"{m}_support"] = res["strict"][m]["support"]
        row[f"{mode}_macro_f1"] = res[mode]["macro"]["f1"]
    return row


def _spread(values: list[float]) -> dict:
    return {"mean": statistics.fmean(values), "sd": statistics.stdev(values) if len(values) > 1 else 0.0,
            "median": statistics.median(values), "min": min(values), "max": max(values)}


def run_lofo(gold: list[dict], tokenizer, cfg, init_from: str, out_dir: str | Path,
             facilities: list[str] | None = None, silver: list[dict] | None = None,
             keep_models: bool = False, init_label: str = "") -> dict:
    lc = cfg.lofo
    labels = tuple(cfg.labels)
    out_dir = Path(out_dir)
    folds, info = facility_folds(gold, lc.min_test_messages, facilities)
    if not folds:
        raise ValueError(f"No facility has >= {lc.min_test_messages} gold messages with a known nursing home")
    rows, all_preds, all_test = [], [], []
    for k, fac in enumerate(folds):
        log.info("LOFO fold %d/%d: holding out %s", k + 1, len(folds), fac)
        test = [r for r in gold if r.get("nursing_home") == fac]
        rest = [r for r in gold if r.get("nursing_home") not in (fac, None)]
        tr_idx, dev_idx = _fold(rest, lc.dev_size, cfg.seed + 1)
        train, dev = [rest[i] for i in tr_idx], [rest[i] for i in dev_idx]
        train, _ = drop_test_context(train, test)
        dev, _ = drop_test_context(dev, test)
        test_res = {r.get("resident_id") for r in test if r.get("resident_id")}
        leaked = {r.get("resident_id") for r in train + dev if r.get("resident_id")} & test_res
        if silver:
            train += drop_test_context([s for s in silver if s.get("nursing_home") != fac], test)[0]
        fold_dir = out_dir / f"fold_{fac}"
        rep_b = train_stage_b(train, dev, tokenizer, cfg, init_from, fold_dir, cfg.seed)
        model = FourMTagger.load(fold_dir / "best").to(device())
        preds = predict_records(model, tokenizer, test, cfg)
        res = evaluate(test, preds, lc.bootstrap_samples, cfg.evaluate.ci, labels, cfg.seed)
        res.update(facility=fac, train_messages=len(train), dev_messages=len(dev),
                   residents_in_both_train_and_test=len(leaked), best_dev_score=rep_b["best_dev_score"])
        (fold_dir / "metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        rows.append(_row(fac, res, labels))
        all_preds += preds
        all_test += test
        if not keep_models:
            shutil.rmtree(fold_dir / "best", ignore_errors=True)
        del model

    pooled = evaluate(all_test, all_preds, lc.bootstrap_samples, cfg.evaluate.ci, labels, cfg.seed)
    metric_cols = [c for c in rows[0] if c.endswith("_f1")]
    summary = {
        "init_from": init_label or init_from, "folds": len(rows), **info,
        "across_facilities": {c: _spread([r[c] for r in rows]) for c in metric_cols},
        "pooled": {mode: {m: pooled[mode][m] for m in list(labels) + ["micro", "macro"]}
                   for mode in ("strict", "partial")},
        "note": "across_facilities summarizes per-fold F1 (each facility counts once); pooled sums "
                "span counts over all held-out facilities. Folds with no support for an M report F1 = 0 "
                "for that M; check the *_support columns before averaging per-M scores.",
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "lofo_by_facility.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out_dir / "lofo_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def by_facility(gold: list[dict], preds: list[dict], labels) -> dict:
    """Per-facility F1 on an existing prediction file (e.g. the main test split)."""
    out = {}
    for fac in sorted({r.get("nursing_home") or "unknown" for r in gold}):
        sub = [r for r in gold if (r.get("nursing_home") or "unknown") == fac]
        ids = {r["id"] for r in sub}
        res = evaluate(sub, [p for p in preds if p["id"] in ids], 0, labels=labels)
        out[fac] = {"messages": len(sub), "strict_micro_f1": res["strict"]["micro"]["f1"],
                    "partial_micro_f1": res["partial"]["micro"]["f1"],
                    **{f"strict_{m}_f1": res["strict"][m]["f1"] for m in labels}}
    return out
