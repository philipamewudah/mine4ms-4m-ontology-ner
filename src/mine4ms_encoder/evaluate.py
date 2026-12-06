"""Span-level evaluation per M: strict (exact offsets) and partial (any overlap, one-to-one),
with message-level bootstrap confidence intervals."""
from __future__ import annotations

import numpy as np

from . import LABELS


def _match_counts(gold: list[dict], pred: list[dict], partial: bool) -> tuple[int, int, int]:
    if not partial:
        g = {(s["start"], s["end"]) for s in gold}
        p = {(s["start"], s["end"]) for s in pred}
        tp = len(g & p)
        return tp, len(p) - tp, len(g) - tp
    pairs = []
    for i, gs in enumerate(gold):
        for j, ps in enumerate(pred):
            ov = min(gs["end"], ps["end"]) - max(gs["start"], ps["start"])
            if ov > 0:
                pairs.append((ov, i, j))
    used_g, used_p, tp = set(), set(), 0
    for ov, i, j in sorted(pairs, reverse=True):
        if i not in used_g and j not in used_p:
            used_g.add(i); used_p.add(j); tp += 1
    return tp, len(pred) - tp, len(gold) - tp


def per_message_counts(gold_recs: list[dict], pred_by_id: dict[str, list[dict]], labels=LABELS) -> np.ndarray:
    """Array [n_messages, n_labels, 2 (strict/partial), 3 (tp/fp/fn)]."""
    arr = np.zeros((len(gold_recs), len(labels), 2, 3), dtype=np.int64)
    for i, r in enumerate(gold_recs):
        preds = pred_by_id.get(r["id"], [])
        for k, m in enumerate(labels):
            g = [s for s in r["spans"] if s["label"] == m]
            p = [s for s in preds if s["label"] == m]
            arr[i, k, 0] = _match_counts(g, p, partial=False)
            arr[i, k, 1] = _match_counts(g, p, partial=True)
    return arr


def _prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def summarize(counts: np.ndarray, labels=LABELS) -> dict:
    tot = counts.sum(0)                                  # [labels, 2, 3]
    res = {}
    for mi, mode in enumerate(("strict", "partial")):
        per = {}
        for k, m in enumerate(labels):
            tp, fp, fn = tot[k, mi]
            p, r, f = _prf(tp, fp, fn)
            per[m] = {"precision": p, "recall": r, "f1": f, "support": int(tp + fn)}
        tp, fp, fn = tot[:, mi].sum(0)
        p, r, f = _prf(tp, fp, fn)
        per["micro"] = {"precision": p, "recall": r, "f1": f, "support": int(tp + fn)}
        per["macro"] = {"f1": float(np.mean([per[m]["f1"] for m in labels]))}
        res[mode] = per
    return res


def bootstrap(counts: np.ndarray, n: int = 1000, ci: float = 0.95, seed: int = 0, labels=LABELS) -> dict:
    rng = np.random.default_rng(seed)
    keys = [(mode, m) for mode in ("strict", "partial") for m in list(labels) + ["micro", "macro"]]
    samples = {k: [] for k in keys}
    N = counts.shape[0]
    for _ in range(n):
        s = summarize(counts[rng.integers(0, N, N)], labels)
        for mode, m in keys:
            samples[(mode, m)].append(s[mode][m]["f1"])
    lo, hi = (1 - ci) / 2, 1 - (1 - ci) / 2
    out = {}
    for (mode, m), v in samples.items():
        out.setdefault(mode, {})[m] = {"f1_ci_low": float(np.quantile(v, lo)), "f1_ci_high": float(np.quantile(v, hi))}
    return out


def evaluate(gold_recs: list[dict], predictions: list[dict], n_boot: int = 1000, ci: float = 0.95,
             labels=LABELS, seed: int = 0) -> dict:
    pred_by_id: dict[str, list[dict]] = {}
    for p in predictions:
        pred_by_id.setdefault(p["id"], []).extend(p["spans"])
    counts = per_message_counts(gold_recs, pred_by_id, labels)
    res = summarize(counts, labels)
    if n_boot:
        cis = bootstrap(counts, n_boot, ci, seed, labels)
        for mode in res:
            for m in res[mode]:
                res[mode][m].update(cis[mode][m])
    res["n_messages"] = len(gold_recs)
    return res
