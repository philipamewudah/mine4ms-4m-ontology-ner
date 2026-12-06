"""Automatic lexicon expansion from expert gold spans (no new expert work).

Candidates are the normalized texts of gold spans in the TRAINING split. For each candidate and
each M, term precision on the training messages is

    precision(term, M) = occurrences of the term that overlap a gold span of M
                         / all occurrences of the term in training messages

A candidate is kept for M if it occurs at least `min_freq` times and precision(term, M) is at
least the cutoff. The cutoff is chosen on the DEV split from a grid, by the F1 of
(lexicon match precision, gold-span coverage) on dev. The test split is never read.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict

from . import LABELS
from .lexicon import Lexicon

STOP = {"a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with", "at", "is", "was", "be",
        "pt", "res", "he", "she", "his", "her", "they", "it", "this", "that", "no", "not", "yes", "ok"}


def norm_surface(t: str) -> str:
    t = t.lower().strip()
    t = re.sub(r"\s+", " ", t)
    return t.strip(" .,;:!?\"'()[]{}-")


def _valid(term: str) -> bool:
    if len(term) < 3 or not re.search(r"[a-z]", term) or "[name]" in term:
        return False
    words = term.split()
    return not all(w in STOP for w in words) and len(words) <= 6


def _occurrences(term: str, text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in
            re.finditer(r"(?<![\w])" + re.escape(term) + r"(?![\w])", text, flags=re.IGNORECASE)]


def term_stats(terms: set[str], records: list[dict], labels=LABELS) -> dict[str, dict]:
    """freq and per-M hits (occurrence overlaps a gold span of that M) over the records."""
    stats = {t: {"freq": 0, "hits": Counter()} for t in terms}
    for r in records:
        text = r["text"]
        low = text.lower()
        for t in terms:
            if t not in low:
                continue
            for s, e in _occurrences(t, text):
                stats[t]["freq"] += 1
                for m in {sp["label"] for sp in r["spans"] if sp["start"] < e and s < sp["end"]}:
                    stats[t]["hits"][m] += 1
    return stats


def candidates(train: list[dict], labels=LABELS) -> set[str]:
    out = set()
    for r in train:
        for sp in r["spans"]:
            t = norm_surface(sp["text"])
            if sp["label"] in labels and _valid(t):
                out.add(t)
    return out


def select(stats: dict[str, dict], min_freq: int, cutoff: float, labels=LABELS) -> list[dict]:
    rows = []
    for t, st in stats.items():
        if st["freq"] < min_freq:
            continue
        for m in labels:
            p = st["hits"][m] / st["freq"] if st["freq"] else 0.0
            if p >= cutoff:
                rows.append({"term": t, "m_domain": m, "train_freq": st["freq"], "train_precision": round(p, 4)})
    return rows


def lexicon_quality(lex: Lexicon, records: list[dict], labels=LABELS) -> dict:
    """Match precision (a match counts as correct if it overlaps a gold span of its M, or of any M
    for multi-M terms) and gold-span coverage, overall and per M."""
    n_match = correct = 0
    cov, tot = Counter(), Counter()
    for r in records:
        hits = lex.find(r["text"])
        for h in hits:
            n_match += 1
            ov = {sp["label"] for sp in r["spans"] if sp["start"] < h["end"] and h["start"] < sp["end"]}
            correct += bool(ov) if h["label"] is None else (h["label"] in ov)
        for sp in r["spans"]:
            tot[sp["label"]] += 1
            cov[sp["label"]] += any(h["start"] < sp["end"] and sp["start"] < h["end"] for h in hits)
    p = correct / n_match if n_match else 0.0
    c = sum(cov.values()) / sum(tot.values()) if tot else 0.0
    f = 2 * p * c / (p + c) if p + c else 0.0
    return {"matches": n_match, "match_precision": p, "coverage": c, "f1": f,
            "coverage_by_m": {m: (cov[m] / tot[m] if tot[m] else None) for m in labels}}


def harvest(train: list[dict], dev: list[dict], seed: Lexicon, min_freq: int = 2,
            grid=(0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9), labels=LABELS) -> tuple[list[dict], dict]:
    cand = candidates(train, labels) - set(seed.terms)
    stats = term_stats(cand, train, labels)
    seed_entries = [(t, m) for t, ms in seed.domains.items() for m in ms]
    trials = []
    for cut in grid:
        rows = select(stats, min_freq, cut, labels)
        lex = Lexicon(seed_entries + [(r["term"], r["m_domain"]) for r in rows])
        q = lexicon_quality(lex, dev, labels)
        trials.append({"cutoff": cut, "terms_added": len({r["term"] for r in rows}), **q})
    best = max(trials, key=lambda x: (x["f1"], x["cutoff"]))      # ties -> stricter cutoff
    rows = select(stats, min_freq, best["cutoff"], labels)
    per_term = Counter(r["term"] for r in rows)
    for r in rows:
        r.update(source="gold_train_span", ambiguous=per_term[r["term"]] > 1)
    # Seed-term precision on train, for information only (seed terms are never removed here).
    seed_stats = term_stats(set(seed.terms), train, labels)
    seed_prec = []
    for t, st in seed_stats.items():
        if st["freq"]:
            ms = seed.domains[t]
            hit = sum(st["hits"][m] for m in ms)
            seed_prec.append({"term": t, "m_domain": "/".join(sorted(ms)), "train_freq": st["freq"],
                              "train_precision": round(min(1.0, hit / st["freq"]), 4)})
    seed_prec.sort(key=lambda r: (r["train_precision"], -r["train_freq"]))
    report = {"candidates": len(cand), "min_freq": min_freq, "grid": trials, "chosen_cutoff": best["cutoff"],
              "terms_added": len(per_term), "rows_added_by_m": dict(Counter(r["m_domain"] for r in rows)),
              "dev_quality_seed_only": lexicon_quality(seed, dev, labels),
              "dev_quality_with_harvest": {k: best[k] for k in ("matches", "match_precision", "coverage", "f1",
                                                                "coverage_by_m")},
              "seed_terms_seen_in_train": len(seed_prec),
              "seed_terms_lowest_precision": seed_prec[:25]}
    return rows, report
