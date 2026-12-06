"""Versioned 4M taxonomy lexicon: loading, phrase matching and expansion from the ontology."""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import LABELS
from .data.io import normalize_label


class Lexicon:
    def __init__(self, entries: list[tuple[str, str]], version: str = "seed"):
        self.version = version
        doms: dict[str, set[str]] = {}
        for term, m in entries:
            term = re.sub(r"\s+", " ", str(term).strip().lower())
            lab = normalize_label(m) if m is not None else None
            if term and len(term) >= 2 and (lab in LABELS or lab is None):
                doms.setdefault(term, set())
                if lab:
                    doms[term].add(lab)
        self.domains = doms
        # A term listed under several Ms is still masked as a phrase, but has no single M label (None).
        self.terms = {t: (next(iter(d)) if len(d) == 1 else None) for t, d in doms.items()}
        clean = self.terms
        ordered = sorted(clean, key=len, reverse=True)
        self._re = re.compile(r"(?<![\w])(" + "|".join(re.escape(t) for t in ordered) + r")(?![\w])",
                              re.IGNORECASE) if ordered else None

    def __len__(self) -> int:
        return len(self.terms)

    def find(self, text: str) -> list[dict]:
        """Longest-first, non-overlapping case-insensitive matches as character spans."""
        if not self._re:
            return []
        return [{"start": m.start(), "end": m.end(), "label": self.terms[m.group(0).lower()],
                 "text": m.group(0)} for m in self._re.finditer(text)]

    @classmethod
    def load(cls, path: str | Path) -> "Lexicon":
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        cols = {c.lower(): c for c in df.columns}
        term_col = cols.get("term") or df.columns[0]
        m_col = cols.get("m_domain") or cols.get("label") or df.columns[1]
        version = df[cols["version"]].iloc[0] if "version" in cols and len(df) else Path(path).stem
        return cls(list(zip(df[term_col], df[m_col])), version=str(version))

    @property
    def ambiguous(self) -> list[str]:
        return sorted(t for t, m in self.terms.items() if m is None)

    def save(self, path: str | Path, sources: dict[str, str] | None = None) -> None:
        sources = sources or {}
        rows = [{"term": t, "m_domain": m, "source": sources.get(t, "seed"), "version": self.version}
                for t, ms in sorted(self.domains.items()) for m in sorted(ms)]
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(path, index=False)


def expand_lexicon(lex: Lexicon, accepted: pd.DataFrame, new_version: str) -> tuple[Lexicon, dict]:
    """Add accepted ontology concepts and synonyms (columns: term, m_domain[, concept_id])."""
    before = set(lex.terms)
    entries = [(t, m) for t, ms in lex.domains.items() for m in ms] + list(zip(accepted["term"], accepted["m_domain"]))
    new = Lexicon(entries, version=new_version)
    added = sorted(set(new.terms) - before)
    report = {"version": new_version, "previous_version": lex.version, "terms_before": len(before),
              "terms_after": len(new), "added": len(added), "added_examples": added[:25],
              "ambiguous_terms": len(new.ambiguous),
              "created_utc": datetime.now(timezone.utc).isoformat()}
    return new, report


def write_report(report: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(report, indent=2), encoding="utf-8")


def coverage(lex: Lexicon, records: list[dict], labels=LABELS, top: int = 25) -> dict:
    """How well the lexicon covers expert spans: a gold span counts as covered when a lexicon match
    overlaps it. Run on the training split only; adding terms seen only in test spans would leak."""
    from collections import Counter
    out = {"lexicon_version": lex.version, "messages": len(records),
           "messages_with_any_match": 0, "by_m": {}}
    covered, total, missed = Counter(), Counter(), {m: Counter() for m in labels}
    right_m = Counter()
    for r in records:
        hits = lex.find(r["text"])
        out["messages_with_any_match"] += bool(hits)
        for sp in r["spans"]:
            m = sp["label"]
            total[m] += 1
            ov = [h for h in hits if h["start"] < sp["end"] and sp["start"] < h["end"]]
            if ov:
                covered[m] += 1
                right_m[m] += any(h["label"] in (m, None) for h in ov)
            else:
                missed[m][sp["text"].lower().strip()] += 1
    for m in labels:
        out["by_m"][m] = {"gold_spans": total[m], "covered": covered[m],
                          "coverage": covered[m] / total[m] if total[m] else None,
                          "covered_with_same_or_multi_m": right_m[m],
                          "top_missed_span_texts": missed[m].most_common(top)}
    return out


def merge_lexicon_files(paths: list[str | Path], version: str) -> pd.DataFrame:
    """Union of lexicon CSVs (term, m_domain + any provenance columns). Earlier files win on
    duplicate (term, m_domain), so list the seed first. `ambiguous` is recomputed."""
    frames = []
    for i, p in enumerate(paths):
        df = pd.read_csv(p, dtype=str, keep_default_na=False)
        if "source" not in df.columns:
            df["source"] = Path(p).stem
        df["term"] = df["term"].str.strip().str.lower().str.replace(r"\s+", " ", regex=True)
        df["m_domain"] = df["m_domain"].map(normalize_label)
        df["_order"] = i
        frames.append(df[df["m_domain"].notna() & (df["term"].str.len() >= 2)])
    out = pd.concat(frames, ignore_index=True).sort_values("_order", kind="stable")
    out = out.drop_duplicates(["term", "m_domain"], keep="first").drop(columns="_order")
    n_m = out.groupby("term")["m_domain"].nunique()
    out["ambiguous"] = out["term"].map(n_m) > 1
    out["version"] = version
    return out.sort_values(["m_domain", "term"]).reset_index(drop=True)
