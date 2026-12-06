"""One round of the encoder-ontology loop (gold stays fixed; only the silver set grows).

Inputs:
  * the lexicon the current model was pretrained with (always part of the concept list)
  * accepted concepts CSV (optional): term, m_domain[, concept_id, status]. Typically the
    previous round's concept_candidates.csv after expert review (status = accept/reject), or a
    concept table from the ontology pipeline. Rows with an accepting status join the concept list
    and the lexicon. Without it, the lexicon alone is the concept list and does not grow.
  * span assertions JSONL from `mine4ms assert-spans` (or medspaCy): {id, start, end, assertion}
Outputs (for expert review between rounds):
  * silver.jsonl              messages whose every predicted span passes the filter
  * audit_sample.csv          random silver spans to audit (fill `expert_correct` with 1/0)
  * concept_candidates.csv    confident predicted span texts not yet in the concept list, with
                              counts and examples (fill `status` with accept/reject)
  * active_learning.csv       whole messages for full annotation (fill `gold_spans`)
  * lexicon_round<N>.csv      input lexicon + accepted concepts (feeds Stage A masking)
  * round_report.json
"""
from __future__ import annotations

import json
import random
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from .data.io import normalize_label, write_jsonl
from .lexicon import Lexicon, expand_lexicon


ACCEPT = {"accept", "accepted", "approve", "approved", "grounded", "yes", "y", "1", "true"}


def norm_term(t: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s/\-]", " ", t.lower())).strip()


def load_concepts(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    need = {"term", "m_domain"}
    if need - set(df.columns):
        raise ValueError(f"Accepted-concepts file needs columns {sorted(need)}")
    if "status" in df.columns:
        df = df[df["status"].str.strip().str.lower().isin(ACCEPT)]
    df = df.assign(term=df["term"].map(norm_term), m_domain=df["m_domain"].map(normalize_label))
    return df[df["m_domain"].notna() & (df["term"] != "")]


def load_assertions(path: str | Path | None) -> dict[tuple[str, int, int], str]:
    if not path:
        return {}
    out = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                out[(str(r["id"]), int(r["start"]), int(r["end"]))] = str(r["assertion"]).lower()
    return out


def span_status(rec_id: str, sp: dict, concepts: dict[str, set[str]], assertions: dict,
                min_conf: float, require_affirmed: bool) -> str:
    if (sp.get("confidence") or 0.0) < min_conf:
        return "low_confidence"
    ms = concepts.get(norm_term(sp["text"]))
    if not ms:
        return "no_concept"
    if sp["label"] not in ms:
        return "m_disagreement"
    if require_affirmed:
        a = assertions.get((rec_id, sp["start"], sp["end"]))
        if a is None:
            return "assertion_missing"
        if a != "affirmed":
            return "not_affirmed"
    return "pass"


def lexicon_as_concepts(lexicon: Lexicon) -> pd.DataFrame:
    """Every lexicon term counts as an accepted concept for its M(s)."""
    rows = [{"term": norm_term(t), "m_domain": m, "concept_id": f"lex:{t}"}
            for t, ms in lexicon.domains.items() for m in ms]
    return pd.DataFrame(rows, columns=["term", "m_domain", "concept_id"])


def run_round(predictions: list[dict], concepts_path: str | Path | None, lexicon: Lexicon, out_dir: str | Path,
              round_id: int, cfg_loop, assertions_path: str | Path | None = None, seed: int = 42) -> dict:
    rng = random.Random(seed + round_id)
    out_dir = Path(out_dir) / f"round_{round_id}"
    out_dir.mkdir(parents=True, exist_ok=True)
    accepted_df = load_concepts(concepts_path) if concepts_path else pd.DataFrame(columns=["term", "m_domain"])
    lex_df = lexicon_as_concepts(lexicon)
    concepts: dict[str, set[str]] = {}
    for df in (lex_df, accepted_df):            # lexicon terms + newly accepted concepts
        for t, m in zip(df["term"], df["m_domain"]):
            concepts.setdefault(t, set()).add(m)
    assertions = load_assertions(assertions_path)
    if cfg_loop.require_affirmed and not assertions_path:
        raise ValueError("require_affirmed is on but no span assertions were supplied; run "
                         "`mine4ms assert-spans` on the same predictions and pass --assertions")

    silver, status_counts, al_candidates, silver_spans = [], Counter(), [], []
    cand: dict[tuple[str, str], dict] = {}
    lo, hi = cfg_loop.active_learning_band
    for p in predictions:
        statuses = [span_status(p["id"], sp, concepts, assertions, cfg_loop.silver_min_confidence,
                                cfg_loop.require_affirmed) for sp in p["spans"]]
        status_counts.update(statuses)
        for sp, st in zip(p["spans"], statuses):
            if st == "no_concept":               # confident span the concept list doesn't know
                c = cand.setdefault((norm_term(sp["text"]), sp["label"]),
                                    {"freq": 0, "conf": 0.0, "ids": [], "examples": []})
                c["freq"] += 1
                c["conf"] += sp.get("confidence") or 0.0
                if p["id"] not in c["ids"]:
                    c["ids"].append(p["id"])
                    if len(c["examples"]) < 3:
                        c["examples"].append(p["text"][:300])
        if p["spans"] and all(s == "pass" for s in statuses):
            spans = [{k: sp[k] for k in ("start", "end", "label", "text")} for sp in p["spans"]]
            silver.append({**{k: p.get(k) for k in ("id", "text", "timestamp", "nursing_home", "resident_id")},
                           "context": p.get("context"),
                           "spans": spans, "source": "silver", "weight": None})
            silver_spans += [(p["id"], p["text"], sp) for sp in p["spans"]]
        confs = [sp.get("confidence") or 0.0 for sp in p["spans"]]
        uncertain = any(lo <= c <= hi for c in confs)
        disagree = any(s == "m_disagreement" for s in statuses)
        if uncertain or disagree:
            al_candidates.append((min(confs) if confs else 1.0, p, "m_disagreement" if disagree else "uncertain"))

    write_jsonl(silver, out_dir / "silver.jsonl")

    audit = rng.sample(silver_spans, min(cfg_loop.audit_sample_size, len(silver_spans)))
    pd.DataFrame([{"id": i, "message": t, "start": s["start"], "end": s["end"], "label": s["label"],
                   "span_text": s["text"], "confidence": s.get("confidence"), "expert_correct": ""}
                  for i, t, s in audit],
                 columns=["id", "message", "start", "end", "label", "span_text", "confidence", "expert_correct"]) \
        .to_csv(out_dir / "audit_sample.csv", index=False)

    al_candidates.sort(key=lambda x: (x[2] != "m_disagreement", abs(x[0] - (lo + hi) / 2)))
    picked = al_candidates[: cfg_loop.active_learning_size]
    pd.DataFrame([{"mediprocity_id": p["id"], "message": p["text"], "resident_id": p.get("resident_id") or "",
                   "nursing_home": p.get("nursing_home") or "", "reason": why,
                   "prefill_spans": str([{k: s[k] for k in ("start", "end", "label", "text")} for s in p["spans"]]),
                   "gold_spans": ""} for _, p, why in picked]).to_csv(out_dir / "active_learning.csv", index=False)

    rows = []
    for (term, m), c in sorted(cand.items(), key=lambda kv: (-kv[1]["freq"], kv[0])):
        if len(term) < 3 or c["freq"] < cfg_loop.concept_candidate_min_freq:
            continue
        ex = c["examples"] + [""] * (3 - len(c["examples"]))
        rows.append({"term": term, "m_domain": m, "freq": c["freq"], "messages": len(c["ids"]),
                     "mean_confidence": round(c["conf"] / c["freq"], 4), "example_1": ex[0], "example_2": ex[1],
                     "example_3": ex[2], "status": "", "concept_id": "", "notes": ""})
    rows = rows[: cfg_loop.concept_candidates_size]
    pd.DataFrame(rows, columns=["term", "m_domain", "freq", "messages", "mean_confidence", "example_1",
                                "example_2", "example_3", "status", "concept_id", "notes"]) \
        .to_csv(out_dir / "concept_candidates.csv", index=False)

    new_lex, lex_report = expand_lexicon(lexicon, accepted_df, new_version=f"round{round_id}")
    lex_report["concept_source"] = (f"lexicon + accepted concepts from {concepts_path}" if concepts_path
                                    else "lexicon only (no accepted concepts; lexicon does not grow)")
    new_lex.save(out_dir / f"lexicon_round{round_id}.csv")

    report = {"round": round_id, "predicted_messages": len(predictions),
              "lexicon_grew": lex_report["added"] > 0,
              "span_status_counts": dict(status_counts), "silver_messages": len(silver),
              "silver_spans": len(silver_spans),
              "silver_spans_by_m": dict(Counter(s["label"] for _, _, s in silver_spans)),
              "audit_sample": len(audit), "active_learning_messages": len(picked),
              "concept_candidates": len(rows), "accepted_concepts_in": int(len(accepted_df)),
              "lexicon": lex_report}
    (out_dir / "round_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def audit_precision(path: str | Path) -> dict:
    try:
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError:
        return {"audited": 0}
    if "expert_correct" not in df.columns:
        return {"audited": 0}
    done = df[df["expert_correct"].isin(["0", "1"])]
    if done.empty:
        return {"audited": 0}
    correct = (done["expert_correct"] == "1").sum()
    by_m = {m: float((g["expert_correct"] == "1").mean()) for m, g in done.groupby("label")}
    return {"audited": int(len(done)), "precision": float(correct / len(done)), "precision_by_m": by_m}
