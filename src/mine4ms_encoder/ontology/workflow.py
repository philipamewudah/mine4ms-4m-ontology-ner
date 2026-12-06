"""Figure 3, left column, agents: normalize and cluster candidate terms, retrieve concepts, map
them (mapper agent), assign a meta-type (meta-type agent), and route decisions to the first expert
gate. In the first version the seed taxonomy's classes are also aligned to UMLS and typed.

ontology-map   candidates CSV -> mapping.csv, review_2a.csv, map_report.json
"""
from __future__ import annotations

import json
import logging
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .agents import (COERCED, MAPPER_SYSTEM, PROMPT_VERSION, mapper_prompt, metatype_prompt, metatype_system,
                     validate_mapping, validate_metatype)
from .normalize import canonical, cluster_terms, norm, strip_medication_context
from .retriever import Retriever, load_local_concepts

log = logging.getLogger(__name__)
ACCEPTING = {"accept", "accepted", "yes", "y", "agree", "exact", "synonym", "narrower", "broader", "mention"}
UNRESOLVED_WORDS = {"ambiguous", "unsure", "unclear", "skip", "defer"}
REVIEW_COLUMNS = ["row_id", "row_type", "term", "variants", "m_domain", "freq", "example_1", "example_2",
                  "review_reason", "llm_decision", "llm_concept_id", "llm_concept_label", "llm_relation",
                  "llm_m_domain", "llm_confidence", "llm_evidence", "alternatives", "candidate_list",
                  "llm_meta_type", "meta_type_confidence", "meta_type_hint",
                  "expert_decision", "expert_concept_id", "expert_relation", "expert_m_domain",
                  "expert_meta_type", "expert_label", "expert2_meta_type", "notes"]


def meta_type_list(cfg_ont) -> list[str]:
    from .backbone import META_TYPES
    if cfg_ont.get("meta_types") and list(cfg_ont.meta_types) != list(META_TYPES):
        log.warning("ontology.meta_types in the config is ignored: meta-types now come from the type backbone "
                    "(ontology/backbone.py). Remove the list from your config to silence this warning.")
    return list(META_TYPES)


def _metatype_hint(cands: list[dict], cid: str, tui_hint: dict) -> str:
    for c in cands:
        if c["id"] == cid:
            hints = {tui_hint[t] for t in c.get("semantic_types", []) if t in tui_hint}
            return hints.pop() if len(hints) == 1 else ""
    return ""


def map_candidates(candidates_csv, out_dir, cfg_ont, llm, umls=None, previous_dir=None) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(candidates_csv, dtype=str, keep_default_na=False)
    if {"term", "m_domain"} - set(df.columns):
        raise SystemExit(f"{candidates_csv} needs columns term, m_domain (a loop round's concept_candidates.csv)")
    if "status" in df.columns:
        df = df[~df["status"].str.lower().isin({"reject", "rejected", "no"})]
    clusters = cluster_terms(df.to_dict("records"), cfg_ont.normalize.cluster_similarity)
    prev_concepts = Path(previous_dir) / "concepts.csv" if previous_dir else None
    if prev_concepts and not prev_concepts.exists():
        raise SystemExit(f"{prev_concepts} not found; --previous must be a validated ontology version folder")
    concepts = load_local_concepts(cfg_ont.seed_owl, cfg_ont.seed_lexicon, prev_concepts)
    rcfg = cfg_ont.retriever
    retr = Retriever(concepts, umls, cfg_ont.m_semantic_types, rcfg.top_k_local, rcfg.top_k_umls,
                     rcfg.min_local_score)
    meta_types = meta_type_list(cfg_ont)
    msys = metatype_system(meta_types)
    tui_hint = dict(cfg_ont.get("tui_meta_type_hint") or {})
    auto = cfg_ont.mapper.auto_accept_confidence
    rows = []
    minlex = cfg_ont.mapper.min_lexical_support
    for i, cl in enumerate(clusters):
        core = ""
        if cfg_ont.mapper.strip_medication_context and cl["m_domain"] == "medication":
            core = strip_medication_context(cl["term"])
            core = core if core and core != canonical(cl["term"]) else ""
        q = {**cl, "term": core} if core else cl              # map the drug; the full term becomes a mention
        cands = retr.retrieve(q["term"], cl["m_domain"])
        res = validate_mapping(llm.json(MAPPER_SYSTEM, mapper_prompt(q, cands)), cands, cl["m_domain"], minlex)
        if core and res["decision"] == "grounded":
            res["relation"] = "mention"
        label = next((c["label"] for c in cands if c["id"] == res["concept_id"]), cl["term"])
        mt, mtc = ("", 0.0)
        if res["decision"] != "noise":
            mt, mtc = validate_metatype(llm.json(msys, metatype_prompt(cl["term"], label, cl["m_domain"],
                                                                       cl["examples"])), meta_types)
        rows.append({"row_id": f"T{i:05d}", "row_type": "term", "term": cl["term"],
                     "variants": "|".join(cl["variants"]), "m_domain": cl["m_domain"], "freq": cl["freq"],
                     "example_1": (cl["examples"] + ["", ""])[0], "example_2": (cl["examples"] + ["", ""])[1],
                     "llm_decision": res["decision"], "llm_concept_id": res["concept_id"],
                     "llm_concept_label": label if res["concept_id"] else "", "llm_relation": res["relation"],
                     "llm_m_domain": res["llm_m_domain"], "llm_confidence": res["confidence"],
                     "llm_evidence": res["evidence"], "alternatives": "|".join(res["alternatives"]),
                     "flags": "|".join(res["flags"]), "llm_meta_type": mt, "meta_type_confidence": mtc,
                     "meta_type_hint": _metatype_hint(cands, res["concept_id"], tui_hint),
                     "candidate_list": json.dumps([{k: c.get(k) for k in ("id", "label", "source", "score")}
                                                   for c in cands], ensure_ascii=False),
                     "candidates_json": json.dumps(cands, ensure_ascii=False), "context_stripped": core})
        if (i + 1) % 50 == 0:
            log.info("mapped %d of %d term clusters (LLM calls %d, cache hits %d)", i + 1, len(clusters),
                     llm.calls, llm.hits)
    # first version: align each seed class to UMLS and give it a meta-type (its backbone type);
    # later versions inherit both from the previous concepts.csv
    if not prev_concepts:
        for c in concepts:
            m = sorted(c["domains"])[0] if c["domains"] else "what_matters"
            ucands = retr.umls_hits(c["label"], m)
            res = {"decision": "no_fit", "concept_id": "", "relation": "", "alternatives": [], "llm_m_domain": m,
                   "confidence": 0.0, "evidence": "", "flags": []}
            if ucands:
                cl = {"term": c["label"], "variants": sorted(c["synonyms"])[:8], "m_domain": m, "freq": 0,
                      "examples": []}
                res = validate_mapping(llm.json(MAPPER_SYSTEM, mapper_prompt(cl, ucands)), ucands, m, minlex)
                if res["decision"] == "noise" or res["relation"] not in ("exact", "synonym", ""):
                    res.update(decision="no_fit", concept_id="", relation="")   # seed classes are kept as they are
            label = next((u["label"] for u in ucands if u["id"] == res["concept_id"]), "")
            mt, mtc = validate_metatype(llm.json(msys, metatype_prompt(c["label"], c["label"], m, [])), meta_types)
            rows.append({"row_id": f"S:{c['concept_id']}", "row_type": "seed_concept", "term": c["label"],
                         "variants": "|".join(sorted(c["synonyms"])), "m_domain": "|".join(sorted(c["domains"])),
                         "freq": 0, "example_1": "", "example_2": "", "llm_decision": res["decision"],
                         "llm_concept_id": res["concept_id"], "llm_concept_label": label,
                         "llm_relation": res["relation"], "llm_m_domain": m, "llm_confidence": res["confidence"],
                         "llm_evidence": res["evidence"], "alternatives": "|".join(res["alternatives"]),
                         "flags": "|".join(res["flags"]), "llm_meta_type": mt, "meta_type_confidence": mtc,
                         "meta_type_hint": _metatype_hint(ucands, res["concept_id"], tui_hint),
                         "candidate_list": json.dumps([{k: u.get(k) for k in ("id", "label", "source", "score")}
                                                       for u in ucands], ensure_ascii=False),
                         "candidates_json": json.dumps(ucands, ensure_ascii=False), "seed_id": c["concept_id"]})
    cols = ["row_id", "row_type", "term", "variants", "m_domain", "freq", "example_1", "example_2", "llm_decision",
            "llm_concept_id", "llm_concept_label", "llm_relation", "llm_m_domain", "llm_confidence", "llm_evidence",
            "alternatives", "flags", "llm_meta_type", "meta_type_confidence", "meta_type_hint", "candidate_list",
            "candidates_json", "seed_id", "context_stripped"]
    mapping = pd.DataFrame(rows, columns=cols)
    mapping["review_reason"] = route(mapping, cfg_ont) if len(mapping) else []
    mapping.to_csv(out_dir / "mapping.csv", index=False)
    sheet = mapping[mapping["review_reason"] != ""].copy()
    for c in REVIEW_COLUMNS:
        if c not in sheet.columns:
            sheet[c] = ""
    sheet[REVIEW_COLUMNS].to_csv(out_dir / "review_2a.csv", index=False)
    terms = mapping[mapping["row_type"] == "term"]
    report = {"version_dir": str(out_dir), "candidates_in": len(df), "term_clusters": len(terms),
              "seed_concepts_typed": int((mapping["row_type"] == "seed_concept").sum()),
              "decisions": terms["llm_decision"].value_counts().to_dict(),
              "decisions_by_m": {m: g["llm_decision"].value_counts().to_dict() for m, g in terms.groupby("m_domain")},
              "grounded_auto_eligible": int(((terms["llm_decision"] == "grounded") &
                                             (terms["llm_confidence"].astype(float) >= auto) &
                                             (terms["flags"] == "")).sum()),
              "review_rows": len(sheet),
              "review_reasons": Counter(r for x in sheet["review_reason"] for r in x.split("|")),
              "llm": {"model": llm.name, "prompt_version": PROMPT_VERSION, "calls": llm.calls, "cache_hits": llm.hits},
              "coerced_llm_answers": dict(COERCED),
              "umls": bool(umls), "previous": str(previous_dir) if previous_dir else None,
              "created_utc": datetime.now(timezone.utc).isoformat()}
    (out_dir / "map_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def route(mapping: pd.DataFrame, cfg_ont) -> list[str]:
    """Why each row goes to expert review ('' = not reviewed). Random audits make the accuracy
    estimate unbiased: high-confidence decisions are sampled at a fixed rate, not skipped."""
    rv, auto = cfg_ont.review, cfg_ont.mapper.auto_accept_confidence
    rng = random.Random(rv.seed)
    reasons = [[] for _ in range(len(mapping))]
    grounded_hi, noise_rows, seed_rows = [], [], []
    for i, r in enumerate(mapping.itertuples(index=False)):
        conf, mtc = float(r.llm_confidence or 0), float(r.meta_type_confidence or 0)
        if r.row_type == "seed_concept":
            seed_rows.append(i)
            if "what_matters" in r.m_domain or mtc < rv.meta_type_min_confidence or \
                    (r.meta_type_hint and r.meta_type_hint != r.llm_meta_type):
                reasons[i].append("meta_type")
            if r.llm_decision == "grounded" and conf < auto:
                reasons[i].append("seed_alignment")
            continue
        if r.llm_decision in ("ambiguous", "no_fit"):
            reasons[i].append(r.llm_decision)
        elif r.llm_decision == "noise":
            noise_rows.append(i)
        elif conf < auto:
            reasons[i].append("low_confidence")
        else:
            grounded_hi.append(i)
        if "cross_m" in str(r.flags):
            reasons[i].append("cross_m")
        if r.llm_decision != "noise" and ("what_matters" in r.m_domain or mtc < rv.meta_type_min_confidence or
                                          (r.meta_type_hint and r.meta_type_hint != r.llm_meta_type)):
            reasons[i].append("meta_type")
    seed_hi = [i for i in seed_rows if mapping.iloc[i]["llm_decision"] == "grounded"]
    for i in rng.sample(seed_hi, min(len(seed_hi), max(rv.audit_min // 3, round(rv.audit_rate_grounded * len(seed_hi))))):
        reasons[i].append("audit_seed_alignment")
    n_audit = min(len(grounded_hi), max(rv.audit_min, round(rv.audit_rate_grounded * len(grounded_hi))))
    for i in rng.sample(grounded_hi, n_audit):
        reasons[i].append("audit_grounded")
    for i in rng.sample(noise_rows, min(len(noise_rows), max(rv.audit_min // 3, round(rv.audit_rate_noise * len(noise_rows))))):
        reasons[i].append("audit_noise")
    return ["|".join(x) for x in reasons]


