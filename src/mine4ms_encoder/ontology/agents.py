"""LLM agents of stage 2a: the mapper (term -> concept decision) and the meta-type agent.

Agents only propose. Their output is validated here (a mapped concept must be one of the
retrieved candidates; labels must come from the allowed sets), and confidence is used to rank
and route decisions to expert review, never as a reason on its own to accept.
"""
from __future__ import annotations

import json

from collections import Counter

PROMPT_VERSION = "2a-v3"
COERCED: Counter = Counter()      # invalid LLM answers replaced by a safe default, reported per run
DECISIONS = ("grounded", "ambiguous", "no_fit", "noise")
RELATIONS = ("exact", "synonym", "narrower", "broader", "mention")
M_DESC = {
    "medication": "Medication: drugs, drug classes, doses, administration, changes, adherence, side effects",
    "mentation": "Mentation: cognition, dementia, delirium, mood, behaviour, mental status",
    "mobility": "Mobility: walking, transfers, falls, gait, balance, assistive devices, physical function",
    "what_matters": "What Matters: the older adult's goals, preferences, values, care wishes, advance care planning",
}

MAPPER_SYSTEM = (
    "You are a clinical terminology expert helping build an ontology of the Age-Friendly Health Systems 4Ms "
    "(What Matters, Medication, Mentation, Mobility) from nursing-home care-team text messages.\n"
    + "\n".join(M_DESC.values()) +
    "\nGiven a term as staff wrote it, its 4M label from an entity recognizer, example messages and a list of "
    "candidate concepts, decide:\n"
    "- grounded: one candidate means the same thing as the term (exact or synonym), or the term is a narrower "
    "or broader expression of one candidate;\n"
    "- ambiguous: several candidates fit, or the meaning depends on context;\n"
    "- no_fit: the term is a real 4M concept but no candidate fits;\n"
    "- noise: not a 4M concept (a name, a fragment, a generic word, an amount or number, an extraction "
    "error).\n"
    "Relations for grounded terms: exact or synonym (same meaning); narrower (a more specific kind of the "
    "concept, e.g. 'unwitnessed fall' for Fall); broader; mention (the term refers to the concept plus "
    "context that is not part of the concept: a dose, route, frequency, duration, order or instruction, "
    "e.g. 'bactrim ds bid x 7 days' or 'iv abt' for the drug). Misspellings and abbreviations of a concept "
    "are synonyms. Prefer the most specific candidate that means the same thing.\n"
    "Only choose a concept_id from the candidate list. Do not invent identifiers. "
    "Answer with JSON only: {\"decision\": ..., \"concept_id\": id or null, \"relation\": "
    "\"exact\"|\"synonym\"|\"narrower\"|\"broader\"|\"mention\"|null, \"alternatives\": [ids], \"m_domain\": "
    "\"medication\"|\"mentation\"|\"mobility\"|\"what_matters\"|\"none\", \"confidence\": number 0-1, "
    "\"evidence\": short reason}. relation describes the term relative to the concept (narrower = the term is "
    "more specific than the concept). m_domain is your own judgement of the term's M.")


def mapper_prompt(cluster: dict, candidates: list[dict]) -> str:
    cands = [{k: c[k] for k in ("id", "label", "source", "m_domain") if k in c}
             | ({"synonyms": c["synonyms"]} if c.get("synonyms") else {})
             | ({"semantic_types": c["semantic_types"]} if c.get("semantic_types") else {}) for c in candidates]
    return json.dumps({"term": cluster["term"], "variants": cluster["variants"][:8],
                       "recognizer_label": cluster["m_domain"], "frequency": cluster["freq"],
                       "example_messages": [e[:300] for e in cluster["examples"]],
                       "candidates": cands}, ensure_ascii=False)


def validate_mapping(out: dict, candidates: list[dict], recognizer_m: str, min_lexical: float = 0.0) -> dict:
    ids = {c["id"] for c in candidates}
    d = str(out.get("decision", "")).strip().lower()
    if d not in DECISIONS:
        COERCED["mapper_decision_invalid->ambiguous"] += 1
        d = "ambiguous"
    cid = out.get("concept_id") or ""
    flags = []
    if d == "grounded" and cid not in ids:
        COERCED["mapper_unknown_concept->ambiguous"] += 1
        flags.append("concept_not_in_candidates")
        d, cid = "ambiguous", ""
    if d == "grounded" and min_lexical:
        lex = next((c.get("lexical") for c in candidates if c["id"] == cid), None)
        if lex is not None and lex < min_lexical:
            flags.append("weak_lexical_support")             # e.g. a drug term grounded to a lab reagent
            d = "ambiguous"
    if d != "grounded":
        cid = cid if cid in ids else ""
    rel = str(out.get("relation") or "").lower()
    rel = rel if rel in RELATIONS else ("synonym" if d == "grounded" else "")
    m = str(out.get("m_domain") or "").lower()
    m = m if m in M_DESC or m == "none" else recognizer_m
    if d in ("grounded", "no_fit") and m != recognizer_m:
        flags.append("cross_m")
    try:
        conf = max(0.0, min(1.0, float(out.get("confidence", 0))))
    except (TypeError, ValueError):
        COERCED["mapper_confidence_invalid->0"] += 1
        conf = 0.0
    alts = [a for a in (out.get("alternatives") or []) if a in ids and a != cid][:3]
    return {"decision": d, "concept_id": cid, "relation": rel if d == "grounded" else "", "alternatives": alts,
            "llm_m_domain": m, "confidence": conf, "evidence": str(out.get("evidence", ""))[:300], "flags": flags}


def metatype_system(meta_types: list[str]) -> str:
    from .backbone import META_TYPE_HELP
    return ("You classify 4M ontology concepts from nursing-home care into exactly one semantic meta-type: "
            "what kind of thing the concept IS, regardless of which of the 4Ms it belongs to.\n"
            "Meta-types:\n" + "\n".join(f"- {t}: {META_TYPE_HELP.get(t, '')}" for t in meta_types) +
            "\nAnswer with JSON only: {\"meta_type\": one of the meta-types exactly as written, "
            "\"confidence\": number 0-1}.")


def metatype_prompt(term: str, label: str, m: str, examples: list[str]) -> str:
    return json.dumps({"term": term, "concept_label": label, "m_domain": m,
                       "example_messages": [e[:200] for e in examples[:2]]}, ensure_ascii=False)


def validate_metatype(out: dict, meta_types: list[str]) -> tuple[str, float]:
    t = str(out.get("meta_type", "")).strip()
    lower = {x.lower(): x for x in meta_types}
    t = lower.get(t.lower(), "")
    if not t:
        COERCED["meta_type_invalid->blank"] += 1
    try:
        c = max(0.0, min(1.0, float(out.get("confidence", 0))))
    except (TypeError, ValueError):
        COERCED["meta_type_confidence_invalid->0"] += 1
        c = 0.0
    return t, (c if t else 0.0)
