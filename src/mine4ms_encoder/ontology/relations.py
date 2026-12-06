"""Figure 3, middle column: the relation-typing agent.

Candidate pairs come from the evidence layer: concepts mentioned together (not negated) in the
same message, or for the same resident within `relations.window_days`, ranked by pointwise mutual
information. Only pairs whose backbone types allow at least one relation are typed. The agent
names the relation and direction (or none); a relation the schema does not allow for the two
types is rejected, so every asserted relation respects its domain and range.
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from datetime import datetime

from .backbone import RELATIONS, relation_allowed, top_type

NEGATIVE = {"negated", "hypothetical", "other_person"}

RELATION_SYSTEM = (
    "You are a clinical pharmacology and geriatrics expert for a 4M ontology of nursing-home care. Two "
    "concepts were documented together in care-team messages. That they co-occur is NOT evidence: most "
    "co-occurring pairs have no general relation. Answer with a relation only if it is established clinical "
    "knowledge that you could cite from a drug label, guideline (e.g. AGS Beers Criteria) or textbook, true of "
    "the concepts in general. Choose only from the allowed relations; otherwise answer none. Answer JSON only: "
    "{\"relation\": name or \"none\", \"direction\": \"A->B\" or \"B->A\", \"confidence\": number 0-1, "
    "\"evidence\": the established fact, one sentence}.")

MEDRT_MAP = {"may_treat": "addresses", "may_be_treated_by": "addresses", "may_prevent": "addresses",
             "may_be_prevented_by": "addresses", "induces": "contributesToRiskOf", "induced_by": "contributesToRiskOf"}


def terminology_relations(concepts: dict, umls) -> list[dict]:
    """Relations stated in MED-RT (from the local UMLS): a drug that may treat or prevent a finding
    addresses it; a drug that induces a finding contributes to its risk. Direction comes from the
    types (drug -> finding); the schema's domain and range still apply."""
    drugs = [k for k, c in concepts.items() if c.get("umls_cui") and top_type(c["type"]) in ("Drug",)]
    targets = [k for k, c in concepts.items() if c.get("umls_cui") and top_type(c["type"]) in
               ("ClinicalFinding", "ClinicalEvent")]
    by_cui = defaultdict(list)
    for t in targets:
        by_cui[concepts[t]["umls_cui"]].append(t)
    out = []
    for d in drugs:
        for other, rela in sorted(umls.medrt_for(concepts[d]["umls_cui"])):
            for t in by_cui.get(other, []):
                rel = MEDRT_MAP.get(rela)
                if rel and relation_allowed(rel, concepts[d]["type"], concepts[t]["type"]):
                    out.append({"subject": d, "predicate": rel, "object": t, "confidence": 1.0, "support": "",
                                "status": "terminology", "source": f"MED-RT {rela}",
                                "evidence": f"MED-RT: {concepts[d]['label']} {rela} {concepts[t]['label']}"})
    seen, uniq = set(), []
    for r in out:
        k = (r["subject"], r["predicate"], r["object"])
        if k not in seen:
            seen.add(k)
            uniq.append(r)
    return uniq


def _ts(v):
    if not v:
        return None
    for f in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d", "%m/%d/%Y %H:%M", "%m/%d/%Y"):
        try:
            return datetime.strptime(str(v)[:19], f)
        except ValueError:
            continue
    return None


def candidate_pairs(evidence_rows: list[dict], concepts: dict, cfg_rel) -> list[dict]:
    rows = [r for r in evidence_rows if r.get("assertion") not in NEGATIVE and r["concept_id"] in concepts]
    by_msg = defaultdict(set)
    by_res = defaultdict(list)
    for r in rows:
        by_msg[r["message_id"]].add(r["concept_id"])
        if r.get("resident_id"):
            by_res[r["resident_id"]].append((_ts(r.get("timestamp")), r["concept_id"], r["message_id"]))
    pair_n, pair_msgs, single = Counter(), defaultdict(set), Counter()
    units = 0
    for mid, cs in by_msg.items():
        units += 1
        for c in cs:
            single[c] += 1
        cs = sorted(cs)
        for i, a in enumerate(cs):
            for b in cs[i + 1:]:
                pair_n[(a, b)] += 1
                pair_msgs[(a, b)].add(mid)
    w = cfg_rel.window_days
    if w:
        for res, items in by_res.items():
            items = [x for x in items if x[0]]
            items.sort()
            for i, (ta, a, ma) in enumerate(items):
                for tb, b, mb in items[i + 1:]:
                    if (tb - ta).days > w:
                        break
                    if a != b and ma != mb:
                        key = tuple(sorted((a, b)))
                        pair_n[key] += 1
                        pair_msgs[key] |= {ma, mb}
    out = []
    for (a, b), n in pair_n.items():
        if n < cfg_rel.min_support:
            continue
        ta, tb = concepts[a]["type"], concepts[b]["type"]
        allowed = [r for r in RELATIONS if relation_allowed(r, ta, tb) or relation_allowed(r, tb, ta)]
        if not allowed:
            continue
        pmi = math.log((n * max(units, 1)) / max(single[a] * single[b], 1))
        out.append({"a": a, "b": b, "support": n, "pmi": round(pmi, 3), "allowed": allowed,
                    "messages": sorted(pair_msgs[(a, b)])[:3]})
    out.sort(key=lambda x: (-x["pmi"], -x["support"], x["a"], x["b"]))
    return out[: cfg_rel.max_pairs]


def type_relations(pairs: list[dict], concepts: dict, llm, message_text: dict, cfg_rel) -> list[dict]:
    out = []
    for p in pairs:
        a, b = concepts[p["a"]], concepts[p["b"]]
        q = {"A": {"label": a["label"], "type": a["type"], "domains": sorted(a["domains"])},
             "B": {"label": b["label"], "type": b["type"], "domains": sorted(b["domains"])},
             "allowed_relations": {r: RELATIONS[r][3] for r in p["allowed"]},
             "example_messages": [message_text.get(m, "")[:300] for m in p["messages"] if message_text.get(m)]}
        ans = llm.json(RELATION_SYSTEM, json.dumps(q, ensure_ascii=False))
        rel = str(ans.get("relation", "none")).strip()
        try:
            conf = max(0.0, min(1.0, float(ans.get("confidence", 0))))
        except (TypeError, ValueError):
            conf = 0.0
        if rel == "none" or rel not in RELATIONS:
            continue
        s, o = (p["a"], p["b"]) if str(ans.get("direction", "A->B")).replace(" ", "") != "B->A" else (p["b"], p["a"])
        if not relation_allowed(rel, concepts[s]["type"], concepts[o]["type"]):
            out.append({"subject": s, "predicate": rel, "object": o, "confidence": conf, "support": p["support"],
                        "status": "rejected_domain_range", "evidence": str(ans.get("evidence", ""))[:300]})
            continue
        out.append({"subject": s, "predicate": rel, "object": o, "confidence": conf, "support": p["support"],
                    "status": "proposed", "evidence": str(ans.get("evidence", ""))[:300]})
    return out
