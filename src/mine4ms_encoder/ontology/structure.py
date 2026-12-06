"""Stage 2b orchestration (ontology-structure): concept inventory (2a output with the first expert
gate applied), taxonomy induction with the critic loop, relation typing, structural checks, and
the second expert gate's sheet (review_2b.csv)."""
from __future__ import annotations

import json
import logging
import random
from pathlib import Path

import pandas as pd

from .backbone import RELATIONS, TYPES, relation_allowed
from .inventory import build_inventory, read_concepts, write_concepts
from .relations import candidate_pairs, terminology_relations, type_relations
from .taxonomy import TYPE_PREFIX, check_structure, induce_taxonomy, sample_edges

log = logging.getLogger(__name__)
REVIEW_2B_COLUMNS = ["row_id", "kind", "subject_id", "subject_label", "subject_type", "predicate", "object_id",
                     "object_label", "object_type", "source", "confidence", "support", "evidence", "review_reason",
                     "alternatives", "expert_decision", "expert_object_id", "expert_predicate", "expert2_decision",
                     "notes"]
RELATION_COLUMNS = ["subject", "predicate", "object", "confidence", "support", "status", "source", "evidence",
                    "version_added"]


def _label(concepts, cid):
    if cid.startswith(TYPE_PREFIX):
        return TYPES.get(cid[len(TYPE_PREFIX):], (cid,))[0]
    return concepts[cid]["label"] if cid in concepts else cid


def _type(concepts, cid):
    if cid.startswith(TYPE_PREFIX):
        return cid[len(TYPE_PREFIX):]
    return concepts.get(cid, {}).get("type", "")


def build_structure(vdir, version, cfg_ont, llm, embedder, review_csv=None, previous_dir=None, umls=None,
                    predictions=None, assertions=None) -> dict:
    vdir = Path(vdir)
    s2a = build_inventory(vdir, version, cfg_ont, review_csv, previous_dir, umls, predictions, assertions)
    out = vdir / "2b"
    out.mkdir(parents=True, exist_ok=True)
    concepts = read_concepts(vdir / "2a" / "concepts.csv")
    tax = induce_taxonomy(concepts, embedder, llm, cfg_ont.taxonomy, version, umls)

    # relations: earlier versions' accepted relations, then new ones from the evidence layer
    merged = pd.read_csv(vdir / "2a" / "merged.csv", dtype=str, keep_default_na=False)
    alias = dict(zip(merged["merged"], merged["into"]))
    rels = []
    if previous_dir and (Path(previous_dir) / "relations.csv").exists():
        for r in pd.read_csv(Path(previous_dir) / "relations.csv", dtype=str, keep_default_na=False).to_dict("records"):
            r["subject"], r["object"] = alias.get(r["subject"], r["subject"]), alias.get(r["object"], r["object"])
            if r["subject"] in concepts and r["object"] in concepts:
                rels.append({**r, "status": "carried"})
    evidence, texts = [], {}
    ev_path = vdir / "2a" / "evidence.jsonl"
    if ev_path.exists():
        evidence = [json.loads(x) for x in ev_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    if predictions:
        from ..data.io import read_jsonl
        need = {e["message_id"] for e in evidence}
        texts = {p["id"]: p["text"] for p in read_jsonl(predictions) if p["id"] in need}
    have = {(r["subject"], r["predicate"], r["object"]) for r in rels}
    n_term = 0
    if umls is not None and cfg_ont.relations.use_terminology:
        for r in terminology_relations(concepts, umls):
            if (r["subject"], r["predicate"], r["object"]) not in have:
                rels.append({**r, "version_added": version})
                have.add((r["subject"], r["predicate"], r["object"]))
                n_term += 1
    pairs = candidate_pairs(evidence, concepts, cfg_ont.relations)
    pairs = [p for p in pairs if not any({(p["a"], x, p["b"]), (p["b"], x, p["a"])} & have for x in RELATIONS)]
    for r in type_relations(pairs, concepts, llm, texts, cfg_ont.relations):
        if (r["subject"], r["predicate"], r["object"]) not in have:
            rels.append({**r, "source": "relation agent (co-mention)", "version_added": version})
    prov = pd.read_csv(vdir / "2a" / "relations_provisional.csv", dtype=str, keep_default_na=False)
    broader = [r for r in prov.to_dict("records") if r["subject"] in concepts and r["object"] in concepts]

    struct = check_structure(concepts, cfg_ont.taxonomy)
    # second expert gate
    rv = cfg_ont.review
    rng = random.Random(rv.seed)
    rows = []
    audit = set(sample_edges(concepts, tax, rv.audit_rate_edges, rv.audit_min, rv.seed))
    flagged = {e["concept_id"] for e in struct["errors"]}
    groups = {g["concept_id"] for g in tax["new_groups"]}
    for k, c in sorted(concepts.items()):
        reasons = []
        if k in tax["critic_unresolved"]:
            reasons.append("critic_unresolved")
        if k in flagged:
            reasons.append("structure_error")
        if k in groups:
            reasons.append("new_group")
        if k in audit:
            reasons.append("audit_edge")
        if not reasons:
            continue
        rows.append({"row_id": f"E:{k}", "kind": "edge", "subject_id": k, "subject_label": c["label"],
                     "subject_type": c["type"], "predicate": "is_a", "object_id": c["parent"],
                     "object_label": _label(concepts, c["parent"]), "object_type": _type(concepts, c["parent"]),
                     "source": "proposer/critic" if c["status"] != "seed" or k in tax["critic_unresolved"] else "seed",
                     "confidence": "", "support": "", "evidence": "", "review_reason": "|".join(reasons),
                     "alternatives": ""})
    for b in broader:
        rows.append({"row_id": f"B:{b['subject']}>{b['object']}", "kind": "edge", "subject_id": b["subject"],
                     "subject_label": _label(concepts, b["subject"]), "subject_type": _type(concepts, b["subject"]),
                     "predicate": "is_a", "object_id": b["object"], "object_label": _label(concepts, b["object"]),
                     "object_type": _type(concepts, b["object"]), "source": "broader term (2a)", "confidence": "",
                     "support": "", "evidence": "", "review_reason": "provisional_is_a", "alternatives": ""})
    new_rel = [r for r in rels if r.get("status") == "proposed"]
    acc = rv.relation_accept_confidence
    hi = [i for i, r in enumerate(new_rel) if float(r["confidence"]) >= acc]
    audit_rel = set(rng.sample(hi, min(len(hi), max(rv.audit_min // 3, round(rv.audit_rate_relations * len(hi))))))
    for i, r in enumerate(new_rel):
        reason = "low_confidence" if float(r["confidence"]) < acc else ("audit_relation" if i in audit_rel else "")
        if not reason:
            continue
        rows.append({"row_id": f"R:{r['subject']}|{r['predicate']}|{r['object']}", "kind": "relation",
                     "subject_id": r["subject"], "subject_label": _label(concepts, r["subject"]),
                     "subject_type": _type(concepts, r["subject"]), "predicate": r["predicate"],
                     "object_id": r["object"], "object_label": _label(concepts, r["object"]),
                     "object_type": _type(concepts, r["object"]), "source": "relation agent",
                     "confidence": r["confidence"], "support": r["support"], "evidence": r["evidence"],
                     "review_reason": reason,
                     "alternatives": "|".join(x for x in RELATIONS if relation_allowed(x, _type(concepts, r["subject"]),
                                                                                      _type(concepts, r["object"])))})
    sheet = pd.DataFrame(rows, columns=REVIEW_2B_COLUMNS)
    sheet.to_csv(vdir / "review_2b.csv", index=False)
    write_concepts(concepts, out / "concepts.csv")
    pd.DataFrame(rels, columns=RELATION_COLUMNS).to_csv(out / "relations.csv", index=False)
    pd.DataFrame(broader, columns=["subject", "predicate", "object", "source"]).to_csv(out / "broader.csv", index=False)
    (out / "taxonomy_report.json").write_text(json.dumps(tax, indent=2), encoding="utf-8")
    (out / "structure_report.json").write_text(json.dumps(struct, indent=2), encoding="utf-8")
    summary = {"version": version, "stage": "2b", "inventory": s2a, "clusters": tax["clusters"],
               "proposals": len(tax["proposals"]), "new_groups": len(tax["new_groups"]),
               "critic_unresolved": len(tax["critic_unresolved"]),
               "dropped_cross_type_links": len(tax["dropped_cross_type_links"]),
               "relations_from_terminology": n_term, "terminology_parents": tax["terminology_parents"],
               "terminology_groups": tax["terminology_groups"], "cluster_groups_proposed": tax["cluster_groups_proposed"],
               "relation_candidates": len(pairs), "relations_proposed": len(new_rel),
               "relations_carried": sum(1 for r in rels if r.get("status") == "carried"),
               "relations_rejected_domain_range": sum(1 for r in rels if r.get("status") == "rejected_domain_range"),
               "structure": struct["counts"], "directly_under_type": struct["directly_under_type"],
               "review_2b_rows": len(sheet), "embedder": getattr(embedder, "name", "custom"),
               "llm_calls_taxonomy": tax["llm_calls"]}
    (out / "summary_2b.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary
