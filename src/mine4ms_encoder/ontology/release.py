"""Stage 2c orchestration.

ontology-validate: applies the second expert gate (review_2b) to the taxonomy and relations,
  encodes the version (OWL + Turtle; the evidence graph separately, kept local), runs HermiT, the
  OBO-style checks and the competency questions, and writes the third expert gate's sheet
  (review_2c.csv: sampled mappings, definitions and hierarchy links, plus every validation finding).
ontology-release: applies review_2c, re-encodes and re-validates, and decides the release gate.
  Only a released version writes concept_table.csv, which the next loop round may use.
"""
from __future__ import annotations

import json
import logging
import random
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .backbone import TYPES, relation_allowed
from .encode import build_abox, build_tbox, write
from .inventory import read_concepts, write_concepts
from .normalize import norm
from .structure import RELATION_COLUMNS
from .taxonomy import TYPE_PREFIX, check_structure, type_node
from .validate import obo_checks, run_cqs, run_hermit

log = logging.getLogger(__name__)
ACCEPT = {"accept", "accepted", "yes", "y", "agree", "ok", "acknowledge"}
REJECT = {"reject", "rejected", "no", "remove"}
REVIEW_2C_COLUMNS = ["row_id", "kind", "subject_id", "subject_label", "detail", "value", "review_reason",
                     "expert_decision", "expert2_decision", "notes"]


def _decisions(review_csv):
    if not review_csv:
        return {}, "none"
    rv = pd.read_csv(review_csv, dtype=str, keep_default_na=False)
    by = sorted({x for x in rv.get("reviewed_by", pd.Series(dtype=str)) if x})
    return {r["row_id"]: r for r in rv.to_dict("records")}, (";".join(by) if by else "human (not recorded)")


def apply_review_2b(vdir: Path, cfg_ont, review_csv=None) -> tuple[dict, list[dict], dict]:
    concepts = read_concepts(vdir / "2b" / "concepts.csv")
    rels = pd.read_csv(vdir / "2b" / "relations.csv", dtype=str, keep_default_na=False).to_dict("records")
    dec, reviewers = _decisions(review_csv)
    log_ = {"edges_rejected": 0, "edges_changed": 0, "groups_dissolved": 0, "broader_applied": 0,
            "relations_rejected": 0, "relations_changed": 0, "invalid_expert_changes": 0, "reviewers": reviewers}
    for rid, r in dec.items():
        d = str(r.get("expert_decision", "")).strip().lower()
        if not d or r.get("kind") != "edge":
            continue
        k = r["subject_id"]
        if k not in concepts:
            continue
        c = concepts[k]
        if rid.startswith("B:"):
            if d in ACCEPT and concepts.get(r["object_id"], {}).get("type") == c["type"]:
                c["parent"], c["placement"] = r["object_id"], "placed"
                log_["broader_applied"] += 1
            continue
        if d in REJECT:
            if c["status"] == "group":
                for x in concepts.values():
                    if x["parent"] == k:
                        x["parent"] = c["parent"]
                concepts.pop(k)
                log_["groups_dissolved"] += 1
            else:
                c["parent"], c["placement"] = type_node(c["type"]), "type_root"
                log_["edges_rejected"] += 1
        elif d == "change":
            new = r.get("expert_object_id", "")
            ok = new == type_node(c["type"]) or concepts.get(new, {}).get("type") == c["type"]
            if ok and new != k:
                c["parent"], c["placement"] = new, ("type_root" if new.startswith(TYPE_PREFIX) else "placed")
                log_["edges_changed"] += 1
            else:
                log_["invalid_expert_changes"] += 1
                log.warning("%s: expert parent %r is not a concept of the same type; link left as proposed", rid, new)
    final = []
    acc = cfg_ont.review.relation_accept_confidence
    for r in rels:
        key = f"R:{r['subject']}|{r['predicate']}|{r['object']}"
        d = str(dec.get(key, {}).get("expert_decision", "")).strip().lower()
        if r["subject"] not in concepts or r["object"] not in concepts:
            continue
        if r["status"] == "rejected_domain_range":
            continue
        if d in REJECT:
            log_["relations_rejected"] += 1
            continue
        if d == "change":
            p = dec[key].get("expert_predicate") or r["predicate"]
            o = dec[key].get("expert_object_id") or r["object"]
            if o in concepts and relation_allowed(p, concepts[r["subject"]]["type"], concepts[o]["type"]):
                r = {**r, "predicate": p, "object": o, "source": r["source"] + " (changed by reviewer)"}
                log_["relations_changed"] += 1
            else:
                log_["invalid_expert_changes"] += 1
                continue
        elif not d and r["status"] == "proposed" and float(r["confidence"] or 0) < acc:
            continue                                          # unreviewed and below the acceptance threshold
        final.append({**r, "status": "asserted"})
    return concepts, final, log_


def validate_version(vdir, version, cfg_ont, review_csv=None) -> dict:
    vdir = Path(vdir)
    concepts, rels, applied = apply_review_2b(vdir, cfg_ont, review_csv)
    rep = _encode_and_check(vdir, version, cfg_ont, concepts, rels)
    rep["review_2b_applied"] = applied
    # third expert gate: sampled mappings, definitions and hierarchy links, plus every finding
    rv = cfg_ont.review
    rng = random.Random(rv.seed)
    rows = []

    def sample(items, rate):
        return rng.sample(items, min(len(items), max(rv.audit_min // 3, round(rate * len(items)))))
    mp = pd.read_csv(vdir / "mapping.csv", dtype=str, keep_default_na=False, usecols=["row_type"])
    first = bool((mp["row_type"] == "seed_concept").any())           # seed classes were aligned in this version
    mapped = sorted(k for k, c in concepts.items() if c["umls_cui"] and
                    (c["version_added"] == version or (first and c["status"] == "seed")))
    for k in sample(mapped, rv.audit_rate_final):
        c = concepts[k]
        rows.append({"row_id": f"M:{k}", "kind": "mapping", "subject_id": k, "subject_label": c["label"],
                     "detail": f"UMLS {c['umls_cui']}; codes {json.dumps(c['codes'])}; {c['provenance'][-200:]}",
                     "value": c["umls_cui"],
                     "review_reason": "audit_mapping"})
    defs = sorted(k for k, c in concepts.items() if c["definition"] and
                  (c["version_added"] == version or (first and c["status"] == "seed")))
    for k in sample(defs, rv.audit_rate_final):
        c = concepts[k]
        rows.append({"row_id": f"D:{k}", "kind": "definition", "subject_id": k, "subject_label": c["label"],
                     "detail": c["definition"][:500], "value": c["definition_source"], "review_reason": "audit_definition"})
    edges = sorted(k for k, c in concepts.items() if c["placement"] == "placed" and c["status"] != "seed")
    for k in sample(edges, rv.audit_rate_final):
        c = concepts[k]
        par = c["parent"]
        plabel = TYPES.get(par[len(TYPE_PREFIX):], (par,))[0] if par.startswith(TYPE_PREFIX) else concepts[par]["label"]
        rows.append({"row_id": f"E:{k}", "kind": "edge", "subject_id": k, "subject_label": c["label"],
                     "detail": f"is a kind of: {plabel}", "value": par, "review_reason": "audit_final_edge"})
    for chk, n in rep["obo"]["by_check"].items():
        rows.append({"row_id": f"F:obo:{chk}", "kind": "finding", "subject_id": "", "subject_label": "",
                     "detail": f"OBO check {chk}", "value": n, "review_reason": "validation_finding"})
    h = rep["reasoner"]
    rows.append({"row_id": "F:reasoner", "kind": "finding", "subject_id": "", "subject_label": "",
                 "detail": (f"HermiT: consistent={h.get('consistent')}, unsatisfiable={h.get('n_unsatisfiable')}"
                            if h.get("ran") else f"reasoner not run: {h.get('reason')}"),
                 "value": "", "review_reason": "validation_finding"})
    for q in rep["cqs"]:
        if not q["answerable"]:
            rows.append({"row_id": f"F:{q['id']}", "kind": "finding", "subject_id": "", "subject_label": "",
                         "detail": f"{q['id']} not answerable: {q['question']} {q['error'] or q['note']}",
                         "value": 0, "review_reason": "competency_question"})
    pd.DataFrame(rows, columns=REVIEW_2C_COLUMNS).to_csv(vdir / "review_2c.csv", index=False)
    rep["review_2c_rows"] = len(rows)
    (vdir / "validation_report.json").write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
    return rep


def _encode_and_check(vdir: Path, version, cfg_ont, concepts, rels) -> dict:
    write_concepts(concepts, vdir / "concepts.csv")
    pd.DataFrame(rels, columns=RELATION_COLUMNS).to_csv(vdir / "relations.csv", index=False)
    struct = check_structure(concepts, cfg_ont.taxonomy)
    tbox = build_tbox(concepts, rels, version, cfg_ont)
    owl = vdir / f"4m_ontology_{version}.owl"
    write(tbox, owl, vdir / f"4m_ontology_{version}.ttl")
    ev_path = vdir / "2a" / "evidence.jsonl"
    abox = None
    if ev_path.exists():
        ev = [json.loads(x) for x in ev_path.read_text(encoding="utf-8").splitlines() if x.strip()]
        ev = [e for e in ev if e["concept_id"] in concepts]
        abox = build_abox(ev, cfg_ont)
        abox.serialize(destination=str(vdir / f"evidence_{version}.ttl"), format="turtle")
    hermit = run_hermit(owl, cfg_ont.reasoner.get("java")) if cfg_ont.reasoner.run else \
        {"ran": False, "reason": "ontology.reasoner.run is false"}
    obo = obo_checks(tbox, cfg_ont)
    cqs = run_cqs(tbox, abox, cfg_ont)
    types = {}
    for c in concepts.values():
        types[c["type"] or "untyped"] = types.get(c["type"] or "untyped", 0) + 1
    by_dom = {}
    for c in concepts.values():
        for m in c["domains"]:
            by_dom[m] = by_dom.get(m, 0) + 1
    return {"version": version, "concepts": len(concepts), "relations": len(rels),
            "relations_by_predicate": pd.Series([r["predicate"] for r in rels]).value_counts().to_dict() if rels else {},
            "concepts_by_type": types, "concepts_by_domain": by_dom,
            "multi_domain": sum(1 for c in concepts.values() if len(c["domains"]) > 1),
            "placement": pd.Series([c["placement"] for c in concepts.values()]).value_counts().to_dict(),
            "structure": {"errors": struct["counts"]["errors"], "warnings": struct["counts"]["warnings"],
                          "depth": struct["depth"], "directly_under_type": struct["directly_under_type"],
                          "error_list": struct["errors"][:200]},
            "reasoner": hermit, "obo": {k: v for k, v in obo.items() if k != "issues"},
            "obo_issues": obo["issues"][:500], "cqs": cqs,
            "cq_answerable": sum(q["answerable"] for q in cqs), "cq_total": len(cqs),
            "owl": str(owl), "evidence_graph": str(vdir / f"evidence_{version}.ttl") if abox is not None else None}


def release_version(vdir, version, cfg_ont, review_csv=None) -> dict:
    vdir = Path(vdir)
    if not (vdir / "validation_report.json").exists():
        raise SystemExit(f"{vdir}/validation_report.json not found; run ontology-validate --version {version} first")
    concepts = read_concepts(vdir / "concepts.csv")
    rels = pd.read_csv(vdir / "relations.csv", dtype=str, keep_default_na=False).to_dict("records")
    dec, reviewers = _decisions(review_csv)
    changed, blocked = 0, []
    for rid, r in dec.items():
        d = str(r.get("expert_decision", "")).strip().lower()
        k = r.get("subject_id", "")
        if r.get("kind") == "finding":
            if d == "block":
                blocked.append(r.get("detail", rid))
            continue
        if d not in REJECT or k not in concepts:
            continue
        c = concepts[k]
        if r["kind"] == "mapping":
            c["umls_cui"], c["codes"] = "", {}
            if c["definition_source"].startswith("UMLS"):
                c["definition"], c["definition_source"] = "", ""
        elif r["kind"] == "definition":
            c["definition"], c["definition_source"] = "", ""
        elif r["kind"] == "edge":
            c["parent"], c["placement"] = type_node(c["type"]), "type_root"
        changed += 1
    rep = _encode_and_check(vdir, version, cfg_ont, concepts, rels) if changed else \
        json.loads((vdir / "validation_report.json").read_text(encoding="utf-8"))
    g2a = json.loads((vdir / "2a" / "gate_2a.json").read_text(encoding="utf-8"))
    block_on = set(cfg_ont.gates.block_on)
    h = rep["reasoner"]
    checks = {
        "structure": {"pass": not rep["structure"]["errors"], "errors": rep["structure"]["errors"]},
        "reasoner": {"pass": bool(h.get("ran") and h.get("consistent") and not h.get("n_unsatisfiable"))
                     or (not h.get("ran") and cfg_ont.gates.allow_no_reasoner),
                     "detail": h},
        "obo": {"pass": rep["obo"]["errors"] == 0, "errors": rep["obo"]["errors"]},
        "competency_questions": {"pass": rep["cq_answerable"] >= cfg_ont.gates.min_cq_answerable,
                                 "answerable": rep["cq_answerable"], "of": rep["cq_total"]},
        "term_to_concept_accuracy": {"pass": g2a["term_to_concept_accuracy"]["pass"] is not False,
                                     "value": g2a["term_to_concept_accuracy"]["value"]},
        "unresolved_share": {"pass": g2a["unresolved_share"]["pass"], "value": g2a["unresolved_share"]["value"]},
        "meta_type_kappa": {"pass": g2a["meta_type_kappa_expert_vs_expert"]["pass"] is not False,
                            "value": g2a["meta_type_kappa_expert_vs_expert"]["value"]},
        "expert_block": {"pass": not blocked, "blocked": blocked},
    }
    failed = [k for k, v in checks.items() if k in block_on and not v["pass"]]
    released = not failed
    table = concept_table(vdir, concepts, cfg_ont)
    name = "concept_table.csv" if released else "concept_table_candidate.csv"
    table.to_csv(vdir / name, index=False)
    if not released and (vdir / "concept_table.csv").exists():
        (vdir / "concept_table.csv").unlink()
    out = {"version": version, "released": released, "failed_gates": failed, "blocking_gates": sorted(block_on),
           "checks": checks, "review_2c_changes": changed, "reviewers": {"2a": g2a.get("reviewers"),
                                                                        "2c": reviewers},
           "concept_table": str(vdir / name), "concept_table_terms": len(table),
           "summary": {k: rep[k] for k in ("concepts", "relations", "relations_by_predicate", "concepts_by_type",
                                           "concepts_by_domain", "multi_domain", "placement", "cq_answerable",
                                           "cq_total")},
           "created_utc": datetime.now(timezone.utc).isoformat()}
    (vdir / "release.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    return out


def concept_table(vdir: Path, concepts: dict, cfg_ont) -> pd.DataFrame:
    """Surface forms for the loop's silver filter and Stage A lexicon: labels, exact and related
    synonyms, hidden labels and short mentions, once per 4M domain of the concept."""
    rows = []
    for k, c in concepts.items():
        forms = {norm(c["label"])} | c["exact"] | c["related"] | c["hidden"]
        for f in forms:
            for m in c["domains"]:
                rows.append({"term": f, "m_domain": m, "concept_id": k, "status": "accept"})
    tm = vdir / "2a" / "term_map.csv"
    if tm.exists():
        for r in pd.read_csv(tm, dtype=str, keep_default_na=False).to_dict("records"):
            if r["relation"] == "mention" and len(r["term"].split()) <= cfg_ont.release.max_mention_tokens \
                    and r["concept_id"] in concepts:
                rows.append({"term": r["term"], "m_domain": r["m_domain"], "concept_id": r["concept_id"],
                             "status": "accept"})
    df = pd.DataFrame(rows, columns=["term", "m_domain", "concept_id", "status"])
    df = df[df["term"].str.len() >= cfg_ont.release.min_term_chars]
    return df.drop_duplicates(["term", "m_domain"]).sort_values(["m_domain", "term"])
