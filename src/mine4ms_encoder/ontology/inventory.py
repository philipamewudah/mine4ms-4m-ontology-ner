"""Figure 3, left column, output: the concept inventory and evidence layer of one version.

Applies the first expert gate (review_2a) to the agents' mapping and builds concepts with:
- a backbone type from the meta-type, and one or more 4M domains (a concept used under several
  Ms is ONE concept with several domains);
- no duplicates: one concept per UMLS CUI and per canonical label within a top type (seed classes
  with the same label in two Ms are merged; their children follow);
- drugs normalized to RxNorm ingredients (products and brands become related surface forms);
- surface forms by kind: exact synonyms, hidden labels (spelling and plural variants), related
  forms (brands, products) and mentions (dose, route, frequency, order: term map only).
"""
from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path

import pandas as pd

from .backbone import META_TYPES, top_type
from .normalize import canonical, norm
from .retriever import CONCEPT_COLUMNS, load_local_concepts
from .workflow import ACCEPTING, UNRESOLVED_WORDS

log = logging.getLogger(__name__)
REJECT_WORDS = {"noise", "reject", "rejected", "no"}


def _kappa(a, b):
    pairs = [(x, y) for x, y in zip(a, b) if x and y]
    if len(pairs) < 2:
        return None
    from sklearn.metrics import cohen_kappa_score
    x, y = zip(*pairs)
    return float(cohen_kappa_score(x, y)) if len(set(x) | set(y)) > 1 else 1.0


class Inventory:
    def __init__(self, version, cfg_ont, umls=None):
        self.version, self.cfg, self.umls = version, cfg_ont, umls
        self.c: dict[str, dict] = {}
        self.alias: dict[str, str] = {}          # merged id -> surviving id
        self.next_id = 1

    # ---------------------------------------------------------------- concept bookkeeping
    def resolve(self, cid: str) -> str:
        while cid in self.alias:
            cid = self.alias[cid]
        return cid

    def add(self, label, ctype, domains, parent="", status="new_local", cui="", prov="", placement=None):
        cid = f"M4M:{self.next_id:06d}"
        self.next_id += 1
        self.c[cid] = {"concept_id": cid, "label": label, "type": ctype, "domains": set(domains), "parent": parent,
                       "placement": placement or ("placed" if parent else "pending"), "status": status,
                       "umls_cui": cui, "codes": {}, "exact": set(), "hidden": set(), "related": set(),
                       "definition": "", "definition_source": "", "source_iri": "", "version_added": self.version,
                       "provenance": prov}
        if cui:
            self._codes(cid)
        return cid

    def _codes(self, cid):
        c = self.c[cid]
        if self.umls and c["umls_cui"]:
            u = self.umls.concept(c["umls_cui"])
            if u:
                c["codes"] = u["codes"]

    def keys(self, c):
        return {canonical(c["label"])} | {canonical(s) for s in c["exact"]}

    def find(self, text: str, ctype: str = "", cui: str = "") -> str:
        """Existing concept with this CUI, or with this canonical label/exact synonym and a
        compatible type."""
        if cui:
            for k, c in self.c.items():
                if c["umls_cui"] == cui:
                    return k
        if not text:
            return ""
        key = canonical(text)
        tt = top_type(ctype) if ctype else ""
        for k, c in self.c.items():
            if key in self.keys(c) and (not tt or not c["type"] or top_type(c["type"]) == tt):
                return k
        return ""

    def merge(self, keep: str, gone: str, why: str):
        a, b = self.c[keep], self.c.pop(gone)
        a["domains"] |= b["domains"]
        for k in ("exact", "hidden", "related"):
            a[k] |= b[k]
        a["hidden"].add(norm(b["label"]))
        if not a["umls_cui"] and b["umls_cui"]:
            a["umls_cui"], a["codes"] = b["umls_cui"], b["codes"]
        a["source_iri"] = "|".join(x for x in (a["source_iri"], b["source_iri"]) if x)
        a["provenance"] = (a["provenance"] + f"; merged {gone} ({why})").strip("; ")
        self.alias[gone] = keep
        for c in self.c.values():
            if c["parent"] == gone:
                c["parent"] = keep

    # ---------------------------------------------------------------- loading
    def load_base(self, previous_concepts):
        if previous_concepts:
            df = pd.read_csv(previous_concepts, dtype=str, keep_default_na=False)
            for r in df.to_dict("records"):
                sp = lambda v: {x for x in str(v).split("|") if x}
                self.c[r["concept_id"]] = {
                    "concept_id": r["concept_id"], "label": r["label"], "type": r["type"],
                    "domains": sp(r["domains"]), "parent": r["parent"], "placement": r["placement"],
                    "status": r["status"], "umls_cui": r["umls_cui"],
                    "codes": json.loads(r["codes"]) if r["codes"] else {}, "exact": sp(r["exact_synonyms"]),
                    "hidden": sp(r["hidden_labels"]), "related": sp(r["related_synonyms"]),
                    "definition": r["definition"], "definition_source": r["definition_source"],
                    "source_iri": r["source_iri"], "version_added": r["version_added"], "provenance": r["provenance"]}
            nums = [int(k.split(":")[1]) for k in self.c if k.startswith("M4M:") and k[4:].isdigit()]
            self.next_id = 1 + max(nums or [0])
            return
        for s in load_local_concepts(self.cfg.seed_owl, self.cfg.seed_lexicon):
            self.c[s["concept_id"]] = {
                "concept_id": s["concept_id"], "label": s["label"], "type": "", "domains": set(s["domains"]),
                "parent": s["parent"], "placement": "seed", "status": "seed", "umls_cui": "", "codes": {},
                "exact": set(), "hidden": {x for x in s["synonyms"] if x != norm(s["label"])}, "related": set(),
                "definition": "", "definition_source": "", "source_iri": s["source_iri"], "version_added": "seed",
                "provenance": "expert seed taxonomy"}

    def merge_seed_duplicates(self):
        """Seed classes with the same canonical label (e.g. 'pain' under Medication and under
        Mobility) become one concept with both domains."""
        by_key: dict[str, str] = {}
        for k in sorted(self.c):
            c = self.c.get(k)
            if c is None or c["status"] != "seed":
                continue
            key = canonical(c["label"])
            if key in by_key:
                self.merge(by_key[key], k, "same label in the seed taxonomy")
            else:
                by_key[key] = k

    # ---------------------------------------------------------------- drugs and definitions
    def normalize_cui(self, cui: str) -> tuple[str, bool]:
        if not (self.umls and self.cfg.inventory.normalize_drugs):
            return cui, False
        ing, how = self.umls.ingredient(cui)
        return ing, ing != cui

    def definitions(self):
        if not self.umls:
            return
        for c in self.c.values():
            if c["umls_cui"] and not c["definition"]:
                d = self.umls.definition(c["umls_cui"])
                if d:
                    c["definition"], c["definition_source"] = d[0][:1000], f"UMLS {d[1]} ({c['umls_cui']})"


def _type(meta: str) -> str:
    return META_TYPES.get(meta, "")


def build_inventory(vdir, version, cfg_ont, review_csv=None, previous_dir=None, umls=None,
                    predictions=None, assertions=None) -> dict:
    vdir = Path(vdir)
    out = vdir / "2a"
    out.mkdir(parents=True, exist_ok=True)
    mapping = pd.read_csv(vdir / "mapping.csv", dtype=str, keep_default_na=False)
    review, reviewers = {}, "none"
    if review_csv:
        rv = pd.read_csv(review_csv, dtype=str, keep_default_na=False)
        review = {r["row_id"]: r for r in rv.to_dict("records")}
        by = sorted({x for x in rv.get("reviewed_by", pd.Series(dtype=str)) if x})
        reviewers = ";".join(by) if by else "human (not recorded)"
    auto = cfg_ont.mapper.auto_accept_confidence
    inv = Inventory(version, cfg_ont, umls)
    prev = Path(previous_dir) / "concepts.csv" if previous_dir else None
    inv.load_base(prev)
    if not prev:
        inv.merge_seed_duplicates()
    term_map, rejected, unresolved, relations = [], [], [], []
    mt_llm, mt_exp, mt_exp2 = [], [], []
    audit = {"n": 0, "correct": 0}
    seed_audit = {"n": 0, "correct": 0}

    for r in mapping.to_dict("records"):
        ex = review.get(r["row_id"], {})
        ed = str(ex.get("expert_decision", "")).strip().lower()
        if ex.get("expert_meta_type"):
            mt_llm.append(r["llm_meta_type"]); mt_exp.append(ex["expert_meta_type"])
            mt_exp2.append(ex.get("expert2_meta_type", ""))
        meta = ex.get("expert_meta_type") or r["llm_meta_type"]
        conf = float(r["llm_confidence"] or 0)
        cands = json.loads(r["candidates_json"] or "[]")

        if r["row_type"] == "seed_concept":                       # typing and UMLS alignment of a seed class
            cid = inv.resolve(r["seed_id"])
            c = inv.c.get(cid)
            if c is None:
                continue
            if not c["type"] and _type(meta):
                c["type"] = _type(meta)
            if "audit_seed_alignment" in r.get("review_reason", "") and ed:
                seed_audit["n"] += 1
                seed_audit["correct"] += int(ed in ACCEPTING and not ex.get("expert_concept_id"))
            target = ex.get("expert_concept_id") or r["llm_concept_id"]
            ok = (ed in ACCEPTING) if ed else (r["llm_decision"] == "grounded" and conf >= auto and not r["flags"])
            if ok and target.startswith("UMLS:") and not c["umls_cui"]:
                cui, changed = inv.normalize_cui(target.split(":", 1)[1])
                other = inv.find("", cui=cui)
                if other and other != cid:
                    inv.merge(other if inv.c[other]["status"] == "seed" else cid,
                              cid if inv.c[other]["status"] == "seed" else other, f"same UMLS concept {cui}")
                else:
                    c["umls_cui"] = cui
                    inv._codes(cid)
                    u = umls.concept(cui) if umls else None
                    c["provenance"] += f"; {version}: aligned to UMLS {cui} '{(u or {}).get('pref', '')}'" \
                                       + (" (normalized to ingredient)" if changed else "")
            continue

        m = (ex.get("expert_m_domain") or r["m_domain"]).strip().lower()
        if m not in ("what_matters", "medication", "mentation", "mobility"):
            m = r["m_domain"]
        variants = [v for v in r["variants"].split("|") if v] or [r["term"]]
        if "audit_grounded" in r.get("review_reason", "") and ed:
            audit["n"] += 1
            same = (not ex.get("expert_concept_id")) or ex["expert_concept_id"] == r["llm_concept_id"]
            audit["correct"] += int(ed in ACCEPTING and same)
        if ed:
            source = "expert"
            if ed in REJECT_WORDS:
                decision = "noise"
            elif ed == "novel":
                decision = "novel"
            elif ed in UNRESOLVED_WORDS:
                decision = "unresolved"
            elif ed in ACCEPTING:
                decision = "grounded" if (ex.get("expert_concept_id") or r["llm_concept_id"]) else "unresolved"
            else:
                raise SystemExit(f"{r['row_id']}: unknown expert_decision {ed!r} (use accept, synonym, exact, "
                                 "narrower, broader, mention, novel, noise, reject or ambiguous)")
            relation = (ex.get("expert_relation") or (ed if ed in ("exact", "synonym", "narrower", "broader", "mention")
                                                      else r["llm_relation"]) or "synonym").lower()
            target = ex.get("expert_concept_id") or r["llm_concept_id"]
        else:
            source, relation, target = "auto", r["llm_relation"] or "synonym", r["llm_concept_id"]
            if r["llm_decision"] == "grounded" and conf >= auto and not r["flags"]:
                decision = "grounded"
            elif r["llm_decision"] == "noise" and conf >= auto:
                decision = "noise"
            else:
                decision = "unresolved"
        prov = f"{version}: {source} ({r['llm_decision']} by mapper, conf {conf:.2f})"
        if decision == "noise":
            rejected.append({"term": r["term"], "variants": r["variants"], "m_domain": m, "source": source})
            continue
        if decision == "unresolved":
            unresolved.append({"row_id": r["row_id"], "term": r["term"], "m_domain": m, "llm_decision": r["llm_decision"],
                               "llm_confidence": conf, "review_reason": r.get("review_reason", ""), "source": source})
            continue
        ctype = _type(meta)
        normalized = False
        if decision == "novel":
            label = ex.get("expert_label") or r["term"]
            cid = inv.find(label, ctype) or inv.add(label, ctype, {m}, prov=prov)
        else:
            if target.startswith("UMLS:"):
                cui, normalized = inv.normalize_cui(target.split(":", 1)[1])
                lab = (umls.best_label(cui) if umls else "") or \
                    next((c["label"] for c in cands if c["id"] == target), r["term"])
                tgt = inv.find(lab, ctype, cui) or inv.find(lab, ctype)
                if tgt:
                    if not inv.c[tgt]["umls_cui"]:
                        inv.c[tgt]["umls_cui"] = cui
                        inv._codes(tgt)
                else:
                    tgt = inv.add(lab, ctype, {m}, status="grounded_umls", cui=cui, prov=prov)
            else:
                tgt = inv.resolve(target)
                if tgt not in inv.c:
                    unresolved.append({"row_id": r["row_id"], "term": r["term"], "m_domain": m,
                                       "llm_decision": r["llm_decision"], "llm_confidence": conf,
                                       "review_reason": "target_not_found:" + target, "source": source})
                    continue
            if relation == "narrower":
                t = inv.c[tgt]
                cid = inv.find(r["term"], t["type"]) or inv.add(r["term"], t["type"] or ctype, {m}, parent=tgt, prov=prov)
            elif relation == "broader":
                cid = inv.find(r["term"], ctype) or inv.add(r["term"], inv.c[tgt]["type"] or ctype, {m}, prov=prov)
                relations.append({"subject": tgt, "predicate": "provisional_is_a", "object": cid, "source": source})
            else:
                cid = tgt
        c = inv.c[cid]
        c["domains"].add(m)
        if not c["type"] and ctype:
            c["type"] = ctype
        for v in variants:
            nv = norm(v)
            if relation == "mention":
                kind = "mention"
            elif normalized:
                kind = "related"                      # product or brand of the ingredient
            elif nv == norm(r["term"]) and relation in ("exact", "synonym") and canonical(v) != canonical(c["label"]):
                kind = "exact"
            elif canonical(v) == canonical(c["label"]):
                kind = "label"
            else:
                kind = "hidden"
            if kind in ("exact", "hidden", "related"):
                c[kind].add(nv)
            term_map.append({"term": nv, "m_domain": m, "concept_id": cid, "relation": kind, "source": source,
                             "row_id": r["row_id"]})

    inv.definitions()
    # resolve merges in term map and relations
    for t in term_map:
        t["concept_id"] = inv.resolve(t["concept_id"])
    for rel in relations:
        rel["subject"], rel["object"] = inv.resolve(rel["subject"]), inv.resolve(rel["object"])
    for c in inv.c.values():                                   # a variant equal to the label is not a synonym
        lab = norm(c["label"])
        for k in ("exact", "hidden", "related"):
            c[k].discard(lab)
        c["hidden"] -= c["exact"] | c["related"]

    ev_counts = Counter()
    if predictions:
        ev_counts = build_evidence(predictions, assertions, inv, term_map, out / "evidence.jsonl")
    write_concepts(inv.c, out / "concepts.csv", ev_counts)
    pd.DataFrame(term_map, columns=["term", "m_domain", "concept_id", "relation", "source", "row_id"]) \
        .drop_duplicates(["term", "m_domain", "concept_id"]).to_csv(out / "term_map.csv", index=False)
    pd.DataFrame(unresolved, columns=["row_id", "term", "m_domain", "llm_decision", "llm_confidence",
                                      "review_reason", "source"]).to_csv(out / "unresolved.csv", index=False)
    pd.DataFrame(rejected, columns=["term", "variants", "m_domain", "source"]).to_csv(out / "rejected.csv", index=False)
    pd.DataFrame(relations, columns=["subject", "predicate", "object", "source"]) \
        .to_csv(out / "relations_provisional.csv", index=False)
    pd.DataFrame([{"merged": k, "into": inv.resolve(k)} for k in inv.alias], columns=["merged", "into"]).to_csv(out / "merged.csv", index=False)

    n_terms = int((mapping["row_type"] == "term").sum())
    g = cfg_ont.gates
    acc = audit["correct"] / audit["n"] if audit["n"] else None
    unres = len(unresolved) / n_terms if n_terms else 0.0
    k_llm, k_exp = _kappa(mt_llm, mt_exp), _kappa(mt_exp, mt_exp2)
    gate = {
        "expert_review": bool(review), "reviewers": reviewers,
        "term_to_concept_accuracy": {"value": acc, "audited": audit["n"], "target": g.term_to_concept_accuracy,
                                     "pass": None if acc is None else acc > g.term_to_concept_accuracy},
        "seed_alignment_accuracy": {"value": seed_audit["correct"] / seed_audit["n"] if seed_audit["n"] else None,
                                    "audited": seed_audit["n"]},
        "unresolved_share": {"value": round(unres, 4), "unresolved": len(unresolved), "terms": n_terms,
                             "target_below": g.max_unresolved, "pass": unres < g.max_unresolved},
        "meta_type_kappa_expert_vs_expert": {"value": k_exp, "target": g.metatype_kappa,
                                             "pass": None if k_exp is None else k_exp >= g.metatype_kappa},
        "meta_type_kappa_llm_vs_expert": {"value": k_llm, "pairs": len([x for x in mt_exp if x])},
    }
    new = [c for c in inv.c.values() if c["version_added"] == version]
    summary = {"version": version, "stage": "2a", "concepts": len(inv.c), "new_concepts": len(new),
               "new_by_status": dict(Counter(c["status"] for c in new)),
               "merged": len(inv.alias), "untyped": sum(1 for c in inv.c.values() if not c["type"]),
               "with_umls": sum(1 for c in inv.c.values() if c["umls_cui"]),
               "with_definition": sum(1 for c in inv.c.values() if c["definition"]),
               "multi_domain": sum(1 for c in inv.c.values() if len(c["domains"]) > 1),
               "terms_mapped": len(term_map), "rejected_noise": len(rejected), "unresolved": len(unresolved),
               "evidence_spans": int(sum(ev_counts.values())), "gates": gate}
    (out / "gate_2a.json").write_text(json.dumps(gate, indent=2), encoding="utf-8")
    (out / "summary_2a.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def write_concepts(concepts: dict, path, ev_counts=None):
    ev_counts = ev_counts or {}
    rows = []
    for c in concepts.values():
        rows.append({"concept_id": c["concept_id"], "label": c["label"], "type": c["type"],
                     "top_type": top_type(c["type"]) if c["type"] else "", "domains": "|".join(sorted(c["domains"])),
                     "parent": c["parent"], "placement": c["placement"], "status": c["status"],
                     "umls_cui": c["umls_cui"], "codes": json.dumps(c["codes"]) if c["codes"] else "",
                     "exact_synonyms": "|".join(sorted(c["exact"])), "hidden_labels": "|".join(sorted(c["hidden"])),
                     "related_synonyms": "|".join(sorted(c["related"])), "definition": c["definition"],
                     "definition_source": c["definition_source"], "source_iri": c["source_iri"],
                     "version_added": c["version_added"], "provenance": c["provenance"],
                     "evidence_spans": ev_counts.get(c["concept_id"], c.get("evidence_spans", 0))})
    pd.DataFrame(rows, columns=CONCEPT_COLUMNS).sort_values("concept_id").to_csv(path, index=False)


def read_concepts(path) -> dict[str, dict]:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    sp = lambda v: {x for x in str(v).split("|") if x}
    out = {}
    for r in df.to_dict("records"):
        out[r["concept_id"]] = {**r, "domains": sp(r["domains"]), "exact": sp(r["exact_synonyms"]),
                                "hidden": sp(r["hidden_labels"]), "related": sp(r["related_synonyms"]),
                                "codes": json.loads(r["codes"]) if r["codes"] else {},
                                "evidence_spans": int(r["evidence_spans"] or 0)}
    return out


def build_evidence(predictions, assertions, inv, term_map, out_path) -> Counter:
    """Evidence layer: each predicted span whose text maps to a concept for the same M, with its
    message, resident, facility, time, author role (if present), assertion and confidence."""
    from ..data.io import read_jsonl
    lookup = {(t["term"], t["m_domain"]): t["concept_id"] for t in term_map}
    for k, c in inv.c.items():
        for s in {norm(c["label"])} | c["exact"] | c["hidden"] | c["related"]:
            for m in c["domains"]:
                lookup.setdefault((s, m), k)
    asr = {}
    if assertions:
        for a in read_jsonl(assertions):
            asr[(str(a["id"]), int(a["start"]), int(a["end"]))] = a.get("assertion", "")
    counts = Counter()
    with open(out_path, "w", encoding="utf-8") as fh:
        for p in read_jsonl(predictions):
            for sp in p.get("spans", []):
                cid = lookup.get((norm(sp["text"]), sp["label"]))
                if not cid:
                    continue
                counts[cid] += 1
                fh.write(json.dumps({"concept_id": cid, "message_id": p["id"], "resident_id": p.get("resident_id"),
                                     "nursing_home": p.get("nursing_home"), "timestamp": p.get("timestamp"),
                                     "author_role": p.get("author_role") or p.get("sender_role"),
                                     "start": sp["start"], "end": sp["end"], "text": sp["text"], "m_domain": sp["label"],
                                     "assertion": asr.get((str(p["id"]), int(sp["start"]), int(sp["end"])), ""),
                                     "confidence": sp.get("confidence")}, ensure_ascii=False) + "\n")
    return counts
