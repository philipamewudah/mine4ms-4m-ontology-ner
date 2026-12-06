"""LLM reviewers standing in for the experts (demonstration runs only).

Two local LLMs, different from the ontology's mapper model, fill the same review sheets the
experts would fill:

  audit_sample.csv      expert_correct = 1/0 for each silver span
  active_learning.csv   gold_spans for each whole message (LLM annotation, NOT expert gold)
  review_sheet.csv      ontology expert gate: expert_decision, concept, M, meta-type, label;
                        the second reviewer gives expert2_* for agreement (meta-type kappa)
  concept_candidates.csv  status = accept / reject

Reviewer 1 decides; reviewer 2 is the independent second rater. For the ontology sheet, with
llm_review.consensus_ontology on, a decision both reviewers don't share becomes 'ambiguous'
(left unresolved). Every filled sheet carries a reviewed_by column ("llm:<model>"), and the
original sheet is never overwritten. Results from LLM-reviewed runs must be reported as such and
never mixed with expert-reviewed results.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from .ontology.agents import M_DESC
from .ontology.llm import OllamaLLM

log = logging.getLogger(__name__)
LABELS = list(M_DESC)
FOURM = "\n".join(M_DESC.values())
ONTO_DECISIONS = {"accept", "synonym", "exact", "narrower", "broader", "mention", "novel", "noise", "ambiguous"}


def _yes(v) -> bool:
    return str(v).strip().lower() in {"1", "true", "yes", "y", "correct"}


def make_reviewers(cfg) -> list[OllamaLLM]:
    rc, lc = cfg.llm_review, cfg.ontology.llm
    out = []
    for key in ("reviewer_1", "reviewer_2"):
        model = rc[key]["model"]
        if model == lc.model:
            log.warning("%s uses the mapper's model (%s); the review is then not independent", key, model)
        llm = OllamaLLM(model, lc.url, 0.0, lc.timeout, rc.get("seed", 42), lc.get("num_ctx", 8192),
                        rc.cache, bool(rc[key].get("think", False)))
        llm.check()
        out.append(llm)
    if out[0].model == out[1].model:
        raise SystemExit("llm_review.reviewer_1 and reviewer_2 must be different models")
    return out


def detect_kind(df: pd.DataFrame) -> str:
    cols = set(df.columns)
    if "expert_correct" in cols:
        return "audit"
    if "gold_spans" in cols and "prefill_spans" in cols:
        return "active_learning"
    if "expert_predicate" in cols:
        return "ontology_2b"
    if "detail" in cols and "expert_decision" in cols:
        return "ontology_2c"
    if "expert_decision" in cols:
        return "ontology"
    if {"term", "status", "example_1"} <= cols:
        return "concepts"
    raise SystemExit(f"Can't tell which review sheet this is from its columns: {sorted(cols)}")


# --------------------------------------------------------------------------- audit
AUDIT_SYSTEM = ("You are an expert annotator of the Age-Friendly Health Systems 4Ms in nursing-home care-team "
                "messages.\n" + FOURM + "\nYou judge one extracted span: is it a correct mention of the given M, "
                "as an expert annotator would mark it (right M, a real 4M mention, sensible boundaries)? "
                "Answer JSON only: {\"correct\": 1 or 0, \"reason\": short}.")


def review_audit(df, r1, r2):
    a, b = [], []
    for row in df.to_dict("records"):
        q = json.dumps({"message": str(row["message"])[:1200], "span_text": row["span_text"], "label": row["label"]})
        a.append(int(_yes(r1.json(AUDIT_SYSTEM, q).get("correct", 0))))
        b.append(int(_yes(r2.json(AUDIT_SYSTEM, q).get("correct", 0))))
    df = df.copy()
    df["expert_correct"], df["expert2_correct"] = a, b
    df["reviewed_by"] = f"llm:{r1.model}"
    agree = sum(x == y for x, y in zip(a, b)) / len(a) if a else None
    return df, {"rows": len(df), "precision_r1": sum(a) / len(a) if a else None,
                "precision_r2": sum(b) / len(b) if b else None, "agreement": agree}


# --------------------------------------------------------------------------- active learning
AL_SYSTEM = ("You are an expert annotator of the Age-Friendly Health Systems 4Ms in nursing-home care-team "
             "messages.\n" + FOURM + "\nMark every 4M mention in the message. Copy each span exactly as it appears "
             "in the message (a short phrase, not a whole sentence). A phrase may carry more than one M; list it "
             "once per M. Model suggestions are given and may be wrong or incomplete. If the message has no 4M "
             "content, return an empty list. Answer JSON only: {\"spans\": [{\"text\": exact substring, "
             "\"label\": \"medication\"|\"mentation\"|\"mobility\"|\"what_matters\"}]}.")


def _offsets(text: str, spans: list[dict]) -> list[dict]:
    out, used = [], set()
    low = text.lower()
    for s in spans:
        t, lab = str(s.get("text", "")).strip(), str(s.get("label", "")).strip().lower()
        if not t or lab not in LABELS:
            continue
        start = 0
        while True:                              # next unused occurrence, ignoring case
            i = low.find(t.lower(), start)
            if i < 0 or (i, i + len(t), lab) not in used:
                break
            start = i + 1
        if i < 0:
            continue
        used.add((i, i + len(t), lab))
        out.append({"start": i, "end": i + len(t), "label": lab, "text": text[i:i + len(t)]})
    return out


def _span_f1(a: list[dict], b: list[dict]) -> tuple[int, int, int]:
    sa = {(s["start"], s["end"], s["label"]) for s in a}
    sb = {(s["start"], s["end"], s["label"]) for s in b}
    return len(sa & sb), len(sa), len(sb)


def review_active_learning(df, r1, r2):
    df = df.copy()
    gold, tp, na, nb = [], 0, 0, 0
    for row in df.to_dict("records"):
        text = str(row["message"])
        q = json.dumps({"message": text[:2000], "model_suggestions": row.get("prefill_spans", "")})
        s1 = _offsets(text, r1.json(AL_SYSTEM, q).get("spans") or [])
        s2 = _offsets(text, r2.json(AL_SYSTEM, q).get("spans") or [])
        t, x, y = _span_f1(s1, s2)
        tp, na, nb = tp + t, na + x, nb + y
        gold.append(json.dumps(s1))
    df["gold_spans"] = gold
    df["reviewed_by"] = f"llm:{r1.model}"
    f1 = 2 * tp / (na + nb) if (na + nb) else None
    return df, {"messages": len(df), "spans_r1": na, "spans_r2": nb, "inter_reviewer_strict_f1": f1}


# --------------------------------------------------------------------------- ontology gate
def _onto_system(meta_types: list[str]) -> str:
    return ("You are a clinical terminology expert reviewing proposals for a 4M ontology of nursing-home care.\n"
            + FOURM + "\nA mapper agent proposed how a term from care-team messages relates to candidate concepts. "
            "Review it as an expert would. decision: accept (the mapper's concept and relation are right), "
            "synonym/exact/narrower/broader/mention (the term relates to concept_id that way; mention = the concept "
            "plus a dose, route, frequency or order; give concept_id if it should differ from the mapper's), novel (a real 4M concept with no fitting candidate; give label), noise "
            "(not a 4M concept), ambiguous (cannot decide). Only use concept_id values from the candidate list. "
            "Also give the term's M and one meta-type from: " + "; ".join(meta_types) + ". "
            "Answer JSON only: {\"decision\": ..., \"concept_id\": id or null, \"m_domain\": ..., "
            "\"meta_type\": ..., \"label\": text or null}.")


def _onto_one(llm, system, row, meta_types):
    if row.get("row_type") == "seed_concept":
        task = {"task": "meta-type" + (" and alignment" if row.get("llm_concept_id") else ""),
                "concept": row["term"], "m_domain": row["m_domain"]}
        if row.get("llm_concept_id"):
            task["proposed_alignment"] = {"umls_concept": row["llm_concept_label"], "id": row["llm_concept_id"],
                                          "question": "decision accept if it means the same as the concept, else noise"}
        out = llm.json(system, json.dumps(task))
        d = str(out.get("decision", "")).strip().lower()
        return {"meta_type": _mt(out.get("meta_type"), meta_types),
                "decision": ("accept" if d in ("accept", "exact", "synonym") else "reject") if row.get("llm_concept_id")
                else ""}
    cands = json.loads(row.get("candidate_list") or "[]")
    q = json.dumps({"term": row["term"], "variants": row.get("variants", ""), "recognizer_label": row["m_domain"],
                    "examples": [row.get("example_1", ""), row.get("example_2", "")],
                    "mapper": {"decision": row["llm_decision"], "concept_id": row["llm_concept_id"],
                               "concept_label": row["llm_concept_label"], "relation": row["llm_relation"],
                               "m_domain": row["llm_m_domain"], "confidence": row["llm_confidence"],
                               "evidence": row["llm_evidence"], "meta_type": row["llm_meta_type"]},
                    "candidates": cands, "why_in_review": row["review_reason"]}, ensure_ascii=False)
    out = llm.json(system, q)
    d = str(out.get("decision", "")).strip().lower()
    d = d if d in ONTO_DECISIONS else "ambiguous"
    ids = {c["id"] for c in cands}
    cid = out.get("concept_id") or ""
    cid = cid if cid in ids and cid != row["llm_concept_id"] else ""
    if d == "accept" and not row["llm_concept_id"]:
        d = "ambiguous"                     # nothing to accept
    m = str(out.get("m_domain") or "").lower()
    return {"decision": d, "concept_id": cid, "m_domain": m if m in LABELS else "",
            "meta_type": _mt(out.get("meta_type"), meta_types), "label": str(out.get("label") or "")[:120]}


def _mt(t, meta_types):
    lower = {x.lower(): x for x in meta_types}
    return lower.get(str(t or "").strip().lower(), "")


def review_ontology(df, r1, r2, meta_types, consensus: bool):
    df = df.copy()
    system = _onto_system(meta_types)
    agree, n = 0, 0
    for i, row in df.iterrows():
        a = _onto_one(r1, system, row, meta_types)
        b = _onto_one(r2, system, row, meta_types)
        df.at[i, "expert_meta_type"] = a["meta_type"]
        df.at[i, "expert2_meta_type"] = b["meta_type"]
        if row.get("row_type") == "seed_concept":
            if a.get("decision"):
                both = a["decision"] == b.get("decision")
                df.at[i, "expert_decision"] = a["decision"] if (both or not consensus) else "reject"
                df.at[i, "expert2_decision"] = b.get("decision", "")
            continue
        same = a["decision"] == b["decision"] or {a["decision"], b["decision"]} <= {"accept", "synonym", "exact"}
        n += 1
        agree += int(same)
        dec = a["decision"] if (same or not consensus) else "ambiguous"
        df.at[i, "expert_decision"] = dec
        df.at[i, "expert_concept_id"] = a["concept_id"] if dec != "ambiguous" else ""
        df.at[i, "expert_m_domain"] = a["m_domain"] if a["m_domain"] != row["m_domain"] else ""
        df.at[i, "expert_label"] = a["label"] if dec == "novel" else ""
        df.at[i, "expert2_decision"] = b["decision"]
    df["reviewed_by"] = f"llm:{r1.model}+{r2.model}"
    return df, {"rows": len(df), "decision_agreement": agree / n if n else None,
                "decisions": df["expert_decision"].value_counts().to_dict()}


# --------------------------------------------------------------------------- ontology gates 2 and 3
EDGE_SYSTEM = ("You are a clinical terminology expert reviewing a 4M ontology for nursing-home care. "
               "Judge one is-a link: is EVERY instance of the child a kind of the parent? Part-of, associated-with "
               "or belongs-to-domain links are wrong. Answer JSON only: {\"ok\": true or false, \"reason\": short}.")
REL_SYSTEM = ("You are a clinical expert reviewing relations in a 4M ontology for nursing-home care. Is the "
              "relation clinically established in general (not just for one resident)? If another of the allowed "
              "relations fits better, name it. Answer JSON only: {\"ok\": true or false, \"better_relation\": "
              "name or null, \"reason\": short}.")
FINAL_SYSTEM = ("You are a clinical terminology expert doing the final check of a 4M ontology version. Judge the "
                "item: for a mapping, does the standard concept mean the same as the ontology concept; for a "
                "definition, is it correct for the concept; for a link, is the child a kind of the parent. "
                "Answer JSON only: {\"ok\": true or false, \"reason\": short}.")


def _ok(out) -> bool:
    return _yes(out.get("ok"))


def review_ontology_2b(df, r1, r2, consensus: bool):
    df = df.copy()
    agree = n = 0
    for i, row in df.iterrows():
        if row["kind"] == "edge":
            q = json.dumps({"child": row["subject_label"], "child_type": row["subject_type"],
                            "parent": row["object_label"], "why_in_review": row["review_reason"]})
            a, b = _ok(r1.json(EDGE_SYSTEM, q)), _ok(r2.json(EDGE_SYSTEM, q))
            dec = "accept" if (a and (b or not consensus)) else "reject"
            df.at[i, "expert_decision"] = dec
        else:
            alts = [x for x in str(row.get("alternatives", "")).split("|") if x]
            q = json.dumps({"subject": row["subject_label"], "relation": row["predicate"], "object": row["object_label"],
                            "allowed_relations": alts, "evidence": row["evidence"]})
            oa, ob = r1.json(REL_SYSTEM, q), r2.json(REL_SYSTEM, q)
            a, b = _ok(oa), _ok(ob)
            better = oa.get("better_relation")
            if a and (b or not consensus):
                dec = "accept"
            elif better in alts and better != row["predicate"] and not consensus:
                dec = "change"
                df.at[i, "expert_predicate"] = better
            else:
                dec = "reject"
            df.at[i, "expert_decision"] = dec
        df.at[i, "expert2_decision"] = "accept" if b else "reject"
        n += 1
        agree += int(a == b)
    df["reviewed_by"] = f"llm:{r1.model}+{r2.model}"
    return df, {"rows": len(df), "agreement": agree / n if n else None,
                "decisions": df["expert_decision"].value_counts().to_dict() if n else {}}


def review_ontology_2c(df, r1, r2, consensus: bool):
    df = df.copy()
    agree = n = 0
    for i, row in df.iterrows():
        if row["kind"] == "finding":
            df.at[i, "expert_decision"] = "acknowledge"     # blocking a release stays a human decision
            continue
        q = json.dumps({"item": row["kind"], "concept": row["subject_label"], "detail": row["detail"]})
        a, b = _ok(r1.json(FINAL_SYSTEM, q)), _ok(r2.json(FINAL_SYSTEM, q))
        df.at[i, "expert_decision"] = "accept" if (a and (b or not consensus)) else "reject"
        df.at[i, "expert2_decision"] = "accept" if b else "reject"
        n += 1
        agree += int(a == b)
    df["reviewed_by"] = f"llm:{r1.model}+{r2.model}"
    return df, {"rows": len(df), "agreement": agree / n if n else None,
                "decisions": df["expert_decision"].value_counts().to_dict() if len(df) else {}}


# --------------------------------------------------------------------------- concept candidates
CONCEPT_SYSTEM = ("You are an expert in the Age-Friendly Health Systems 4Ms in nursing-home care.\n" + FOURM +
                  "\nIs this term, as used in the example messages, a genuine concept of the given M worth adding "
                  "to a 4M term list? Answer JSON only: {\"accept\": true or false}.")


def review_concepts(df, r1, r2):
    df = df.copy()
    st, ag = [], 0
    for row in df.to_dict("records"):
        q = json.dumps({"term": row["term"], "m_domain": row["m_domain"],
                        "examples": [row.get("example_1", ""), row.get("example_2", "")]})
        a, b = _yes(r1.json(CONCEPT_SYSTEM, q).get("accept")), _yes(r2.json(CONCEPT_SYSTEM, q).get("accept"))
        ag += int(a == b)
        st.append("accept" if a and b else "reject")
    df["status"], df["reviewed_by"] = st, f"llm:{r1.model}+{r2.model}"
    return df, {"rows": len(df), "accepted": st.count("accept"), "agreement": ag / len(df) if len(df) else None}


def review_sheet(path, out_path, cfg, reviewers=None, kind: str | None = None) -> dict:
    try:
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError:            # nothing was exported this round
        Path(out_path).write_text("", encoding="utf-8")
        return {"sheet": str(path), "kind": kind or "empty", "output": str(out_path), "rows": 0}
    kind = kind or detect_kind(df)
    if Path(out_path).resolve() == Path(path).resolve():
        raise SystemExit("Write the LLM-reviewed sheet to a new file; the original stays as exported")
    r1, r2 = reviewers or make_reviewers(cfg)
    if df.empty:
        rep = {"rows": 0}
    elif kind == "audit":
        df, rep = review_audit(df, r1, r2)
    elif kind == "active_learning":
        df, rep = review_active_learning(df, r1, r2)
    elif kind == "ontology":
        from .ontology.backbone import META_TYPES
        df, rep = review_ontology(df, r1, r2, list(META_TYPES), bool(cfg.llm_review.consensus_ontology))
    elif kind == "ontology_2b":
        df, rep = review_ontology_2b(df, r1, r2, bool(cfg.llm_review.consensus_ontology))
    elif kind == "ontology_2c":
        df, rep = review_ontology_2c(df, r1, r2, bool(cfg.llm_review.consensus_ontology))
    else:
        df, rep = review_concepts(df, r1, r2)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    rep = {"sheet": str(path), "kind": kind, "output": str(out_path), "reviewers": [r1.name, r2.name], **rep}
    Path(str(out_path) + ".report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep
