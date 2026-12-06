"""Deterministic stand-ins for the local LLM agents and reviewers, and a tiny seed taxonomy."""
import json
import re
import zlib

import numpy as np

from mine4ms_encoder.ontology.llm import CachedLLM
from mine4ms_encoder.ontology.normalize import canonical

SEED_OWL = """<?xml version="1.0" encoding="UTF-8"?>
<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#">
{body}
</rdf:RDF>"""
NS = "http://example.org/seed#"
SEED_TREE = [("M1_what_matters", None), ("M2_medication", None), ("M3_mentation", None), ("M4_mobility", None),
             ("Falls", "M4_mobility"), ("On_floor", "Falls"), ("Walker", "M4_mobility"), ("pain", "M2_medication"),
             ("Pain", "M4_mobility"), ("antipsychotics", "M2_medication"), ("confusion", "M3_mentation"),
             ("Goals_of_care", "M1_what_matters"), ("Family", "M1_what_matters"),
             ("benzodiazepines", "M2_medication")]
META = {"falls": "Fall or injury event", "on floor": "Fall or injury event", "walker": "Assistive device or equipment",
        "pain": "Symptom or physical finding", "antipsychotics": "Drug or drug class",
        "confusion": "Cognitive finding", "goals of care": "Goal, preference or value", "family": "Person, role or relationship",
        "haloperidol": "Drug or drug class", "unwitnessed fall": "Fall or injury event",
        "wants to go home": "Goal, preference or value", "rolling walker": "Assistive device or equipment",
        "lorazepam": "Drug or drug class", "agitation": "Mood or behaviour finding", "delirium": "Cognitive finding",
        "physical therapy": "Therapy or intervention", "zolfran": "Drug or drug class",
        "benzodiazepines": "Drug or drug class", "diazepam": "Drug or drug class", "delirium tremens": "Cognitive finding"}


def seed_owl(path):
    body = []
    for c, p in SEED_TREE:
        sub = f'<rdfs:subClassOf rdf:resource="{NS}{p}"/>' if p else ""
        body.append(f'<rdf:Description rdf:about="{NS}{c}"><rdf:type rdf:resource="http://www.w3.org/2002/07/owl#Class"/>'
                    f'{sub}</rdf:Description>')
    path.write_text(SEED_OWL.format(body="\n".join(body)), encoding="utf-8")


def _meta(term):
    t = canonical(term)
    for k, v in META.items():
        if canonical(k) == t:
            return v
    if "fall" in t:
        return "Fall or injury event"
    if any(w in t for w in ("pam", "dol", "drug", "med")):
        return "Drug or drug class"
    return "Symptom or physical finding"


class StubAgents(CachedLLM):
    """Mapper, meta-type, proposer, critic and relation agents."""
    name = "stub-agents"

    def _complete(self, system, user):
        q = json.loads(user)
        if "links" in q:                                   # critic: falls are not kinds of walkers
            return json.dumps({"verdicts": [{"id": l["id"],
                                             "ok": not ("fall" in l["child"].lower() and "walker" in l["parent"].lower()),
                                             "reason": "stub"} for l in q["links"]]})
        if "candidate_parents" in q and "type" in q:      # group agent
            return json.dumps({"group": None})
        if "concepts" in q and q["concepts"] and "candidate_parents" in q["concepts"][0]:   # proposer
            pl = []
            for c in q["concepts"]:
                words = set(canonical(c["label"]).split())
                cands = c["candidate_parents"]
                hit = next((x["id"] for x in cands[1:] if words & set(canonical(x["label"]).split())), cands[0]["id"])
                pl.append({"concept_id": c["concept_id"], "parent_id": hit})
            return json.dumps({"placements": pl})
        if "allowed_relations" in q:                       # relation typing
            a, b = q["A"], q["B"]
            if "Drug" in (a["type"], b["type"]) and {"CognitiveFinding", "MoodBehaviourFinding",
                                                    "FallOrInjuryEvent"} & {a["type"], b["type"]}:
                rel = "contributesToRiskOf" if "contributesToRiskOf" in q["allowed_relations"] else "affects"
                return json.dumps({"relation": rel, "direction": "A->B" if a["type"] == "Drug" else "B->A",
                                   "confidence": 0.9, "evidence": "stub"})
            return json.dumps({"relation": "none", "confidence": 0.9})
        if "candidates" not in q:                          # meta-type
            return json.dumps({"meta_type": _meta(q["term"]), "confidence": 0.9})
        term = q["term"]
        if term in {"the", "5 liters", "liter", "chiralcel"}:
            return json.dumps({"decision": "noise", "concept_id": None, "confidence": 0.95})
        words = set(canonical(term).split())
        for c in q["candidates"]:
            if words & set(canonical(c["label"]).split()) or canonical(term) == canonical(c["label"]):
                rel = "narrower" if len(term.split()) > len(c["label"].split()) else "synonym"
                if re.search(r"\b(bid|prn|iv|mg)\b", term):
                    rel = "mention"
                return json.dumps({"decision": "grounded", "concept_id": c["id"], "relation": rel,
                                   "m_domain": q["recognizer_label"], "confidence": 0.9, "evidence": "word match"})
        return json.dumps({"decision": "no_fit", "concept_id": None, "m_domain": q["recognizer_label"],
                           "confidence": 0.6})


class StubReviewer(CachedLLM):
    def __init__(self, name):
        self.name, self.model = name, name
        super().__init__(None)

    def _complete(self, system, user):
        q = json.loads(user)
        if "span_text" in q:
            return json.dumps({"correct": 1})
        if "model_suggestions" in q:
            return json.dumps({"spans": []})
        if str(q.get("task", "")).startswith("meta-type"):
            return json.dumps({"meta_type": _meta(q["concept"]), "decision": "accept"})
        if "mapper" in q:
            d = "noise" if q["mapper"]["decision"] == "noise" else ("accept" if q["mapper"]["concept_id"] else "novel")
            return json.dumps({"decision": d, "meta_type": _meta(q["term"]), "label": q["term"]})
        if "child" in q or "relation" in q or "item" in q:
            return json.dumps({"ok": True})
        return json.dumps({"accept": True})


class HashEmbedder:
    name = "hash-embedder"

    def __call__(self, texts):
        out = []
        for t in texts:
            v = np.zeros(64)
            for w in canonical(t.split(";")[0]).split():
                v[zlib.crc32(w.encode()) % 64] += 1.0
            out.append(v / (np.linalg.norm(v) or 1.0))
        return np.vstack(out)
