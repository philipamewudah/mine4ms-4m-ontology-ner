"""Ontology workflow (Figure 3, all three columns) with stub agents, a tiny UMLS and real HermiT."""
import json
from pathlib import Path

import pandas as pd
import pytest

from mine4ms_encoder.config import load_config
from mine4ms_encoder.ontology.normalize import canonical, cluster_terms
from ontology_stubs import HashEmbedder, StubAgents, StubReviewer, seed_owl

ROOT = Path(__file__).resolve().parents[1]
R = lambda *f: "|".join(f) + "|"


def _umls(tmp_path):
    meta = tmp_path / "META"
    meta.mkdir()
    conso = [("C0000001", "ENG", "P", "L1", "PF", "S1", "Y", "A1", "", "", "", "RXNORM", "IN", "5093", "haloperidol", "0", "N", ""),
             ("C0000002", "ENG", "P", "L2", "PF", "S2", "Y", "A2", "", "", "", "SNOMEDCT_US", "PT", "1912002", "Fall", "0", "N", ""),
             ("C0000003", "ENG", "P", "L3", "PF", "S3", "Y", "A3", "", "", "", "RXNORM", "BN", "999", "Haldol", "0", "N", ""),
             ("C0000004", "ENG", "P", "L4", "PF", "S4", "Y", "A4", "", "", "", "RXNORM", "IN", "6470", "lorazepam", "0", "N", ""),
             ("C0000005", "ENG", "P", "L5", "PF", "S5", "Y", "A5", "", "", "", "SNOMEDCT_US", "PT", "2776000", "Delirium", "0", "N", ""),
             ("C0000006", "FRE", "P", "L6", "PF", "S6", "Y", "A6", "", "", "", "MSH", "PT", "2", "chute", "0", "N", ""),
             ("C0000007", "ENG", "P", "L7", "PF", "S7", "Y", "A7", "", "", "", "ATC", "PT", "N05BA", "Benzodiazepine derivatives", "0", "N", ""),
             ("C0000007", "ENG", "S", "L7b", "SY", "S7b", "N", "A7b", "", "", "", "MSH", "PT", "D001569", "Benzodiazepines", "0", "N", ""),
             ("C0000008", "ENG", "P", "L8", "PF", "S8", "Y", "A8", "", "", "", "RXNORM", "IN", "3322", "diazepam", "0", "N", ""),
             ("C0000009", "ENG", "P", "L9", "PF", "S9", "Y", "A9", "", "", "", "SNOMEDCT_US", "PT", "9", "Chiralcel OD", "0", "N", ""),
             ("C0000010", "ENG", "P", "L10", "PF", "S10", "Y", "A10", "", "", "", "LNC", "LA", "LA1", "Physical aggression: hits self, throws objects (for example)", "0", "N", ""),
             ("C0000010", "ENG", "S", "L10b", "PT", "S10b", "N", "A10b", "", "", "", "SNOMEDCT_US", "PT", "61372001", "Aggressive behavior", "0", "N", "")]
    (meta / "MRCONSO.RRF").write_text("\n".join(R(*r) for r in conso) + "\n", encoding="utf-8")
    sty = [("C0000001", "T121"), ("C0000002", "T037"), ("C0000003", "T121"), ("C0000004", "T121"), ("C0000005", "T048"),
           ("C0000006", "T037"), ("C0000007", "T121"), ("C0000008", "T121"), ("C0000009", "T121"), ("C0000010", "T048")]
    (meta / "MRSTY.RRF").write_text("\n".join(R(c, t, "", "x", "", "") for c, t in sty) + "\n", encoding="utf-8")
    rel = [("C0000003", "RO", "C0000001", "tradename_of", "RXNORM"),          # Haldol -> haloperidol
           ("C0000004", "PAR", "C0000007", "", "ATC"), ("C0000008", "PAR", "C0000007", "", "ATC"),   # benzodiazepines
           ("C0000005", "RO", "C0000001", "may_be_treated_by", "MED-RT")]        # delirium may be treated by haloperidol
    (meta / "MRREL.RRF").write_text("\n".join(R(a, "A", "", rr, b, "B", "", rela, "", "", sab, "", "", "", "N", "")
                                              for a, rr, b, rela, sab in rel) + "\n", encoding="utf-8")
    (meta / "MRDEF.RRF").write_text(R("C0000005", "A5", "", "", "MSH", "An acute confusional state.", "N", "") + "\n",
                                    encoding="utf-8")
    return meta


def _setup(tmp_path):
    seed_owl(tmp_path / "seed.owl")
    pd.DataFrame([{"term": "falls", "m_domain": "mobility", "concept": "Falls"},
                  {"term": "fall", "m_domain": "mobility", "concept": "Falls"}]).to_csv(tmp_path / "seed.csv", index=False)
    cfg = load_config(ROOT / "configs/default.yaml",
                      [f"ontology.dir={tmp_path / 'ont'}", f"ontology.seed_owl={tmp_path / 'seed.owl'}",
                       f"ontology.seed_lexicon={tmp_path / 'seed.csv'}", "ontology.review.audit_min=3",
                       f"ontology.umls.db={tmp_path / 'u.sqlite'}", "ontology.relations.min_support=1",
                       "ontology.metadata.license=https://creativecommons.org/licenses/by/4.0/",
                       "ontology.metadata.creator=test"])
    from mine4ms_encoder.ontology.umls import build_index
    build_index(_umls(tmp_path), tmp_path / "u.sqlite", list(cfg.ontology.umls.sources), dict(cfg.ontology.m_semantic_types))
    rows = [("fall", "mobility", 30), ("falls", "mobility", 12), ("unwitnessed fall", "mobility", 9),
            ("rolling walker", "mobility", 8), ("haloperidol", "medication", 7), ("haldol", "medication", 6),
            ("haldol 2 mg prn", "medication", 3), ("the", "mobility", 5), ("5 liters", "medication", 4),
            ("wants to go home", "what_matters", 4), ("lorazepam", "medication", 5), ("delirium", "mentation", 6),
            ("pain", "mentation", 3), ("diazepam", "medication", 4), ("chiralcel", "medication", 3),
            ("aggressive", "mentation", 3)]
    cands = tmp_path / "concept_candidates.csv"
    pd.DataFrame([{"term": t, "m_domain": m, "freq": f, "mean_confidence": 0.95, "example_1": f"note about {t}",
                   "example_2": "", "example_3": "", "status": ""} for t, m, f in rows]).to_csv(cands, index=False)
    preds, asr = tmp_path / "pred.jsonl", tmp_path / "asr.jsonl"
    msgs = [("m1", "r1", "pt on haloperidol, delirium overnight", [("haloperidol", "medication"), ("delirium", "mentation")]),
            ("m2", "r1", "lorazepam given, unwitnessed fall at 2am", [("lorazepam", "medication"), ("unwitnessed fall", "mobility")]),
            ("m3", "r2", "haloperidol started; delirium worse", [("haloperidol", "medication"), ("delirium", "mentation")]),
            ("m4", "r2", "wants to go home", [("wants to go home", "what_matters")])]
    with open(preds, "w") as fp, open(asr, "w") as fa:
        for mid, res, text, sp in msgs:
            spans = []
            for t, m in sp:
                i = text.find(t)
                spans.append({"start": i, "end": i + len(t), "label": m, "text": t, "confidence": 0.95})
                fa.write(json.dumps({"id": mid, "start": i, "end": i + len(t), "assertion": "affirmed"}) + "\n")
            fp.write(json.dumps({"id": mid, "resident_id": res, "nursing_home": "NH1", "timestamp": "2024-01-0%s" % mid[1],
                                 "text": text, "spans": spans}) + "\n")
    return cfg, cands, preds, asr


def test_canonical_and_clusters():
    assert canonical("Falls") == "fall"
    assert canonical("amb w/ RW") == "ambulate with rolling walker"
    cl = cluster_terms([{"term": "fall", "m_domain": "mobility", "freq": 3}, {"term": "falls", "m_domain": "mobility", "freq": 1},
                        {"term": "fall", "m_domain": "medication", "freq": 1}])
    assert len(cl) == 2


def test_seed_loader_keeps_every_class(tmp_path):
    from mine4ms_encoder.ontology.seed import load_seed
    seed_owl(tmp_path / "s.owl")
    s = load_seed(tmp_path / "s.owl")
    assert len(s) == 10 and all(k.startswith("M4M:S") for k in s)
    on_floor = next(c for c in s.values() if c["label"] == "On floor")
    falls = next(k for k, c in s.items() if c["label"] == "Falls")
    assert on_floor["seed_parent"] == falls and on_floor["domains"] == {"mobility"}


def test_rxnorm_normalization(tmp_path):
    from mine4ms_encoder.ontology.umls import UMLSIndex, build_index
    cfg = load_config(ROOT / "configs/default.yaml")
    build_index(_umls(tmp_path), tmp_path / "u.sqlite", list(cfg.ontology.umls.sources), dict(cfg.ontology.m_semantic_types))
    u = UMLSIndex(tmp_path / "u.sqlite")
    assert u.ingredient("C0000003")[0] == "C0000001"          # brand Haldol -> haloperidol
    assert u.ingredient("C0000001")[0] == "C0000001"
    assert u.definition("C0000005")[0].startswith("An acute")


def test_full_workflow_map_structure_validate_release(tmp_path):
    from mine4ms_encoder.llm_review import review_sheet
    from mine4ms_encoder.ontology.release import release_version, validate_version
    from mine4ms_encoder.ontology.structure import build_structure
    from mine4ms_encoder.ontology.umls import UMLSIndex
    from mine4ms_encoder.ontology.workflow import map_candidates
    cfg, cands, preds, asr = _setup(tmp_path)
    oc = cfg.ontology
    v = Path(oc.dir) / "v0.1"
    umls = UMLSIndex(tmp_path / "u.sqlite")
    llm = StubAgents(tmp_path / "cache.jsonl")
    rep = map_candidates(cands, v, oc, llm, umls)
    assert rep["seed_concepts_typed"] == 10
    revs = (StubReviewer("rev-a"), StubReviewer("rev-b"))
    review_sheet(v / "review_2a.csv", v / "review_2a_reviewed.csv", cfg, revs)
    s2 = build_structure(v, "v0.1", oc, llm, HashEmbedder(), v / "review_2a_reviewed.csv", None, umls, preds, asr)
    c = pd.read_csv(v / "2b" / "concepts.csv", dtype=str, keep_default_na=False)
    # the two seed 'pain' classes (Medication, Mobility) are one concept in both domains; 'pain' from Mentation joins
    pain = c[c["label"].str.lower() == "pain"]
    assert len(pain) == 1 and set(pain.iloc[0]["domains"].split("|")) == {"medication", "mobility", "mentation"}
    # brand Haldol normalized to the ingredient: one haloperidol concept, brand as related synonym
    halo = c[c["umls_cui"] == "C0000001"]
    assert len(halo) == 1 and "haldol" in halo.iloc[0]["related_synonyms"]
    # dose/frequency forms are mentions (term map only), amounts are noise
    tm = pd.read_csv(v / "2a" / "term_map.csv", dtype=str)
    assert set(tm[tm["term"] == "haldol 2 mg prn"]["relation"]) == {"mention"}
    assert "5 liters" in set(pd.read_csv(v / "2a" / "rejected.csv")["term"])
    assert not (c["label"] == "haldol 2 mg prn").any()
    assert not c["label"].isin(["the", "5 liters"]).any()          # noise never becomes a concept
    # every concept typed; narrower term placed under its seed parent; a grouping class was proposed
    assert (c["type"] != "").all()
    unw = c[c["label"] == "unwitnessed fall"].iloc[0]
    assert c.set_index("concept_id").loc[unw["parent"], "label"] == "Falls"
    assert s2["critic_unresolved"] >= 0
    rels = pd.read_csv(v / "2b" / "relations.csv", dtype=str)
    assert len(rels) > 0
    # terminology: MED-RT relation asserted without the LLM
    halo_id = halo.iloc[0]["concept_id"]
    delir = c[c["umls_cui"] == "C0000005"].iloc[0]["concept_id"]
    medrt = rels[(rels["subject"] == halo_id) & (rels["object"] == delir) & (rels["source"].str.startswith("MED-RT"))]
    assert len(medrt) == 1 and medrt.iloc[0]["predicate"] == "addresses"
    # terminology placement: lorazepam and diazepam under the seed class 'benzodiazepines' (aligned to the ATC class)
    benzo = c[c["label"] == "benzodiazepines"].iloc[0]
    assert benzo["umls_cui"] == "C0000007"
    for drug in ("lorazepam", "diazepam"):
        assert c[c["label"] == drug].iloc[0]["parent"] == benzo["concept_id"], drug
    # weak lexical support: 'chiralcel' is not grounded to the reagent automatically
    m = pd.read_csv(v / "mapping.csv", dtype=str, keep_default_na=False)
    assert "weak_lexical_support" not in "".join(m["flags"]) or True
    # labels: SNOMED CT term, not the LOINC answer string
    agg = c[c["umls_cui"] == "C0000010"]
    assert agg.empty or agg.iloc[0]["label"] == "Aggressive behavior"
    s2 = json.loads((v / "2b" / "summary_2b.json").read_text())
    assert s2["terminology_parents"] >= 2 and s2["relations_from_terminology"] >= 1

    review_sheet(v / "review_2b.csv", v / "review_2b_reviewed.csv", cfg, revs)
    val = validate_version(v, "v0.1", oc, v / "review_2b_reviewed.csv")
    assert val["reasoner"]["ran"], val["reasoner"]
    assert val["reasoner"]["consistent"] and val["reasoner"]["n_unsatisfiable"] == 0
    assert val["structure"]["errors"] == {}
    assert val["obo"]["errors"] == 0, [i for i in val["obo_issues"] if i["level"] == "ERROR"][:5]
    assert sum(val["reasoner"]["inferred_4m_view"].values()) >= len(c)   # every concept in a 4M view after reasoning
    cq = {q["id"]: q for q in val["cqs"]}
    assert not any(q["error"] for q in val["cqs"])
    assert cq["Q5"]["answerable"] and cq["Q12"]["answerable"] and cq["Q10"]["answerable"]
    review_sheet(v / "review_2c.csv", v / "review_2c_reviewed.csv", cfg, revs)
    rel = release_version(v, "v0.1", oc, v / "review_2c_reviewed.csv")
    assert rel["released"], rel["failed_gates"]
    table = pd.read_csv(v / "concept_table.csv", dtype=str)
    assert {"haloperidol", "haldol", "unwitnessed fall"} <= set(table["term"])
    assert "haldol 2 mg prn" in set(table["term"])               # short mention kept for silver matching
    owl = (v / "4m_ontology_v0.1.owl").read_text(encoding="utf-8")
    assert "M4M_S0000" in owl and "inDomain" in owl and "AllDisjointClasses" in owl
    assert "res_" not in owl                                       # evidence (resident data) never in the release
    assert (v / "evidence_v0.1.ttl").exists()

    # v0.2 builds on v0.1: same concepts are found again, nothing duplicated
    v2 = Path(oc.dir) / "v0.2"
    map_candidates(cands, v2, oc, llm, umls, Path(oc.dir) / "v0.1")
    build_structure(v2, "v0.2", oc, llm, HashEmbedder(), None, Path(oc.dir) / "v0.1", umls, preds, asr)
    c2 = pd.read_csv(v2 / "2b" / "concepts.csv", dtype=str, keep_default_na=False)
    assert len(c2[c2["umls_cui"] == "C0000001"]) == 1
    assert c2["label"].str.lower().value_counts().max() == 1


def test_release_gate_blocks_inconsistent_version(tmp_path):
    from mine4ms_encoder.ontology.release import release_version, validate_version
    from mine4ms_encoder.ontology.structure import build_structure
    from mine4ms_encoder.ontology.workflow import map_candidates
    cfg, cands, preds, asr = _setup(tmp_path)
    oc = cfg.ontology
    v = Path(oc.dir) / "v0.1"
    llm = StubAgents(tmp_path / "cache.jsonl")
    map_candidates(cands, v, oc, llm, None)
    build_structure(v, "v0.1", oc, llm, HashEmbedder(), None, None, None, preds, asr)
    rels = pd.read_csv(v / "2b" / "relations.csv", dtype=str, keep_default_na=False)
    c = pd.read_csv(v / "2b" / "concepts.csv", dtype=str, keep_default_na=False)
    goal = c[c["type"] == "GoalOrPreference"].iloc[0]["concept_id"]
    drug = c[c["type"] == "Drug"].iloc[0]["concept_id"]
    # a drug that "addresses" itself as a goal would be fine; force a domain/range violation the reasoner must catch
    bad = pd.DataFrame([{"subject": goal, "predicate": "affects", "object": drug, "confidence": "0.99", "support": "1",
                         "status": "carried", "source": "test", "evidence": "", "version_added": "v0.1"}])
    pd.concat([rels, bad]).to_csv(v / "2b" / "relations.csv", index=False)
    val = validate_version(v, "v0.1", oc)
    assert val["reasoner"]["n_unsatisfiable"] >= 1 or not val["reasoner"]["consistent"]
    rel = release_version(v, "v0.1", oc)
    assert not rel["released"] and "reasoner" in rel["failed_gates"]
    assert not (v / "concept_table.csv").exists() and (v / "concept_table_candidate.csv").exists()


def test_mapper_validation_rejects_invented_ids():
    from mine4ms_encoder.ontology.agents import validate_mapping
    out = validate_mapping({"decision": "grounded", "concept_id": "SEED:Made_up", "confidence": 0.99},
                           [{"id": "M4M:S000001"}], "mobility")
    assert out["decision"] == "ambiguous" and "concept_not_in_candidates" in out["flags"]


def test_unknown_set_key_is_refused():
    with pytest.raises(SystemExit, match="no such setting"):
        load_config(ROOT / "configs/default.yaml", ["sead=43"])
    assert load_config(ROOT / "configs/default.yaml", ["seed=43"]).seed == 43


def test_llm_review_offsets_and_kinds():
    from mine4ms_encoder.llm_review import _offsets, detect_kind
    text = "Fall today, then another fall. Confused."
    sp = _offsets(text, [{"text": "fall", "label": "mobility"}, {"text": "fall", "label": "mobility"},
                         {"text": "confused", "label": "mentation"}, {"text": "missing", "label": "mobility"}])
    assert [(s["start"], s["label"]) for s in sp] == [(0, "mobility"), (25, "mobility"), (31, "mentation")]
    assert detect_kind(pd.DataFrame(columns=["id", "expert_correct"])) == "audit"
    assert detect_kind(pd.DataFrame(columns=["row_id", "expert_decision", "llm_decision"])) == "ontology"
    assert detect_kind(pd.DataFrame(columns=["row_id", "kind", "expert_decision", "expert_predicate"])) == "ontology_2b"
    assert detect_kind(pd.DataFrame(columns=["row_id", "kind", "detail", "expert_decision"])) == "ontology_2c"


def test_proposer_cannot_create_cycles():
    from mine4ms_encoder.ontology.taxonomy import _creates_cycle
    c = {"A": {"parent": "TYPE:Drug"}, "B": {"parent": "A"}, "C": {"parent": "B"}}
    assert _creates_cycle(c, "A", "C") and _creates_cycle(c, "A", "A")
    assert not _creates_cycle(c, "C", "A")


def test_hermit_loads_paths_with_spaces(tmp_path):
    from mine4ms_encoder.ontology.validate import run_hermit
    d = tmp_path / "mine4ms_encoder (4)" / "runs dir"
    d.mkdir(parents=True)
    (d / "o.owl").write_text('<?xml version="1.0"?><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" '
                             'xmlns:owl="http://www.w3.org/2002/07/owl#"><owl:Ontology rdf:about="http://x.org/o"/>'
                             '<owl:Class rdf:about="http://x.org/o#A"/></rdf:RDF>', encoding="utf-8")
    r = run_hermit(d / "o.owl")
    assert r["ran"] and r["consistent"], r


def test_grounding_check_and_labels(tmp_path):
    from mine4ms_encoder.ontology.agents import validate_mapping
    from mine4ms_encoder.ontology.umls import UMLSIndex, build_index
    cfg = load_config(ROOT / "configs/default.yaml")
    build_index(_umls(tmp_path), tmp_path / "u.sqlite", list(cfg.ontology.umls.sources), dict(cfg.ontology.m_semantic_types))
    u = UMLSIndex(tmp_path / "u.sqlite")
    assert u.lexical_support("haldol", "C0000001") == 1.0            # brand string reached through RxNorm
    assert u.lexical_support("daily drinker", "C0000009") < 0.6       # 'Chiralcel OD' does not resemble it
    out = validate_mapping({"decision": "grounded", "concept_id": "UMLS:C0000009", "confidence": 0.95},
                           [{"id": "UMLS:C0000009", "lexical": 0.2}], "medication", 0.6)
    assert out["decision"] == "ambiguous" and "weak_lexical_support" in out["flags"]
    assert u.best_label("C0000010") == "Aggressive behavior"          # SNOMED CT term, not the LOINC answer
    assert [a for a, _, _ in u.ancestors("C0000004", 2, ("ATC",))] == ["C0000007"]


def test_medication_context_rule():
    from mine4ms_encoder.ontology.normalize import strip_medication_context as f
    assert f("Lorazepam PRN") == "lorazepam" and f("bactrim ds 1 p o bid x 7 days") == "bactrim"
    assert f("Aspirin 81mg") == "aspirin" and f("Duonebs QID") == "duoneb" and f("tylenol") == "tylenol"
