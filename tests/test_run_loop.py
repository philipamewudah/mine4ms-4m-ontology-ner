"""run-loop end to end: 3 rounds, release 0 -> 0.5 -> 1.0, full ontology workflow, LLM reviewers (stubs)."""
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest
import yaml

from mine4ms_encoder.cli import main
from ontology_stubs import StubAgents, StubReviewer, seed_owl

ROOT = Path(__file__).resolve().parents[1]


def test_run_loop_full_cycle_with_growing_evaluation(synth, tmp_path, monkeypatch):
    d = synth["dir"]
    work = tmp_path / "work"
    work.mkdir()
    shutil.copy(ROOT / "configs/hindsight_phrases.txt", work / "hindsight_phrases.txt")
    seed_owl(work / "seed.owl")
    seed = pd.read_csv(d / "lexicon/seed_4m_lexicon.csv")
    cfg = yaml.safe_load((ROOT / "configs/default.yaml").read_text())
    cfg["data"].update(gold_csv=str(d / "gold_dataset.csv"), messages=str(d / "mediprocity_text_messages.xlsx"),
                       survey=str(d / "moqi_survey.xlsx"))
    cfg["survey_notes"]["hindsight_phrases"] = "hindsight_phrases.txt"
    cfg["lexicon"]["seed_file"] = str(d / "lexicon/seed_4m_lexicon.csv")
    cfg["model"].update(backbone=str(synth["tiny"]), max_length=64)
    cfg["stage_a"].update(epochs=1, batch_size=32)
    cfg["stage_b"].update(epochs=1, batch_size=16, lr=1e-3, lora_lr=1e-2, head_lr=1e-2)
    cfg["evaluate"]["bootstrap_samples"] = 20
    cfg["loop"].update(silver_min_confidence=0.0, require_affirmed=False, audit_sample_size=5,
                       active_learning_size=4, active_learning_band=[0.0, 1.0], concept_candidate_min_freq=1)
    cfg["ontology"].update(seed_owl="seed.owl", seed_lexicon=None)
    cfg["ontology"]["umls"]["db"] = None
    cfg["ontology"]["review"]["audit_min"] = 2
    cfg["ontology"]["taxonomy"]["embedding_model"] = "stage_a"       # no download in tests (SapBERT by default)
    cfg["ontology"]["relations"]["min_support"] = 1
    cfg["ontology"]["metadata"].update(license="https://creativecommons.org/licenses/by/4.0/", creator="test")
    (work / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    monkeypatch.chdir(work)
    import mine4ms_encoder.llm_review as lr
    import mine4ms_encoder.ontology.llm as ol
    monkeypatch.setattr(ol, "make_llm", lambda c: StubAgents(None))
    monkeypatch.setattr(lr, "make_reviewers", lambda c: (StubReviewer("rev-a"), StubReviewer("rev-b")))
    run = lambda *a: main(["--config", "cfg.yaml", *a])
    run("prepare"); run("split"); run("build-corpus")
    run("--set", "stage_a.output_dir=runs/A/stage_a", "pretrain", "--lexicon", str(d / "lexicon/seed_4m_lexicon.csv"))
    run("--set", "stage_b.init_from=runs/A/stage_a/backbone", "--set", "stage_b.output_dir=runs/A/stage_b", "train")

    # the tiny model predicts too little: give the teacher lexicon-matched pool predictions (run-loop then
    # filters evaluation residents' messages itself, as with real predictions)
    L = Path("runs/loop_full"); L.mkdir(parents=True)
    pool = [json.loads(x) for x in Path("data/processed/silver_pool.jsonl").read_text().splitlines()]
    for i, p in enumerate(pool):          # half the pool from residents with no gold (as in the real export)
        if i % 2:
            p["resident_id"] = f"nogold_{i % 7}"
    with open("pool.jsonl", "w") as fh:
        fh.writelines(json.dumps(p) + "\n" for p in pool)
    terms = list(zip(seed["term"], seed["m_domain"])) + [
        ("kept comfortable", "what_matters"), ("wants to stay in bed", "what_matters"), ("sedation", "mentation"),
        ("refused therapy", "mobility"), ("tramadol", "medication"), ("trazodone", "medication")]
    for r in (1, 2, 3):
        with open(L / f"pred_pool_r{r}_all.jsonl", "w") as fh:
            for p in pool:
                spans = []
                for t, m in terms:
                    i = p["text"].lower().find(t)
                    if i >= 0:
                        spans.append({"start": i, "end": i + len(t), "label": m, "text": p["text"][i:i + len(t)],
                                      "confidence": 0.95})
                fh.write(json.dumps({**p, "spans": spans}) + "\n")
    args = ["run-loop", "--name", "runs/loop_full", "--rounds", "3", "--reviewers", "llm", "--seeds", "42",
            "--release", "0", "0.5", "1.0", "--start-model", "runs/A/stage_b/best",
            "--start-backbone", "runs/A/stage_a/backbone", "--start-lexicon", str(d / "lexicon/seed_4m_lexicon.csv"),
            "--candidates", "50", "--pool", "pool.jsonl"]
    run(*args)
    prog = pd.read_csv(L / "progress.csv")
    assert list(prog["round"]) == [1, 2, 3]
    assert list(prog["release_share"]) == [0.0, 0.5, 1.0]
    assert prog.loc[2, "gold_train_messages"] == 0                   # round 3: silver only
    assert prog.loc[0, "gold_train_messages"] > prog.loc[1, "gold_train_messages"] > 0
    assert pd.isna(prog.loc[0, "devgrow_strict_micro"]) and not pd.isna(prog.loc[2, "devgrow_strict_micro"])
    for r in (1, 2, 3):
        v = L / "ontology" / f"v0.{r}"
        for f in ("mapping.csv", "2a/concepts.csv", "2b/concepts.csv", "validation_report.json", "release.json",
                  f"4m_ontology_v0.{r}.owl", "review_2a_reviewed.csv", "review_2b_reviewed.csv", "review_2c_reviewed.csv"):
            assert (v / f).exists(), f"{v}/{f}"
        val = json.loads((v / "validation_report.json").read_text())
        assert val["reasoner"]["ran"] and val["reasoner"]["consistent"]
    rel1 = json.loads((L / "ontology/v0.1/release.json").read_text())
    assert rel1["released"], rel1["failed_gates"]
    rr1 = json.loads((L / "round_1/round_report.json").read_text())
    rr2 = json.loads((L / "round_2/round_report.json").read_text())
    assert "lexicon only" in rr1["lexicon"]["concept_source"] and rr2["accepted_concepts_in"] > 0
    assert prog.loc[1, "ontology_in_use_next_round"] in ("v0.1", "v0.2")
    # released residents' messages left the pool from round 2 on
    n1 = sum(1 for _ in open(L / "pred_pool_r1.jsonl"))
    n3 = sum(1 for _ in open(L / "pred_pool_r3.jsonl"))
    assert n3 < n1 and n3 > 0
    assert list(prog["pool_messages"])[2] == n3
    assert (L / "compare/summary_lockeddev.csv").exists() and (L / "compare/summary_growdev.csv").exists()
    # resume is a no-op; a changed configuration is refused
    run(*args)
    with pytest.raises(SystemExit, match="different configuration"):
        main(["--config", "cfg.yaml", "--set", "stage_b.silver_weight=0.9", *args])
    with pytest.raises(SystemExit, match="reviewers llm"):
        run(*[x if x != "llm" else "none" for x in args])
