"""End-to-end run of every CLI step on synthetic data with a tiny 12-layer BERT."""
import json
import shutil
from pathlib import Path

import pytest
import yaml

from mine4ms_encoder.cli import main

ROOT = Path(__file__).resolve().parents[1]


def test_full_pipeline(synth, tmp_path, monkeypatch):
    d = synth["dir"]
    work = tmp_path / "work"
    work.mkdir()
    shutil.copy(ROOT / "configs/hindsight_phrases.txt", work / "hindsight_phrases.txt")
    cfg = yaml.safe_load((ROOT / "configs/default.yaml").read_text())
    cfg["data"].update(gold_csv=str(d / "gold_dataset.csv"), messages=str(d / "mediprocity_text_messages.xlsx"),
                       survey=str(d / "moqi_survey.xlsx"))
    cfg["survey_notes"]["hindsight_phrases"] = "hindsight_phrases.txt"
    cfg["lexicon"]["seed_file"] = str(d / "lexicon/seed_4m_lexicon.csv")
    cfg["model"].update(backbone=str(synth["tiny"]), max_length=64)
    cfg["stage_a"].update(epochs=1, batch_size=32)
    cfg["stage_b"].update(epochs=2, batch_size=16, lr=1e-3, lora_lr=1e-2, head_lr=1e-2)
    cfg["evaluate"]["bootstrap_samples"] = 50
    cfg["lofo"].update(min_test_messages=5, bootstrap_samples=20)
    cfg["loop"].update(silver_min_confidence=0.0, require_affirmed=False, audit_sample_size=5,
                       active_learning_size=5, active_learning_band=[0.0, 1.0])
    (work / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    monkeypatch.chdir(work)
    run = lambda *a: main(["--config", "cfg.yaml", *a])

    run("prepare")
    prep = json.loads(Path("data/processed/prepare_report.json").read_text())
    assert prep["gold"]["matched"] == 160 and prep["survey_notes"]["notes"] == 30
    gold_lines = Path("data/processed/gold.jsonl").read_text()
    assert "_names" not in gold_lines and "[NAME]" in gold_lines
    for line in gold_lines.splitlines():          # offsets still valid after name scrubbing
        r = json.loads(line)
        assert all(r["text"][s["start"]:s["end"]] == s["text"] for s in r["spans"])

    run("split")
    rep = json.loads(Path("data/splits/split_report.json").read_text())
    assert rep["resident_overlap_train_test"] == 0

    run("build-corpus")
    corpus = json.loads(Path("data/processed/corpus_report.json").read_text())
    sp = json.loads(Path("data/splits/split.json").read_text())
    gold_by = {json.loads(l)["id"]: json.loads(l) for l in Path("data/processed/gold.jsonl").read_text().splitlines()}
    held_res = {gold_by[i]["resident_id"] for i in sp["dev"] + sp["test"]}
    pool = [json.loads(l) for l in Path("data/processed/silver_pool.jsonl").read_text().splitlines()]
    assert pool and not {r["resident_id"] for r in pool} & held_res          # no dev/test residents in the pool
    assert corpus["silver_pool"]["dropped_heldout_resident"] > 0
    import pandas as pd
    test_res = gold_by[sp["test"][0]]["resident_id"]
    pd.DataFrame([{"mediprocity_id": "NEW1", "message": "had a fall", "resident_id": test_res,
                   "gold_spans": "[{'start': 6, 'end': 10, 'label': 'mobility', 'text': 'fall'}]"}]).to_csv("al_bad.csv", index=False)
    with pytest.raises(ValueError, match="dev/test resident"):
        run("train", "--init", "base", "--extra-gold", "al_bad.csv")
    assert corpus["messages_overlap"]["exact"] > 0      # templated messages duplicate the test set

    run("lexicon-coverage")
    cov = json.loads(Path("data/lexicon/coverage_seed_4m_lexicon_train.json").read_text()) \
        if Path("data/lexicon/coverage_seed_4m_lexicon_train.json").exists() else \
        json.loads(next(Path("data/lexicon").glob("coverage_*_train.json")).read_text())
    assert cov["by_m"]["mobility"]["covered"] > 0

    # automatic lexicon expansion from gold training spans, then a merged versioned lexicon
    run("harvest")
    hrep = json.loads(Path("data/lexicon/gold_train_terms_report.json").read_text())
    import pandas as pd
    harvested = pd.read_csv("data/lexicon/gold_train_terms.csv")
    train_ids = set(json.loads(Path("data/splits/split.json").read_text())["train"])
    train_spans = {s["text"].lower() for line in Path("data/processed/gold.jsonl").read_text().splitlines()
                   for r in [json.loads(line)] if r["id"] in train_ids for s in r["spans"]}
    assert set(harvested["term"]) <= train_spans                       # harvested from TRAIN spans only
    assert hrep["dev_quality_with_harvest"]["coverage"] >= hrep["dev_quality_seed_only"]["coverage"]
    run("build-lexicon", "--version", "seed_v1_gold", "--add", "data/lexicon/gold_train_terms.csv")
    assert Path("data/lexicon/lexicon_seed_v1_gold.csv").exists()

    run("pretrain", "--lexicon", "data/lexicon/lexicon_seed_v1_gold.csv")
    assert Path("runs/stage_a/backbone/config.json").exists()
    assert json.loads(Path("runs/stage_a/stage_a_report.json").read_text())["lexicon_version"] == "seed_v1_gold"

    run("train")
    assert Path("runs/stage_b/best/tagger.pt").exists()
    assert json.loads(Path("runs/stage_b/stage_b_report.json").read_text())["stage_a_masking"].startswith("hybrid")

    # baselines: no-taxonomy Stage A, and no Stage A at all
    with pytest.raises(SystemExit):
        main(["--config", "cfg.yaml", "--set", "lexicon.seed_file=missing.csv", "pretrain"])
    main(["--config", "cfg.yaml", "--set", "stage_a.output_dir=runs/stage_a_random", "pretrain", "--no-lexicon"])
    ra = json.loads(Path("runs/stage_a_random/stage_a_report.json").read_text())
    assert ra["masking_mode"] == "random (no taxonomy)" and ra["span_head"] is False and ra["lexicon_spans_found"] == 0
    assert not Path("runs/stage_a_random/backbone/span_head.pt").exists()
    main(["--config", "cfg.yaml", "--set", "stage_b.init_from=runs/stage_a_random/backbone",
          "--set", "stage_b.output_dir=runs/stage_b_random", "train"])
    assert json.loads(Path("runs/stage_b_random/stage_b_report.json").read_text())["stage_a_masking"] == "random (no taxonomy)"
    main(["--config", "cfg.yaml", "--set", "stage_b.output_dir=runs/stage_b_base", "train", "--init", "base"])
    assert json.loads(Path("runs/stage_b_base/stage_b_report.json").read_text())["stage_a_masking"] == "none (base backbone)"

    run("predict", "--split", "test", "--output", "runs/pred_test.jsonl")
    run("evaluate", "--predictions", "runs/pred_test.jsonl", "--output", "runs/metrics_test.json")
    m = json.loads(Path("runs/metrics_test.json").read_text())
    assert "f1_ci_low" in m["strict"]["micro"]
    run("predict", "--split", "dev", "--output", "runs/pred_dev.jsonl")
    with pytest.raises(SystemExit):                                  # dev predictions scored as test
        run("evaluate", "--predictions", "runs/pred_dev.jsonl", "--output", "runs/wrong.json")
    # expanded evaluation arm: sample test residents' other messages, annotate blind, lock as v2
    run("sample-eval", "--split", "test", "--n", "12")
    sheet = pd.read_csv("data/splits/eval_sets/test_to_annotate.csv", dtype=str, keep_default_na=False)
    assert len(sheet) > 0 and "prefill_spans" not in sheet.columns
    assert set(sheet["resident_id"]) <= {gold_by[i]["resident_id"] for i in sp["test"]}
    sheet.loc[:, "gold_spans"] = "[]"
    sheet.loc[sheet.index[-1], "gold_spans"] = ""                       # not yet annotated -> skipped
    sheet.to_csv("annotated_test.csv", index=False)
    run("add-eval", "--split", "test", "--sheet", "annotated_test.csv")
    man = json.loads(Path("data/splits/eval_sets/test_manifest.json").read_text())
    assert man["versions"][-1]["version"] == 2 and len(man["versions"][-1]["ids"]) == len(sheet) - 1
    with pytest.raises(ValueError, match="already"):
        run("add-eval", "--split", "test", "--sheet", "annotated_test.csv")    # cannot add twice
    bad = sheet.head(1).copy(); bad["mediprocity_id"] = "NEWX"; bad["resident_id"] = gold_by[sp["train"][0]]["resident_id"] or "R999"
    bad["gold_spans"] = "[]"; bad.to_csv("bad_eval.csv", index=False)
    with pytest.raises(ValueError, match="not from test residents"):
        run("add-eval", "--split", "test", "--sheet", "bad_eval.csv")
    run("predict", "--split", "test", "--eval-version", "2", "--output", "runs/pred_test_v2.jsonl")
    run("evaluate", "--predictions", "runs/pred_test_v2.jsonl", "--eval-version", "2", "--output", "runs/m_v2.json")
    m2 = json.loads(Path("runs/m_v2.json").read_text())
    assert m2["eval_set"]["version"] == 2 and m2["n_messages"] == m["n_messages"] + len(sheet) - 1
    run("evaluate", "--predictions", "runs/pred_test_v2.jsonl", "--eval-version", "2", "--added-only",
        "--output", "runs/m_v2_added.json")
    run("build-corpus")                                                   # re-protect with the additions
    pool2 = [json.loads(l) for l in Path("data/processed/silver_pool.jsonl").read_text().splitlines()]
    added_ids = set(man["versions"][-1]["ids"])
    assert not added_ids & {r["id"] for r in pool2}
    pre = [json.loads(l) for l in Path("data/processed/pretrain_corpus.jsonl").read_text().splitlines()]
    assert not added_ids & {r["id"] for r in pre}                        # never seen in pretraining
    run("evaluate", "--predictions", "runs/pred_test.jsonl", "--output", "runs/metrics_fac.json", "--by-facility")
    fac = json.loads(Path("runs/metrics_fac.json").read_text())["by_facility"]
    assert sum(v["messages"] for v in fac.values()) == m["n_messages"]

    # leave-one-facility-out on three facilities
    run("lofo", "--facilities", "NH00", "NH01", "NH02")
    import csv
    rows = list(csv.DictReader(open("runs/lofo/lofo_by_facility.csv")))
    assert [r["facility"] for r in rows] == ["NH00", "NH01", "NH02"]
    summ = json.loads(Path("runs/lofo/lofo_summary.json").read_text())
    assert summ["folds"] == 3 and summ["init_from"] == "Stage A checkpoint"
    for f in ("NH00", "NH01", "NH02"):
        fm = json.loads(Path(f"runs/lofo/fold_{f}/metrics.json").read_text())
        assert fm["residents_in_both_train_and_test"] == 0
        assert not Path(f"runs/lofo/fold_{f}/best").exists()        # checkpoints cleaned up

    run("predict", "--input", "data/processed/silver_pool.jsonl", "--output", "runs/pred_pool.jsonl")
    run("loop-round", "--predictions", "runs/pred_pool.jsonl", "--concepts", str(d / "accepted_concepts.csv"),
        "--round", "1")
    # expert-free mode: the lexicon itself serves as the concept list
    run("loop-round", "--predictions", "runs/pred_pool.jsonl", "--lexicon", "data/lexicon/lexicon_seed_v1_gold.csv",
        "--round", "9")
    r9 = json.loads(Path("runs/loop/round_9/round_report.json").read_text())
    assert "lexicon only" in r9["lexicon"]["concept_source"] and r9["lexicon_grew"] is False
    # fully automatic round with the assertion filter switched on
    run("assert-spans", "--predictions", "runs/pred_pool.jsonl", "--output", "runs/assertions_pool.jsonl")
    main(["--config", "cfg.yaml", "--set", "loop.require_affirmed=true", "loop-round", "--predictions",
          "runs/pred_pool.jsonl", "--lexicon", "data/lexicon/lexicon_seed_v1_gold.csv",
          "--assertions", "runs/assertions_pool.jsonl", "--round", "8"])
    r8 = json.loads(Path("runs/loop/round_8/round_report.json").read_text())
    assert "assertion_missing" not in r8["span_status_counts"]
    rr = json.loads(Path("runs/loop/round_1/round_report.json").read_text())
    assert rr["lexicon"]["terms_after"] > rr["lexicon"]["terms_before"]

    # round 2 of Stage B with silver + the expanded lexicon for Stage A
    run("pretrain", "--lexicon", "runs/loop/round_1/lexicon_round1.csv")
    run("train", "--silver", "runs/loop/round_1/silver.jsonl")
    rep_b = json.loads(Path("runs/stage_b/stage_b_report.json").read_text())
    assert rep_b["silver_messages"] == rr["silver_messages"]

    # ---- progressive arm: release half of the training gold into the growing dev/test ----
    run("derive-split", "--name", "prog_r1", "--release", "0.5")
    pr = json.loads(Path("data/splits/prog_r1_report.json").read_text())
    base_sp = json.loads(Path("data/splits/split.json").read_text())
    prog = json.loads(Path("data/splits/prog_r1.json").read_text())
    assert prog["test"] == base_sp["test"] and prog["test_sha256"] == base_sp["test_sha256"]
    assert pr["test_grow"]["messages"] > pr["test"]["messages"] and pr["train"]["messages"] < len(base_sp["train"])
    S = ["--config", "cfg.yaml", "--set", "splits.name=prog_r1"]
    main(S + ["build-corpus"])
    assert Path("data/processed/silver_pool__prog_r1.jsonl").exists()
    main(S + ["--set", "stage_b.output_dir=runs/prog_r1", "train", "--silver", "runs/loop/round_1/silver.jsonl",
              "runs/loop/round_1/silver.jsonl", "--silver-fraction", "0.5", "--dev-set", "dev_grow"])
    rb = json.loads(Path("runs/prog_r1/stage_b_report.json").read_text())
    assert rb["split"] == "prog_r1" and rb["gold_train_messages"] == pr["train"]["messages"]
    main(S + ["predict", "--model", "runs/prog_r1/best", "--split", "test_grow", "--output", "runs/prog_tg.jsonl"])
    main(S + ["evaluate", "--predictions", "runs/prog_tg.jsonl", "--split", "test_grow", "--output", "runs/prog_tg.json"])
    main(S + ["predict", "--model", "runs/prog_r1/best", "--split", "test", "--output", "runs/prog_t.jsonl"])
    main(S + ["evaluate", "--predictions", "runs/prog_t.jsonl", "--split", "test", "--output", "runs/prog_t.json"])
    assert json.loads(Path("runs/prog_t.json").read_text())["n_messages"] == m["n_messages"]   # locked test

    # ---- gold-free arm: all training gold released; silver from the lexicon only ----
    run("derive-split", "--name", "goldfree", "--release", "1.0")
    G = ["--config", "cfg.yaml", "--set", "splits.name=goldfree"]
    main(G + ["build-corpus"])
    with pytest.raises(SystemExit, match="gold training spans"):            # gold-harvested lexicon refused
        main(G + ["lexicon-silver", "--lexicon", "data/lexicon/lexicon_seed_v1_gold.csv", "--output", "runs/x.jsonl"])
    main(G + ["--set", "splits.silver_pool_exclude_heldout_residents=false", "build-corpus"])
    main(G + ["--set", "loop.require_affirmed=false", "lexicon-silver", "--output", "runs/goldfree_silver_r1.jsonl"])
    ls = json.loads(Path("runs/goldfree_silver_r1.report.json").read_text())
    assert ls["silver_messages"] > 0
    with pytest.raises(SystemExit, match="No training data"):
        main(G + ["train"])
    main(G + ["--set", "splits.silver_pool_exclude_heldout_residents=false",
              "--set", "stage_b.output_dir=runs/goldfree_r1", "--set", "stage_b.init_from=" + str(synth["tiny"]),
              "train", "--init", "base", "--silver", "runs/goldfree_silver_r1.jsonl", "--dev-set", "dev_grow"])
    rg = json.loads(Path("runs/goldfree_r1/stage_b_report.json").read_text())
    assert rg["gold_train_messages"] == 0 and rg["silver_messages"] > 0
    main(G + ["predict", "--model", "runs/goldfree_r1/best", "--split", "test_grow", "--output", "runs/gf_tg.jsonl"])
    main(G + ["evaluate", "--predictions", "runs/gf_tg.jsonl", "--split", "test_grow", "--output", "runs/gf_tg.json"])
    gf = json.loads(Path("runs/gf_tg.json").read_text())
    assert gf["eval_set"]["split"] == "test_grow" and gf["n_messages"] > m["n_messages"]

