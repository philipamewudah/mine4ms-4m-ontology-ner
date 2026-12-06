"""Command-line interface. Commands in workflow order:

  Data
    mine4ms prepare           load gold, messages and survey; de-identify; write processed JSONL
    mine4ms split             create (or import) the locked resident-grouped split
    mine4ms build-corpus      Stage A corpus and silver pool, test overlaps removed
  Lexicon
    mine4ms lexicon-coverage  share of gold spans the 4M lexicon catches, per M
    mine4ms harvest           terms from gold TRAINING spans (precision cutoff chosen on dev)
    mine4ms build-lexicon     merge lexicon files (seed first) into a new versioned lexicon
  Model
    mine4ms pretrain          Stage A domain-adaptive pretraining (or --no-lexicon baseline)
    mine4ms train             Stage B 4M fine-tuning (or --init base baseline)
    mine4ms predict           extract 4M spans from a split or a JSONL file
    mine4ms evaluate          strict/partial F1 per M with bootstrap CIs (--by-facility)
    mine4ms summarize         mean and SD over seeds for each run, ranked
    mine4ms ontology-index-umls  local UMLS index (SQLite) from MRCONSO/MRSTY
    mine4ms ontology-map      2a agents: candidates -> retrieval -> mapper + meta-type -> review_2a
    mine4ms ontology-structure  2a inventory + 2b taxonomy (proposer/critic) and relations -> review_2b
    mine4ms ontology-validate 2c: OWL encoding, HermiT, OBO checks, competency questions -> review_2c
    mine4ms ontology-release  release gate; a released version writes the next round's concept table
    mine4ms llm-review        two LLM reviewers fill an expert sheet (demonstration runs)
    mine4ms run-loop          all loop rounds end to end for one arm (--reviewers llm | expert | none)
  Silver-training arms
    mine4ms derive-split      release a share of training gold into growing dev/test (locked sets kept)
    mine4ms lexicon-silver    silver spans from lexicon matches (round 1 of the gold-free arm)
  Sensitivity and expanded evaluation
    mine4ms lofo              leave-one-facility-out analysis
    mine4ms sample-eval       random, blind annotation sheet from dev/test residents' other messages
    mine4ms add-eval          lock annotated messages as the next dev/test evaluation version
  Loop
    mine4ms assert-spans      rule-based assertion status for predicted spans
    mine4ms loop-round        silver filtering, lexicon expansion, expert review exports
    mine4ms audit             silver precision from a completed audit sheet

Every command takes --config (default configs/default.yaml) and repeatable --set key.sub=value
overrides placed before the command name, e.g. `mine4ms --set stage_b.lora_rank=4 train`.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from .config import load_config, set_seed

log = logging.getLogger("mine4ms")


def _p(path) -> Path:
    return Path(path)


def _dump(obj, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def _req(section, section_name: str, key: str):
    """A setting that decides what data the model may see: it must be in the config, never defaulted."""
    if key not in section:
        raise SystemExit(f"configs: {section_name}.{key} is missing. It controls leakage between training and "
                         "evaluation, so it has no default; copy it from the package's configs/default.yaml.")
    return section[key]


def _split_name(cfg) -> str:
    return cfg.splits.get("name") or "split"


def _split_file(cfg, name: str | None = None) -> Path:
    return _p(cfg.splits.dir) / f"{name or _split_name(cfg)}.json"


def _proc(cfg, base: str) -> Path:
    """Processed file for the active split: <base>.jsonl for the main split, <base>__<name>.jsonl
    for a derived split, so arms never overwrite each other's corpus or silver pool."""
    name = _split_name(cfg)
    return _p(cfg.data.processed_dir) / (f"{base}.jsonl" if name == "split" else f"{base}__{name}.jsonl")


def _eval_root(cfg) -> Path:
    name = _split_name(cfg)
    return _p(cfg.splits.dir) if name == "split" else _p(cfg.splits.dir) / name


def _gold_by_split(cfg, name: str, version: int | None = None, added_only: bool = False,
                   internal: bool = False) -> list[dict]:
    """Gold records of a split. For dev/test, `version` > 1 adds the locked evaluation additions
    up to that version (expanded evaluation arm); `added_only` returns just the additions."""
    from .data.io import read_jsonl
    from .data.splits import load_split
    from .eval_sets import additions
    gold = {r["id"]: r for r in read_jsonl(_p(cfg.data.processed_dir) / "gold.jsonl")}
    split = load_split(_split_file(cfg))
    if name not in split and name in ("dev_grow", "test_grow"):
        if not internal:
            raise SystemExit(f"The active split ({_split_name(cfg)!r}) has no {name}: run derive-split and pass "
                             f"--set splits.name=<derived split> to score the growing set")
    key = name if name in split else {"dev_grow": "dev", "test_grow": "test"}.get(name, name)
    base = [gold[i] for i in split[key] if i in gold]
    added = additions(_eval_root(cfg), name, version) if name in ("dev", "test") else []
    if added_only:
        if not added:
            raise SystemExit(f"--added-only needs an evaluation version > 1 for {name}")
        return added
    return base + added


def _tokenizer(path):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path, use_fast=True)
    if not tok.is_fast:
        raise RuntimeError("A fast tokenizer (with offset mapping) is required")
    return tok


# ------------------------------ commands ------------------------------

def cmd_prepare(cfg, args):
    from .data.io import attach_metadata, load_gold, load_messages, messages_to_records, write_jsonl
    from .data.survey import build_survey_notes
    out = _p(cfg.data.processed_dir)
    gold, gstats = load_gold(cfg.data.gold_csv)
    for key in ("gold_csv", "messages", "survey"):
        path = cfg.data.get(key)
        if path and not _p(path).exists():
            raise SystemExit(f"data.{key} points to {path!r}, which does not exist. Fix the path in the config "
                             f"(or set data.{key} to null to run without it).")
    msgs = None
    if cfg.data.messages:
        msgs = load_messages(cfg.data.messages, cfg.data.scrub_names, cfg.data.use_thread_context,
                             cfg.data.context_max_chars)
    meta = attach_metadata(gold, msgs)
    write_jsonl(gold, out / "gold.jsonl")
    report = {"gold": {"messages": len(gold), "spans": sum(len(r["spans"]) for r in gold), **gstats, **meta}}
    if msgs is not None:
        gold_rows = {r["id"] for r in gold} | {r["export_id"] for r in gold if r.get("export_id")}
        unl = messages_to_records(msgs, exclude_ids=gold_rows)      # no gold message counted twice
        write_jsonl(unl, out / "unlabelled_messages.jsonl")
        report["unlabelled_messages"] = len(unl)
    if cfg.data.survey:
        sn = cfg.survey_notes
        excl = set(_p(sn.exclude_incident_ids).read_text().split()) if sn.exclude_incident_ids else None
        notes, srep = build_survey_notes(cfg.data.survey, sn.hindsight_phrases, tuple(sn.include_tiers),
                                         sn.mask_mode, excl, cfg.data.scrub_names)
        write_jsonl(notes, out / "survey_notes.jsonl")
        report["survey_notes"] = srep
    if msgs is not None and meta["matched"] < 0.9 * len(gold):
        log.warning("Only %d of %d gold messages matched a Mediprocity ID. Check that both files use the same "
                    "ID format (e.g. 'M15302' vs '15302') before running split.", meta["matched"], len(gold))
    if msgs is None:
        log.warning("No Mediprocity export loaded: gold messages have no resident IDs, so split cannot group "
                    "by resident.")
    _dump(report, out / "prepare_report.json")
    print(json.dumps(report, indent=2, default=str))


def cmd_split(cfg, args):
    from .data.io import read_jsonl
    from .data.splits import import_split, make_splits, save_split, split_report
    gold = read_jsonl(_p(cfg.data.processed_dir) / "gold.jsonl")
    if cfg.splits.existing_split_file:
        split = import_split(cfg.splits.existing_split_file, {r["id"] for r in gold}, gold,
                             cfg.splits.dev_size, cfg.seed)
        note = f"imported from {cfg.splits.existing_split_file}"
    else:
        policy = _req(cfg.splits, "splits", "unmatched_policy")
        split = make_splits(gold, cfg.splits.test_size, cfg.splits.dev_size, cfg.seed, unmatched_policy=policy)
        note = f"StratifiedGroupKFold by resident, stratified by rarest M present; unmatched: {policy}"
    if _split_name(cfg) != "split":
        raise SystemExit("`split` creates the main split only; use `derive-split` for other arms")
    save_split(split, _split_file(cfg), cfg.seed, force=args.force, note=note)
    rep = split_report(gold, split)
    _dump(rep, _p(cfg.splits.dir) / "split_report.json")
    print(json.dumps(rep, indent=2))


def cmd_build_corpus(cfg, args):
    from .data.io import read_jsonl, write_jsonl
    from .data.splits import drop_test_context, remove_overlap
    proc = _p(cfg.data.processed_dir)
    from .eval_sets import latest_version
    test = (_gold_by_split(cfg, "test_grow", internal=True)                       # locked test + released gold
            + _gold_by_split(cfg, "test", latest_version(_eval_root(cfg), "test"), added_only=False)[
                len(_gold_by_split(cfg, "test")):])                    # + expert evaluation additions
    train_dev = _gold_by_split(cfg, "train") + _gold_by_split(cfg, "dev_grow", internal=True)
    unl = read_jsonl(proc / "unlabelled_messages.jsonl") if (proc / "unlabelled_messages.jsonl").exists() else []
    notes = read_jsonl(proc / "survey_notes.jsonl") if (proc / "survey_notes.jsonl").exists() else []
    unl_kept, rep_unl = remove_overlap(unl, test, cfg.splits.near_duplicate_jaccard)
    notes_kept, rep_notes = remove_overlap(notes, test, cfg.splits.near_duplicate_jaccard)
    unl_kept, n_ctx = drop_test_context(unl_kept, test)       # test text never used as context
    rep_unl["context_blanked"] = n_ctx
    # Residents held out in dev or test: none of their messages may become silver or new gold.
    held = {r["resident_id"] for r in _gold_by_split(cfg, "dev_grow", internal=True) + test if r.get("resident_id")}
    if _req(cfg.splits, "splits", "silver_pool_exclude_heldout_residents"):
        pool = [r for r in unl_kept if r.get("resident_id") and r["resident_id"] not in held]
    else:
        pool = list(unl_kept)
    pool_rep = {"candidates": len(unl_kept), "dropped_heldout_resident":
                sum(1 for r in unl_kept if r.get("resident_id") in held),
                "dropped_no_resident_id": sum(1 for r in unl_kept if not r.get("resident_id")),
                "kept": len(pool)}
    # Stage A may also see gold train/dev texts as unlabelled text; never the test texts.
    pre_unl = [r for r in unl_kept if r.get("resident_id") not in held] \
        if _req(cfg.splits, "splits", "pretrain_exclude_heldout_residents") else unl_kept
    corpus = pre_unl + notes_kept + [{**r, "spans": []} for r in train_dev]
    write_jsonl(corpus, _proc(cfg, "pretrain_corpus"))
    write_jsonl(pool, _proc(cfg, "silver_pool"))
    rep = {"pretrain_corpus": len(corpus),
           "pretrain_messages_from_heldout_residents": sum(1 for r in pre_unl if r.get("resident_id") in held),
           "messages_overlap": rep_unl, "survey_overlap": rep_notes,
           "silver_pool": pool_rep}
    rep["split"] = _split_name(cfg)
    _dump(rep, _proc(cfg, "corpus_report").with_suffix(".json"))
    print(json.dumps(rep, indent=2))


def cmd_pretrain(cfg, args):
    from .data.io import read_jsonl
    from .lexicon import Lexicon
    from .training import train_stage_a
    set_seed(cfg.seed)
    corpus = read_jsonl(_proc(cfg, "pretrain_corpus"))
    lex = None
    if args.no_lexicon:
        if args.lexicon:
            raise SystemExit("--no-lexicon and --lexicon cannot be used together")
        log.info("No-taxonomy baseline: random masking only, span-domain head off")
    else:
        lex_path = args.lexicon or cfg.lexicon.seed_file
        if not lex_path or not _p(lex_path).exists():
            raise SystemExit(f"Lexicon not found at {lex_path!r}. Pass --lexicon FILE, or --no-lexicon for the "
                             "random-masking baseline.")
        lex = Lexicon.load(lex_path)
    tok = _tokenizer(cfg.model.backbone)
    rep = train_stage_a([r["text"] for r in corpus], tok, lex, cfg, cfg.model.backbone,
                        cfg.stage_a.output_dir, cfg.seed, random_only=args.no_lexicon)
    print(json.dumps({k: v for k, v in rep.items() if k != "history"}, indent=2))


def cmd_train(cfg, args):
    from .data.io import load_gold, read_jsonl, read_table
    from .data.splits import drop_test_context
    from .training import train_stage_b
    set_seed(cfg.seed)
    from .eval_sets import all_added_ids
    train = [] if args.no_gold else _gold_by_split(cfg, "train")
    dev = (_gold_by_split(cfg, "dev_grow") if args.dev_set == "dev_grow"
           else _gold_by_split(cfg, "dev", args.dev_version))
    test = _gold_by_split(cfg, "test_grow", internal=True)                        # locked test + any released gold
    test_ids = {r["id"] for r in test}
    held_ids = test_ids | {r["id"] for r in dev + _gold_by_split(cfg, "dev_grow", internal=True)} | all_added_ids(_eval_root(cfg))
    held_res = {r["resident_id"] for r in test + dev + _gold_by_split(cfg, "dev_grow", internal=True) if r.get("resident_id")}
    if not _req(cfg.splits, "splits", "silver_pool_exclude_heldout_residents"):
        held_res = set()          # same rule as build-corpus: evaluation residents' unlabelled messages allowed
    extra_by_id: dict[str, dict] = {}
    for path in args.extra_gold or []:              # expert-annotated active-learning messages
        extra, st = load_gold(path, skip_unannotated=True)
        by = set(read_table(path).get("reviewed_by", []))
        if any(str(x).startswith("llm:") for x in by):
            log.warning("%s was annotated by LLM reviewers %s, not experts (demonstration run)", path, sorted(by))
        clash = [r["id"] for r in extra if r["id"] in held_ids or r.get("resident_id") in held_res]
        if clash:
            raise ValueError(f"{len(clash)} active-learning messages are dev/test messages or come from a "
                             f"dev/test resident: {clash[:5]}")
        log.info("%s: %d annotated messages used, %d not yet annotated skipped", path, len(extra),
                 st["skipped_unannotated"])
        for r in extra:                             # a later file wins for a repeated message
            extra_by_id[r["id"]] = r
    gold_ids = {r["id"] for r in train + dev}
    train += [r for i, r in extra_by_id.items() if i not in gold_ids]
    silver_by_id: dict[str, dict] = {}
    for path in args.silver or []:                 # later files win for a repeated message
        for r in read_jsonl(path):
            if r["id"] in held_ids or r.get("resident_id") in held_res:
                continue
            silver_by_id[r["id"]] = {**r, "source": "silver", "weight": cfg.stage_b.silver_weight}
    silver = sorted(silver_by_id.values(), key=lambda r: r["id"])
    if args.silver_fraction < 1.0:                 # silver-size curve
        import random
        rng = random.Random(cfg.seed)
        silver = rng.sample(silver, round(args.silver_fraction * len(silver)))
    train += silver
    if not any(r.get("source") != "silver" for r in train) and not silver:
        raise SystemExit("No training data: the gold training split is empty (or --no-gold) and no --silver given")
    train, n_tr = drop_test_context(train, test)
    dev, n_dv = drop_test_context(dev, test)
    if n_tr or n_dv:
        log.info("Blanked thread context that was test text: %d train, %d dev records", n_tr, n_dv)
    if args.init == "base":
        init = cfg.model.backbone                    # no-Stage-A baseline
    elif _p(cfg.stage_b.init_from).exists():
        init = cfg.stage_b.init_from
    else:
        raise SystemExit(f"Stage A checkpoint {cfg.stage_b.init_from!r} not found. Run pretrain first, or pass "
                         "--init base to fine-tune the base backbone (no-Stage-A baseline).")
    tok = _tokenizer(init)
    rep = train_stage_b(train, dev, tok, cfg, init, cfg.stage_b.output_dir, cfg.seed)
    rep["active_learning_gold_messages"] = len(extra_by_id)
    rep["gold_train_messages"] = sum(1 for r in train if r.get("source") != "silver")
    rep["silver_files"] = list(args.silver or [])
    rep["silver_fraction"] = args.silver_fraction
    rep["split"] = _split_name(cfg)
    rep["dev_set"] = args.dev_set
    stage_a_rep = _p(init) / ".." / "stage_a_report.json"
    rep["init_from"] = init
    rep["stage_a_masking"] = (json.loads(stage_a_rep.read_text()).get("masking_mode")
                              if args.init != "base" and stage_a_rep.exists() else "none (base backbone)")
    _dump(rep, _p(cfg.stage_b.output_dir) / "stage_b_report.json")
    print(json.dumps({k: v for k, v in rep.items() if k != "history"}, indent=2))


def cmd_predict(cfg, args):
    from .data.io import read_jsonl, write_jsonl
    from .models.tagger import FourMTagger
    from .training import device, predict_records
    model_dir = args.model or str(_p(cfg.stage_b.output_dir) / "best")
    model = FourMTagger.load(model_dir).to(device())
    tok = _tokenizer(model_dir)
    recs = (_gold_by_split(cfg, args.split, args.eval_version, args.added_only) if args.split
            else read_jsonl(args.input))
    preds = predict_records(model, tok, recs, cfg)
    for p in preds:                                  # merged view: one entity, possibly several Ms
        ents = {}
        for s in p["spans"]:
            e = ents.setdefault((s["start"], s["end"]), {"start": s["start"], "end": s["end"], "text": s["text"],
                                                         "m_domains": [], "confidence": {}})
            e["m_domains"].append(s["label"])
            e["confidence"][s["label"]] = s["confidence"]
        p["entities"] = sorted(ents.values(), key=lambda e: e["start"])
    n = write_jsonl(preds, args.output)
    print(f"wrote {n} predictions to {args.output}")


def cmd_evaluate(cfg, args):
    from .data.io import read_jsonl
    from .evaluate import evaluate
    gold = _gold_by_split(cfg, args.split, args.eval_version, args.added_only)
    preds = read_jsonl(args.predictions)
    pred_ids = {p["id"] for p in preds}
    missing = [r["id"] for r in gold if r["id"] not in pred_ids]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(gold)} {args.split} messages have no prediction in "
                         f"{args.predictions}. Was it predicted on a different split?")
    res = evaluate(gold, preds, cfg.evaluate.bootstrap_samples, cfg.evaluate.ci, tuple(cfg.labels), cfg.seed)
    res["eval_set"] = {"split": args.split, "version": args.eval_version or 1, "added_only": args.added_only,
                       "messages": len(gold)}
    if args.by_facility:
        from .lofo import by_facility
        res["by_facility"] = by_facility(gold, preds, tuple(cfg.labels))
    _dump(res, args.output)
    for mode in ("strict", "partial"):
        row = "  ".join(f"{m}={res[mode][m]['f1']:.3f}" for m in list(cfg.labels) + ["micro"])
        print(f"{mode:8s} F1  {row}  macro={res[mode]['macro']['f1']:.3f}")


def cmd_loop_round(cfg, args):
    from .data.io import read_jsonl
    from .lexicon import Lexicon
    from .loop import run_round
    preds = read_jsonl(args.predictions)
    lex_path = args.lexicon or cfg.lexicon.seed_file
    if not lex_path or not _p(lex_path).exists():
        raise SystemExit(f"Lexicon not found at {lex_path!r}; pass the lexicon the current model was pretrained with")
    lex = Lexicon.load(lex_path)
    rep = run_round(preds, args.concepts, lex, cfg.loop.dir, args.round, cfg.loop, args.assertions, cfg.seed)
    print(json.dumps(rep, indent=2, default=str))


def cmd_lofo(cfg, args):
    from .data.io import read_jsonl
    from .lofo import run_lofo
    set_seed(cfg.seed)
    gold = read_jsonl(_p(cfg.data.processed_dir) / "gold.jsonl")
    if args.init == "base":
        init, label = cfg.model.backbone, "base backbone"
    elif _p(cfg.stage_b.init_from).exists():
        init, label = cfg.stage_b.init_from, "Stage A checkpoint"
    else:
        raise SystemExit(f"Stage A checkpoint {cfg.stage_b.init_from!r} not found. Run pretrain first, or pass "
                         "--init base.")
    silver = []
    for path in args.silver or []:
        silver += [{**r, "source": "silver", "weight": cfg.stage_b.silver_weight} for r in read_jsonl(path)]
    out = args.output or cfg.lofo.output_dir
    summ = run_lofo(gold, _tokenizer(init), cfg, init, out, args.facilities, silver,
                    args.keep_models or cfg.lofo.keep_models, label)
    acr = summ["across_facilities"]
    print(f"LOFO over {summ['folds']} facilities (init: {label})")
    for mode in ("strict", "partial"):
        k = f"{mode}_micro_f1"
        print(f"  {mode:8s} micro F1 across facilities: mean={acr[k]['mean']:.3f} sd={acr[k]['sd']:.3f} "
              f"range={acr[k]['min']:.3f}-{acr[k]['max']:.3f}; pooled={summ['pooled'][mode]['micro']['f1']:.3f}")
    print(f"  results: {out}/lofo_by_facility.csv, {out}/lofo_summary.json")


def cmd_lexicon_coverage(cfg, args):
    from .lexicon import Lexicon, coverage
    lex = Lexicon.load(args.lexicon or cfg.lexicon.seed_file)
    rep = coverage(lex, _gold_by_split(cfg, args.split), tuple(cfg.labels), args.top)
    out = args.output or str(_p(cfg.lexicon.dir) / f"coverage_{lex.version}_{args.split}.json")
    _dump(rep, out)
    print(f"lexicon {lex.version}: {len(lex)} terms; messages with a match: "
          f"{rep['messages_with_any_match']}/{rep['messages']}")
    for m, v in rep["by_m"].items():
        cov = "n/a" if v["coverage"] is None else f"{v['coverage']:.1%}"
        print(f"  {m:13s} gold spans={v['gold_spans']:5d}  covered={cov}")
    print(f"  details and most-missed span texts: {out}")


def cmd_harvest(cfg, args):
    import pandas as pd
    from .harvest import harvest
    from .lexicon import Lexicon
    seed = Lexicon.load(args.lexicon or cfg.lexicon.seed_file)
    rows, rep = harvest(_gold_by_split(cfg, "train"), _gold_by_split(cfg, "dev"), seed,
                        cfg.harvest.min_freq, tuple(cfg.harvest.cutoff_grid), tuple(cfg.labels))
    out = _p(args.output or _p(cfg.lexicon.dir) / "gold_train_terms.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["term", "m_domain", "train_freq", "train_precision", "source", "ambiguous"]) \
        .sort_values(["m_domain", "term"]).to_csv(out, index=False)
    _dump(rep, out.with_name(out.stem + "_report.json"))
    sq, hq = rep["dev_quality_seed_only"], rep["dev_quality_with_harvest"]
    print(f"candidates {rep['candidates']}; cutoff {rep['chosen_cutoff']} (chosen on dev); "
          f"terms added {rep['terms_added']} {rep['rows_added_by_m']}")
    print(f"dev coverage {sq['coverage']:.1%} -> {hq['coverage']:.1%}; "
          f"dev match precision {sq['match_precision']:.1%} -> {hq['match_precision']:.1%}")
    print(f"wrote {out} and {out.with_name(out.stem + '_report.json')}")


def cmd_build_lexicon(cfg, args):
    from .lexicon import merge_lexicon_files
    paths = [args.seed or cfg.lexicon.seed_file] + list(args.add or [])
    df = merge_lexicon_files(paths, args.version)
    out = _p(args.output or _p(cfg.lexicon.dir) / f"lexicon_{args.version}.csv")
    df.to_csv(out, index=False)
    print(df.groupby(["m_domain", "source"]).size().to_string() if len(df) < 5000 else len(df))
    print(f"{df['term'].nunique()} terms -> {out}")


def cmd_assert_spans(cfg, args):
    from collections import Counter
    from .assertion import assert_predictions
    from .data.io import read_jsonl, write_jsonl
    rows = assert_predictions(read_jsonl(args.predictions), cfg.assertion.pre_window, cfg.assertion.post_window)
    write_jsonl(rows, args.output)
    counts = Counter(r["assertion"] for r in rows)
    print(f"{len(rows)} spans -> {args.output}: " + ", ".join(f"{k}={v}" for k, v in counts.most_common()))


def cmd_sample_eval(cfg, args):
    from .data.io import read_jsonl
    from .data.splits import load_split
    from .eval_sets import all_added_ids, sample_candidates, write_annotation_sheet, _norm
    if args.split not in ("dev", "test"):
        raise SystemExit("--split must be dev or test")
    split = load_split(_split_file(cfg))
    gold = read_jsonl(_p(cfg.data.processed_dir) / "gold.jsonl")
    by_id = {r["id"]: r for r in gold}
    residents = {by_id[i]["resident_id"] for i in split[args.split] if by_id.get(i, {}).get("resident_id")}
    unl = read_jsonl(_p(cfg.data.processed_dir) / "unlabelled_messages.jsonl")
    used = {r["id"] for r in gold} | {r.get("export_id") for r in gold if r.get("export_id")} | all_added_ids(_eval_root(cfg))
    texts = {_norm(r["text"]) for r in gold}
    n = args.n or cfg.eval_expansion.sample_size
    picked = sample_candidates(unl, residents, used, texts, n, args.seed if args.seed is not None else cfg.seed)
    out = args.output or str(_eval_root(cfg) / "eval_sets" / f"{args.split}_to_annotate.csv")
    write_annotation_sheet(picked, out)
    avail = sum(1 for r in unl if r.get("resident_id") in residents and r["id"] not in used)
    print(f"{len(picked)} {args.split} candidates from {len(residents)} {args.split} residents "
          f"({avail} available) -> {out}")
    print("Annotate blind (no model output), fill gold_spans, then run: mine4ms add-eval --split "
          f"{args.split} --sheet {out}")


def cmd_add_eval(cfg, args):
    from .data.io import read_jsonl
    from .data.splits import load_split
    from .eval_sets import add_version, all_added_ids
    split = load_split(_split_file(cfg))
    gold = read_jsonl(_p(cfg.data.processed_dir) / "gold.jsonl")
    by_id = {r["id"]: r for r in gold}
    residents = {by_id[i]["resident_id"] for i in split[args.split] if by_id.get(i, {}).get("resident_id")}
    used = {r["id"] for r in gold} | {r.get("export_id") for r in gold if r.get("export_id")}
    unl_path = _p(cfg.data.processed_dir) / "unlabelled_messages.jsonl"
    ctx = {r["id"]: r.get("context") for r in read_jsonl(unl_path)} if unl_path.exists() else None
    rep = add_version(_eval_root(cfg), args.split, args.sheet, residents, used, ctx)
    print(json.dumps(rep, indent=2))
    print(f"Score every model on this set with: mine4ms predict --split {args.split} --eval-version "
          f"{rep['version']} ... and evaluate --split {args.split} --eval-version {rep['version']}")
    print("Run `mine4ms build-corpus` again so the new test messages are protected in later steps.")


def cmd_derive_split(cfg, args):
    from .data.io import read_jsonl
    from .data.splits import derive_split, load_split, save_split, split_report
    if args.name == "split":
        raise SystemExit("choose a new name; 'split' is the locked main split")
    base = load_split(_split_file(cfg, "split"))
    gold = read_jsonl(_p(cfg.data.processed_dir) / "gold.jsonl")
    d = derive_split(base, gold, args.release, args.test_share, cfg.seed)
    d.update(derived_from="split", base_test_sha256=base["test_sha256"])
    payload = save_split(d, _split_file(cfg, args.name), cfg.seed, force=args.force,
                         note=f"release={args.release} of the main split's training gold into dev_grow/test_grow")
    assert payload["test_sha256"] == base["test_sha256"], "locked test changed"
    rep = split_report(gold, d)
    rep["released"] = {"dev": len(d["released_dev"]), "test": len(d["released_test"])}
    _dump(rep, _p(cfg.splits.dir) / f"{args.name}_report.json")
    print(json.dumps(rep, indent=2))
    print(f"Use it with: mine4ms --set splits.name={args.name} <command>")


def cmd_lexicon_silver(cfg, args):
    from collections import Counter
    from .assertion import assert_span
    from .data.io import read_jsonl, write_jsonl
    from .lexicon import Lexicon
    import pandas as pd
    lex_path = args.lexicon or cfg.lexicon.seed_file
    lex = Lexicon.load(lex_path)
    src = pd.read_csv(lex_path, dtype=str, keep_default_na=False)
    if not _gold_by_split(cfg, "train") and "source" in src.columns and (src["source"] == "gold_train_span").any():
        raise SystemExit("This split has no gold training data (gold-free arm), but the lexicon contains terms "
                         "harvested from gold training spans. Use a lexicon without them (e.g. seed + RxNorm).")
    pool = read_jsonl(_proc(cfg, "silver_pool"))
    out, by_m, n_amb, n_not_aff = [], Counter(), 0, 0
    for r in pool:
        spans = []
        for h in lex.find(r["text"]):
            if h["label"] is None:
                n_amb += 1
                continue
            if cfg.loop.require_affirmed:
                status, _ = assert_span(r["text"], h["start"], h["end"], cfg.assertion.pre_window,
                                        cfg.assertion.post_window)
                if status != "affirmed":
                    n_not_aff += 1
                    continue
            spans.append({k: h[k] for k in ("start", "end", "label", "text")})
        if spans:
            by_m.update(s["label"] for s in spans)
            out.append({**{k: r.get(k) for k in ("id", "text", "context", "timestamp", "nursing_home", "resident_id")},
                        "spans": spans, "source": "silver", "weight": None})
    if args.max_messages and len(out) > args.max_messages:
        import random
        out = random.Random(cfg.seed).sample(out, args.max_messages)
    write_jsonl(out, args.output)
    rep = {"lexicon": lex.version, "pool": len(pool), "silver_messages": len(out), "spans_by_m": dict(by_m),
           "skipped_multi_m_terms": n_amb, "skipped_not_affirmed": n_not_aff, "split": _split_name(cfg)}
    _dump(rep, _p(args.output).with_suffix(".report.json"))
    print(json.dumps(rep, indent=2))


def cmd_summarize(cfg, args):
    """Mean and SD over seeds for each run, from metrics files matching a pattern."""
    import csv
    import glob
    import statistics
    labels = list(cfg.labels)
    keys = [("strict", "micro"), ("partial", "micro"), ("strict", "macro"), ("partial", "macro")] + \
           [("strict", m) for m in labels] + [("partial", m) for m in labels]
    rows = []
    for run in args.runs:
        files = sorted(glob.glob(args.pattern.replace("{run}", run)))
        if not files:
            raise SystemExit(f"No metrics files for run {run!r} matching {args.pattern.replace('{run}', run)!r}")
        ms = [json.loads(Path(f).read_text(encoding="utf-8")) for f in files]
        sets = {json.dumps(m.get("eval_set", {}).get("split")) + str(m.get("n_messages")) for m in ms}
        if len(sets) > 1:
            raise SystemExit(f"Run {run}: the metrics files were scored on different sets: {files}")
        row = {"run": run, "seeds": len(ms), "messages": ms[0].get("n_messages")}
        for mode, m in keys:
            vals = [x[mode][m]["f1"] for x in ms]
            row[f"{mode}_{m}_f1_mean"] = round(statistics.fmean(vals), 4)
            row[f"{mode}_{m}_f1_sd"] = round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0
        row["files"] = ";".join(files)
        rows.append(row)
    rank_key = f"{args.rank_by}_f1_mean"
    rows.sort(key=lambda r: -r[rank_key])
    out = _p(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{'run':8s} {'seeds':>5s}  {'strict micro':>16s}  {'partial micro':>16s}  " +
          "  ".join(f"{m[:4]:>11s}" for m in labels) + "   (strict per M, mean)")
    for r in rows:
        print(f"{r['run']:8s} {r['seeds']:5d}  {r['strict_micro_f1_mean']:.3f} ± {r['strict_micro_f1_sd']:.3f}   "
              f"{r['partial_micro_f1_mean']:.3f} ± {r['partial_micro_f1_sd']:.3f}   " +
              "  ".join(f"{r[f'strict_{m}_f1_mean']:11.3f}" for m in labels))
    print(f"\nhighest mean {args.rank_by.replace('_', ' ')} F1: {rows[0]['run']}   (table: {out})")
    if len(rows) > 1:
        a, b = rows[0], rows[1]
        gap = a[rank_key] - b[rank_key]
        sd = max(a[f"{args.rank_by}_f1_sd"], b[f"{args.rank_by}_f1_sd"])
        if sd and gap < sd:
            print(f"note: the gap to {b['run']} ({gap:.3f}) is smaller than the seed SD ({sd:.3f}); "
                  "treat the top two as tied")


def cmd_ontology_index_umls(cfg, args):
    from .ontology.umls import build_index
    oc = cfg.ontology
    meta = args.meta_dir or oc.umls.meta_dir
    if not meta:
        raise SystemExit("Pass --meta-dir (the UMLS release's META folder) or set ontology.umls.meta_dir")
    db = args.db or oc.umls.db
    print(json.dumps(build_index(meta, db, list(oc.umls.sources), dict(oc.m_semantic_types)), indent=2))


def _version_dir(cfg, version: str) -> Path:
    return _p(cfg.ontology.dir) / version


def cmd_ontology_map(cfg, args):
    from .ontology.llm import make_llm
    from .ontology.workflow import map_candidates
    oc = cfg.ontology
    if not _p(args.candidates).exists():
        raise SystemExit(f"{args.candidates} not found")
    umls = None
    if oc.umls.db and not args.no_umls:
        from .ontology.umls import UMLSIndex
        umls = UMLSIndex(oc.umls.db)
    out = _version_dir(cfg, args.version)
    if (out / "mapping.csv").exists() and not args.force:
        raise SystemExit(f"{out}/mapping.csv exists; pass --force to remap (cached LLM answers are reused)")
    prev = _version_dir(cfg, args.previous) if args.previous else None
    rep = map_candidates(args.candidates, out, oc, make_llm(oc.llm), umls, prev)
    print(json.dumps(rep, indent=2, default=str))
    print(f"\nfirst expert gate: {out / 'review_2a.csv'} ({rep['review_rows']} rows)")


def _umls(cfg, off=False):
    oc = cfg.ontology
    if not oc.umls.db or off:
        return None
    from .ontology.umls import UMLSIndex
    return UMLSIndex(oc.umls.db)


def _need(path, what):
    if path and not _p(path).exists():
        raise SystemExit(f"{what} {path} not found")


def cmd_ontology_structure(cfg, args):
    from .ontology.llm import make_llm
    from .ontology.structure import build_structure
    from .ontology.taxonomy import EncoderEmbedder
    vdir = _version_dir(cfg, args.version)
    if not (vdir / "mapping.csv").exists():
        raise SystemExit(f"{vdir}/mapping.csv not found; run ontology-map --version {args.version} first")
    for p, w in ((args.review, "Review sheet"), (args.predictions, "Predictions"), (args.assertions, "Assertions")):
        _need(p, w)
    prev = _version_dir(cfg, args.previous) if args.previous else None
    tc = cfg.ontology.taxonomy
    emb_path, pooling = args.embedding_model, "mean"
    if not emb_path:
        if tc.embedding_model in (None, "stage_a"):
            emb_path = cfg.stage_b.init_from if _p(cfg.stage_b.init_from).exists() else cfg.model.backbone
        else:
            emb_path, pooling = tc.embedding_model, tc.embedding_pooling
    rep = build_structure(vdir, args.version, cfg.ontology, make_llm(cfg.ontology.llm),
                          EncoderEmbedder(str(emb_path), pooling),
                          args.review, prev, _umls(cfg, args.no_umls), args.predictions, args.assertions)
    print(json.dumps(rep, indent=2, default=str))
    print(f"\nsecond expert gate: {vdir / 'review_2b.csv'} ({rep['review_2b_rows']} rows)")


def cmd_ontology_validate(cfg, args):
    from .ontology.release import validate_version
    vdir = _version_dir(cfg, args.version)
    if not (vdir / "2b" / "concepts.csv").exists():
        raise SystemExit(f"{vdir}/2b not found; run ontology-structure --version {args.version} first")
    _need(args.review, "Review sheet")
    rep = validate_version(vdir, args.version, cfg.ontology, args.review)
    show = {k: rep[k] for k in ("concepts", "relations", "concepts_by_type", "concepts_by_domain", "placement",
                                "cq_answerable", "cq_total")}
    show["structure_errors"] = rep["structure"]["errors"]
    show["obo"] = rep["obo"]
    show["reasoner"] = {k: v for k, v in rep["reasoner"].items() if k != "unsatisfiable"}
    print(json.dumps(show, indent=2, default=str))
    print(f"\nthird expert gate: {vdir / 'review_2c.csv'} ({rep['review_2c_rows']} rows)")


def cmd_ontology_release(cfg, args):
    from .ontology.release import release_version
    vdir = _version_dir(cfg, args.version)
    _need(args.review, "Review sheet")
    rep = release_version(vdir, args.version, cfg.ontology, args.review)
    print(json.dumps({k: v for k, v in rep.items() if k != "checks"} |
                     {"checks": {k: v["pass"] for k, v in rep["checks"].items()}}, indent=2, default=str))
    print(f"\n{args.version} {'RELEASED' if rep['released'] else 'NOT released (failed: ' + ', '.join(rep['failed_gates']) + ')'}")


def cmd_llm_review(cfg, args):
    from .llm_review import review_sheet
    out = args.output or str(_p(args.sheet).with_name(_p(args.sheet).stem + "_reviewed.csv"))
    print(json.dumps(review_sheet(args.sheet, out, cfg, kind=args.kind), indent=2))


def cmd_run_loop(cfg, args):
    from .run_loop import Runner
    base = ["--config", args.config] + [x for s in args.set for x in ("--set", s)]
    text = _p(args.config).read_text(encoding="utf-8") + "\n".join(args.set)
    Runner(cfg, args, base, text).run()


def cmd_audit(cfg, args):
    from .loop import audit_precision
    print(json.dumps(audit_precision(args.sheet), indent=2))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="mine4ms", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="config override; repeat for several, e.g. --set a.b=1 --set c=2")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    s = sub.add_parser("split"); s.add_argument("--force", action="store_true")
    sub.add_parser("build-corpus")
    s = sub.add_parser("pretrain"); s.add_argument("--lexicon")
    s.add_argument("--no-lexicon", action="store_true", help="no-taxonomy baseline: random masking only")
    s = sub.add_parser("train"); s.add_argument("--silver", nargs="*"); s.add_argument("--extra-gold", nargs="*")
    s.add_argument("--init", choices=["stage_a", "base"], default="stage_a",
                   help="base = fine-tune plain BioClinicalBERT (no-Stage-A baseline)")
    s.add_argument("--dev-version", type=int, default=1, help="dev evaluation version for early stopping")
    s.add_argument("--dev-set", choices=["dev", "dev_grow"], default="dev", help="dev set for early stopping")
    s.add_argument("--no-gold", action="store_true", help="train on silver only (ignore the gold training split)")
    s.add_argument("--silver-fraction", type=float, default=1.0, help="use this share of the silver (size curve)")
    s = sub.add_parser("predict"); s.add_argument("--model")
    s.add_argument("--split", choices=["train", "dev", "test", "dev_grow", "test_grow"])
    s.add_argument("--eval-version", type=int, help="dev/test evaluation version (1 = original; >1 adds locked additions)")
    s.add_argument("--added-only", action="store_true", help="only the evaluation additions of that version")
    s.add_argument("--input"); s.add_argument("--output", required=True)
    s = sub.add_parser("evaluate"); s.add_argument("--predictions", required=True)
    s.add_argument("--split", default="test", choices=["train", "dev", "test", "dev_grow", "test_grow"])
    s.add_argument("--output", required=True)
    s.add_argument("--by-facility", action="store_true", help="also report F1 per nursing home")
    s.add_argument("--eval-version", type=int, help="dev/test evaluation version (1 = original)")
    s.add_argument("--added-only", action="store_true", help="score only the evaluation additions")
    s = sub.add_parser("loop-round"); s.add_argument("--predictions", required=True)
    s.add_argument("--concepts", help="reviewed concept_candidates.csv from the previous round (status=accept) or "
                                      "an ontology concept table; omit and the lexicon alone is the concept list")
    s.add_argument("--assertions"); s.add_argument("--lexicon")
    s.add_argument("--round", type=int, required=True)
    s = sub.add_parser("audit"); s.add_argument("--sheet", required=True)
    s = sub.add_parser("derive-split"); s.add_argument("--name", required=True)
    s.add_argument("--release", type=float, required=True, help="share of training gold moved to dev_grow/test_grow")
    s.add_argument("--test-share", type=float, default=0.67, help="share of released residents going to test_grow")
    s.add_argument("--force", action="store_true")
    s = sub.add_parser("lexicon-silver"); s.add_argument("--lexicon"); s.add_argument("--output", required=True)
    s.add_argument("--max-messages", type=int)
    s = sub.add_parser("sample-eval"); s.add_argument("--split", required=True, choices=["dev", "test"])
    s.add_argument("--n", type=int); s.add_argument("--seed", type=int); s.add_argument("--output")
    s = sub.add_parser("add-eval"); s.add_argument("--split", required=True, choices=["dev", "test"])
    s.add_argument("--sheet", required=True)
    s = sub.add_parser("summarize"); s.add_argument("--runs", nargs="+", required=True)
    s.add_argument("--pattern", required=True, help='glob with {run}, e.g. "runs/{run}/metrics_dev*.json"')
    s.add_argument("--rank-by", default="strict_micro",
                   choices=["strict_micro", "partial_micro", "strict_macro", "partial_macro"])
    s.add_argument("--output", required=True)
    s = sub.add_parser("ontology-index-umls"); s.add_argument("--meta-dir"); s.add_argument("--db")
    s = sub.add_parser("ontology-map"); s.add_argument("--candidates", required=True)
    s.add_argument("--version", required=True, help="e.g. v0.1"); s.add_argument("--previous", help="e.g. v0.1")
    s.add_argument("--no-umls", action="store_true"); s.add_argument("--force", action="store_true")
    s = sub.add_parser("ontology-structure"); s.add_argument("--version", required=True)
    s.add_argument("--review", help="review_2a.csv with expert columns filled; omit without experts")
    s.add_argument("--previous", help="last released version, e.g. v0.1")
    s.add_argument("--predictions", help="pool predictions (evidence layer, relation candidates)")
    s.add_argument("--assertions")
    s.add_argument("--embedding-model", help="encoder for concept representations (overrides "
                                            "ontology.taxonomy.embedding_model; mean pooling)")
    s.add_argument("--no-umls", action="store_true")
    s = sub.add_parser("ontology-validate"); s.add_argument("--version", required=True)
    s.add_argument("--review", help="review_2b.csv with expert columns filled; omit without experts")
    s = sub.add_parser("ontology-release"); s.add_argument("--version", required=True)
    s.add_argument("--review", help="review_2c.csv with expert columns filled; omit without experts")
    s = sub.add_parser("llm-review"); s.add_argument("--sheet", required=True)
    s.add_argument("--output", help="default: <sheet>_reviewed.csv next to the sheet")
    s.add_argument("--kind", choices=["audit", "active_learning", "ontology", "ontology_2b", "ontology_2c", "concepts"])
    s = sub.add_parser("run-loop"); s.add_argument("--name", required=True, help="arm folder, e.g. runs/loop_llm")
    s.add_argument("--rounds", type=int, default=3)
    s.add_argument("--reviewers", choices=["llm", "expert", "none"], required=True,
                   help="llm: two LLM reviewers fill the expert sheets (demonstration); expert: stop for human "
                        "review; none: no reviews (automatic filters only)")
    s.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    s.add_argument("--start-model", required=True, help="round 0 model, e.g. runs/A3/stage_b/best")
    s.add_argument("--start-backbone", required=True, help="its Stage A backbone, e.g. runs/A3/stage_a/backbone")
    s.add_argument("--start-lexicon", required=True, help="the lexicon it was pretrained with")
    s.add_argument("--pool", default="data/processed/silver_pool.jsonl")
    s.add_argument("--candidates", type=int, default=1000, help="concept candidates exported per round")
    s.add_argument("--no-ontology", action="store_true", help="lexicon-only loop (no ontology versions)")
    s.add_argument("--release", type=float, nargs="+", default=[0.0],
                   help="share of training gold moved into the growing dev/test per round, e.g. 0 0.5 1.0")
    s.add_argument("--active-learning", action="store_true",
                   help="add reviewer-annotated active-learning messages to training (off by default)")
    s.add_argument("--allow-config-change", action="store_true",
                   help="resume even though the configuration changed (only for changes that cannot affect results)")
    s.add_argument("--baseline-metrics", help='round 0 dev metrics glob, e.g. "runs/A3/metrics_dev*.json"')
    s = sub.add_parser("assert-spans"); s.add_argument("--predictions", required=True)
    s.add_argument("--output", required=True)
    s = sub.add_parser("lexicon-coverage"); s.add_argument("--lexicon")
    s.add_argument("--split", default="train", choices=["train", "dev"]); s.add_argument("--top", type=int, default=25)
    s.add_argument("--output")
    s = sub.add_parser("harvest"); s.add_argument("--lexicon"); s.add_argument("--output")
    s = sub.add_parser("build-lexicon"); s.add_argument("--version", required=True); s.add_argument("--seed")
    s.add_argument("--add", nargs="*", help="lexicon CSVs to add after the seed"); s.add_argument("--output")
    s = sub.add_parser("lofo"); s.add_argument("--init", choices=["stage_a", "base"], default="stage_a")
    s.add_argument("--facilities", nargs="*", help="only these facilities (default: all)")
    s.add_argument("--silver", nargs="*"); s.add_argument("--output"); s.add_argument("--keep-models", action="store_true")
    return ap


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config, args.set)
    if args.cmd == "predict" and not (args.split or args.input):
        ap.error("predict needs --split or --input")
    {"prepare": cmd_prepare, "split": cmd_split, "build-corpus": cmd_build_corpus, "pretrain": cmd_pretrain,
     "train": cmd_train, "predict": cmd_predict, "evaluate": cmd_evaluate, "loop-round": cmd_loop_round,
     "audit": cmd_audit, "lofo": cmd_lofo,
     "lexicon-coverage": cmd_lexicon_coverage, "harvest": cmd_harvest, "build-lexicon": cmd_build_lexicon,
     "assert-spans": cmd_assert_spans, "sample-eval": cmd_sample_eval, "add-eval": cmd_add_eval,
     "derive-split": cmd_derive_split, "lexicon-silver": cmd_lexicon_silver, "summarize": cmd_summarize,
     "ontology-index-umls": cmd_ontology_index_umls, "ontology-map": cmd_ontology_map,
     "ontology-structure": cmd_ontology_structure, "ontology-validate": cmd_ontology_validate,
     "ontology-release": cmd_ontology_release, "llm-review": cmd_llm_review, "run-loop": cmd_run_loop}[args.cmd](cfg, args)


if __name__ == "__main__":
    main()
