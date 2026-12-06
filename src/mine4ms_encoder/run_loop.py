"""Run the full encoder-ontology loop (Figure 1, with all of Figure 3), round by round, for one arm.

    mine4ms run-loop --name runs/loop_full --rounds 3 --reviewers llm --release 0 0.5 1.0 ...

Per round r (folder <name>/round_r):
  1. Growing evaluation sets: a `--release` share of the training gold moves, by whole residents,
     into dev_grow/test_grow (nested releases; the locked dev/test never change). At 1.0 all gold
     is evaluation data and training is silver only.
  2. The teacher (round 0 model, then the previous round's first-seed model) labels the silver pool;
     messages of evaluation residents are removed; assertion status is tagged.
  3. loop-round: silver filtered with the current lexicon and the LAST RELEASED ontology version's
     concept table (none in round 1: the lexicon-only comparison).
  4. Silver audit (reviewers); active learning only with --active-learning.
  5. Stage A again if the lexicon grew; Stage B per seed (silver + remaining training gold);
     metrics on the locked dev and, when gold was released, on the growing dev.
  6. Ontology version v0.r through all of Figure 3: map (2a agents) -> review 2a -> structure
     (inventory, taxonomy with critic loop, relations, structural checks) -> review 2b -> validate
     (OWL, HermiT, OBO checks, competency questions) -> review 2c -> release gate. Only a released
     version feeds the next round; otherwise the last released version stays in use.
  7. A progress row: encoder metrics next to the ontology version's metrics (Figure 4).
Every step is skipped when its output exists, so a stopped run resumes; the run refuses to resume
if the configuration changed. Test is never scored here.
"""
from __future__ import annotations

import glob
import hashlib
import json
import logging
import shutil
import statistics
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger(__name__)


def _done(path) -> bool:
    return Path(path).exists()


def _mean(files, key=("strict", "micro", "f1")):
    vals = []
    for f in files:
        d = json.loads(Path(f).read_text(encoding="utf-8"))
        for k in key:
            d = d[k]
        vals.append(d)
    return (round(statistics.fmean(vals), 4), round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0) \
        if vals else (None, None)


class Runner:
    def __init__(self, cfg, args, base_argv: list[str], config_text: str):
        self.cfg, self.a, self.base = cfg, args, base_argv
        self.name = Path(args.name)
        self.onto_dir = self.name / "ontology"
        self.sets = [f"loop.dir={self.name}", f"ontology.dir={self.onto_dir}",
                     f"loop.concept_candidates_size={args.candidates}"]
        self.fingerprint = hashlib.sha256((config_text + json.dumps(vars(args), sort_keys=True, default=str))
                                          .encode("utf-8")).hexdigest()[:16]
        rel = list(args.release or [0.0])
        self.release = (rel + [rel[-1]] * args.rounds)[: args.rounds]
        if any(b < a for a, b in zip(self.release, self.release[1:])) or not all(0 <= x <= 1 for x in self.release):
            raise SystemExit("--release must be non-decreasing shares between 0 and 1, one per round")

    def cli(self, *argv, sets=()):
        from .cli import main
        full = list(self.base)
        for s in list(self.sets) + list(sets):
            full += ["--set", s]
        full += [str(x) for x in argv]
        log.info("run-loop: mine4ms %s", " ".join(full))
        main(full)

    # ------------------------------------------------------------------ reviews
    def review(self, sheet: Path) -> Path | None:
        mode = self.a.reviewers
        if mode == "none" or not Path(sheet).exists():
            return None
        out = sheet.with_name(sheet.stem + "_reviewed.csv")
        if _done(out):
            return out
        if mode == "expert":
            raise SystemExit(f"Waiting for expert review: fill {sheet} and save it as {out}, then rerun the "
                             "same run-loop command to continue.")
        from .llm_review import review_sheet
        rep = review_sheet(sheet, out, self.cfg, self.reviewers())
        log.info("LLM review of %s: %s", sheet.name, json.dumps({k: v for k, v in rep.items() if k != "reviewers"}))
        return out

    def reviewers(self):
        if not hasattr(self, "_rev"):
            from .llm_review import make_reviewers
            self._rev = make_reviewers(self.cfg)
        return self._rev

    # ------------------------------------------------------------------ manifest
    def manifest(self):
        a = self.a
        path = self.name / "run_manifest.json"
        if path.exists():
            m = json.loads(path.read_text(encoding="utf-8"))
            if m.get("reviewers") != a.reviewers:
                raise SystemExit(f"{self.name} was started with --reviewers {m.get('reviewers')}; use a new --name "
                                 "for a different reviewer mode so results never mix")
            if m.get("config_fingerprint") != self.fingerprint and not a.allow_config_change:
                raise SystemExit(f"{self.name} was started with a different configuration or run-loop arguments "
                                 f"(fingerprint {m.get('config_fingerprint')} vs {self.fingerprint}). Resuming would "
                                 "mix settings across rounds. Use a new --name, or --allow-config-change if the "
                                 "change cannot affect results (e.g. a path).")
            return
        path.write_text(json.dumps({
            "reviewers": a.reviewers, "rounds": a.rounds, "release": self.release, "seeds": a.seeds,
            "start_model": a.start_model, "start_backbone": a.start_backbone, "start_lexicon": a.start_lexicon,
            "ontology": not a.no_ontology, "active_learning": a.active_learning,
            "config_fingerprint": self.fingerprint,
            "note": ("LLM reviewers stand in for experts: demonstration only" if a.reviewers == "llm" else ""),
            "llm_reviewers": ([self.cfg.llm_review.reviewer_1["model"], self.cfg.llm_review.reviewer_2["model"]]
                              if a.reviewers == "llm" else None),
            "created_utc": datetime.now(timezone.utc).isoformat()}, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------ growing evaluation sets
    def split_for(self, r: int) -> str | None:
        f = self.release[r - 1]
        if f <= 0:
            return None
        name = f"{self.name.name}_release{int(round(f * 100)):03d}"
        if not _done(Path(self.cfg.splits.dir) / f"{name}.json"):
            self.cli("derive-split", "--name", name, "--release", f)
        return name

    def held_residents(self, split_name: str | None) -> set:
        from .data.io import read_jsonl
        from .data.splits import load_split
        sp = load_split(Path(self.cfg.splits.dir) / f"{split_name or 'split'}.json")
        gold = {r["id"]: r for r in read_jsonl(Path(self.cfg.data.processed_dir) / "gold.jsonl")}
        ids = set(sp["dev"]) | set(sp["test"]) | set(sp.get("dev_grow", [])) | set(sp.get("test_grow", []))
        return {gold[i]["resident_id"] for i in ids if i in gold and gold[i].get("resident_id")}

    # ------------------------------------------------------------------ the loop
    def run(self):
        a = self.a
        self.name.mkdir(parents=True, exist_ok=True)
        self.manifest()
        teacher, backbone, lexicon = a.start_model, a.start_backbone, a.start_lexicon
        concepts, released, extra_gold = None, None, []
        progress = []
        for r in range(1, a.rounds + 1):
            R = self.name / f"round_{r}"
            R.mkdir(parents=True, exist_ok=True)
            split = self.split_for(r)
            ssets = [f"splits.name={split}"] if split else []
            pool_pred = self.name / f"pred_pool_r{r}.jsonl"
            asr = self.name / f"assertions_r{r}.jsonl"
            if not _done(pool_pred):
                raw = self.name / f"pred_pool_r{r}_all.jsonl"
                if not _done(raw):
                    self.cli("predict", "--model", teacher, "--input", a.pool, "--output", raw)
                from .data.io import read_jsonl, write_jsonl
                allp = read_jsonl(raw)
                if self.cfg.splits.silver_pool_exclude_heldout_residents:
                    held = self.held_residents(split)
                    keep = [p for p in allp if p.get("resident_id") not in held]
                else:
                    keep = allp                    # the setting allows evaluation residents' unlabelled messages
                if not keep:
                    raise SystemExit(f"round {r}: no silver pool messages are left after removing the evaluation "
                                     f"residents' messages (release share {self.release[r - 1]}). Either release "
                                     "less gold, or set splits.silver_pool_exclude_heldout_residents: false for this "
                                     "arm and report that evaluation residents' unlabelled messages were used.")
                write_jsonl(keep, pool_pred)
                log.info("round %d: %d of %d pool messages kept after removing evaluation residents' messages",
                         r, len(keep), len(allp))
            if not _done(asr):
                self.cli("assert-spans", "--predictions", pool_pred, "--output", asr)
            if not _done(R / "round_report.json"):
                extra = ["--concepts", concepts] if concepts else []
                self.cli("loop-round", "--predictions", pool_pred, "--assertions", asr, "--lexicon", lexicon,
                         *extra, "--round", r)
            rr = json.loads((R / "round_report.json").read_text(encoding="utf-8"))
            audit = self.review(R / "audit_sample.csv")
            if audit and not _done(R / "audit_result.json"):
                from .loop import audit_precision
                (R / "audit_result.json").write_text(json.dumps(audit_precision(audit), indent=2), encoding="utf-8")
            if a.active_learning:
                al = self.review(R / "active_learning.csv")
                if al and Path(al).stat().st_size > 0:
                    extra_gold.append(str(al))
            if rr.get("lexicon_grew"):
                if not _done(R / "stage_a" / "backbone"):
                    self.cli("pretrain", "--lexicon", R / f"lexicon_round{r}.csv",
                             sets=[f"stage_a.output_dir={R / 'stage_a'}"])
                backbone = str(R / "stage_a" / "backbone")
            for k, seed in enumerate(a.seeds):
                sfx = "" if k == 0 else f"_s{seed}"
                out = R / f"stage_b{sfx}"
                bset = ssets + [f"seed={seed}", f"stage_b.init_from={backbone}", f"stage_b.output_dir={out}"]
                if not _done(out / "best"):
                    g = ["--extra-gold", *extra_gold] if extra_gold else []
                    self.cli("train", "--silver", R / "silver.jsonl", *g, sets=bset)
                if not _done(R / f"metrics_dev{sfx}.json"):
                    self.cli("predict", "--model", out / "best", "--split", "dev", "--output",
                             R / f"pred_dev{sfx}.jsonl", sets=ssets)
                    self.cli("evaluate", "--predictions", R / f"pred_dev{sfx}.jsonl", "--split", "dev",
                             "--output", R / f"metrics_dev{sfx}.json", sets=ssets)
                if split and not _done(R / f"metrics_devgrow{sfx}.json"):
                    self.cli("predict", "--model", out / "best", "--split", "dev_grow", "--output",
                             R / f"pred_devgrow{sfx}.jsonl", sets=ssets)
                    self.cli("evaluate", "--predictions", R / f"pred_devgrow{sfx}.jsonl", "--split", "dev_grow",
                             "--output", R / f"metrics_devgrow{sfx}.json", sets=ssets)
            onto = {}
            if not a.no_ontology:
                onto = self.ontology_round(r, R, pool_pred, asr, backbone, released)
                if onto.get("released"):
                    concepts, released = onto["concept_table"], onto["version"]
            teacher, lexicon = str(R / "stage_b" / "best"), str(R / f"lexicon_round{r}.csv")
            progress.append(self.progress_row(r, R, rr, split, onto, released))
            self.write_progress(progress)
        self.summarize()

    def ontology_round(self, r, R, pool_pred, asr, backbone, released) -> dict:
        ver = f"v0.{r}"
        vdir = self.onto_dir / ver
        prev = ["--previous", released] if released else []
        if not _done(vdir / "mapping.csv"):
            self.cli("ontology-map", "--candidates", R / "concept_candidates.csv", "--version", ver, *prev)
        if not _done(vdir / "2b" / "summary_2b.json"):
            rev = self.review(vdir / "review_2a.csv")
            emb = ["--embedding-model", backbone] if self.cfg.ontology.taxonomy.embedding_model in (None, "stage_a") else []
            self.cli("ontology-structure", "--version", ver, *prev, "--predictions", pool_pred,
                     "--assertions", asr, *emb, *(["--review", rev] if rev else []))
        if not _done(vdir / "validation_report.json"):
            rev = self.review(vdir / "review_2b.csv")
            self.cli("ontology-validate", "--version", ver, *(["--review", rev] if rev else []))
        if not _done(vdir / "release.json"):
            rev = self.review(vdir / "review_2c.csv")
            self.cli("ontology-release", "--version", ver, *(["--review", rev] if rev else []))
        rel = json.loads((vdir / "release.json").read_text(encoding="utf-8"))
        h = rel["checks"]["reasoner"]["detail"]
        if not h.get("ran") and not self.cfg.ontology.gates.allow_no_reasoner:
            raise SystemExit(f"ontology {ver}: the reasoner did not run ({h.get('reason')}). This is a tooling "
                             "problem, not a property of the ontology, so the loop stops instead of continuing "
                             f"without an ontology. Fix it, delete {vdir / 'validation_report.json'} and "
                             f"{vdir / 'release.json'}, and rerun the same command.")
        if not rel["released"]:
            log.warning("ontology %s was NOT released (failed: %s); round %d keeps %s", ver, rel["failed_gates"],
                        r + 1, released or "the lexicon only")
        return {"version": ver, "released": rel["released"], "concept_table": str(vdir / "concept_table.csv"),
                "release": rel, "validation": json.loads((vdir / "validation_report.json").read_text(encoding="utf-8"))}

    def progress_row(self, r, R, rr, split, onto, released) -> dict:
        dev = sorted(R.glob("metrics_dev.json")) + sorted(R.glob("metrics_dev_s*.json"))
        grow = sorted(R.glob("metrics_devgrow*.json"))
        rep = json.loads((R / "stage_b" / "stage_b_report.json").read_text(encoding="utf-8")) \
            if (R / "stage_b" / "stage_b_report.json").exists() else {}
        pool_n = sum(1 for _ in open(self.name / f"pred_pool_r{r}.jsonl", encoding="utf-8"))
        row = {"round": r, "release_share": self.release[r - 1], "split": split or "split", "pool_messages": pool_n,
               "gold_train_messages": rep.get("gold_train_messages"), "silver_spans": rr.get("silver_spans"),
               **{f"silver_{m}": n for m, n in (rr.get("silver_spans_by_m") or {}).items()},
               "concept_list": rr["lexicon"].get("concept_source"), "lexicon_terms": rr["lexicon"].get("terms_after"),
               "dev_strict_micro": _mean(dev)[0], "dev_strict_micro_sd": _mean(dev)[1],
               "dev_partial_micro": _mean(dev, ("partial", "micro", "f1"))[0],
               "devgrow_strict_micro": _mean(grow)[0], "devgrow_strict_micro_sd": _mean(grow)[1]}
        for m in self.cfg.labels:
            row[f"dev_strict_{m}"] = _mean(dev, ("strict", m, "f1"))[0]
        if onto:
            v, s = onto["validation"], onto["release"]
            row.update({"ontology_version": onto["version"], "ontology_released": onto["released"],
                        "ontology_failed_gates": "|".join(s["failed_gates"]), "concepts": v["concepts"],
                        "relations": v["relations"], "multi_domain_concepts": v["multi_domain"],
                        "placed": v["placement"].get("placed", 0), "directly_under_type": v["structure"]["directly_under_type"],
                        "structure_errors": sum(v["structure"]["errors"].values()), "obo_errors": v["obo"]["errors"],
                        "definition_coverage": v["obo"]["definition_coverage"],
                        "hermit_consistent": v["reasoner"].get("consistent"), "cq_answerable": v["cq_answerable"],
                        "concept_table_terms": s["concept_table_terms"],
                        "ontology_in_use_next_round": released or ""})
            for m, n in v["concepts_by_domain"].items():
                row[f"concepts_{m}"] = n
        return row

    def write_progress(self, rows):
        import pandas as pd
        pd.DataFrame(rows).to_csv(self.name / "progress.csv", index=False)

    def summarize(self):
        comp = self.name / "compare"
        for kind, pat in (("lockeddev", "metrics_dev.json|metrics_dev_s*.json"), ("growdev", "metrics_devgrow*.json")):
            runs = []
            if kind == "lockeddev" and self.a.baseline_metrics:
                files = sorted(glob.glob(self.a.baseline_metrics))
                if files:
                    (comp / "round_0").mkdir(parents=True, exist_ok=True)
                    for f in files:
                        shutil.copy(f, comp / "round_0" / Path(f).name.replace("metrics_dev", "m_lockeddev"))
                    runs.append("round_0")
            for r in range(1, self.a.rounds + 1):
                src = [f for p in pat.split("|") for f in sorted((self.name / f"round_{r}").glob(p))]
                if src:
                    d = comp / f"round_{r}"
                    d.mkdir(parents=True, exist_ok=True)
                    for f in src:
                        new = f.name.replace("metrics_devgrow", "m_growdev") if "devgrow" in f.name else \
                            f.name.replace("metrics_dev", "m_lockeddev")
                        shutil.copy(f, d / new)
                    runs.append(f"round_{r}")
            if runs:
                self.cli("summarize", "--runs", *runs, "--pattern", f"{comp}/{{run}}/m_{kind}*.json",
                         "--output", comp / f"summary_{kind}.csv")
