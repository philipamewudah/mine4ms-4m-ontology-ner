# MINE4Ms 4M entity recognition encoder

Code for the 4M entity recognition encoder (Medication, Mentation, Mobility, What Matters) in
nursing-home care-team text, and for its loop with the 4M ontology.

- **Stage A, domain-adaptive pretraining:** BioClinicalBERT with hybrid masking: random tokens
  plus whole 4M-lexicon phrases, with a span-domain head that guesses each masked phrase's M
  (4 Ms + none).
- **Stage B, 4M fine-tuning:** layers 1–8 shared and fine-tuned; layers 9–12 frozen, with a
  LoRA adapter per M on the attention Q and V projections; four independent Linear + CRF
  B/I/O taggers, so one span can carry more than one M. The loss is weighted or focal per M.
- **Loop:** silver spans filtered by confidence, lexicon or concept fit, and assertion status,
  with three exports for expert review each round: a silver audit sheet, candidate concepts to
  accept or reject (which grow the lexicon), and messages for full annotation. It can also run
  without experts. The expert gold set is never edited; silver is regenerated each round.

## Install

```bash
pip install -e ".[dev]"
pytest -q        # 45 tests: unit tests + an end-to-end run on synthetic data with a tiny BERT
```

Real runs need a GPU. The full model trains very slowly on CPU.

## Input files

| File | Required columns |
|---|---|
| Gold set (CSV) | `mediprocity_id, message, gold_spans`, where `gold_spans` is a list of `{start, end, label, text}` |
| Mediprocity export (xlsx/csv) | `mediprocity_id, resident_id_number, resident_first_name, resident_last_name, nursing_home, date, time, message, thread` |
| MOQI survey export (xlsx/csv) | `Qualtrics.Incident.ID`, `Resident ID #`, `Q3` and the free-text fields listed below |
| Seed lexicon (CSV) | `term, m_domain` (not shipped; see `data/lexicon/README.md`) |
| Accepted concepts (CSV, optional, per loop round) | `term, m_domain[, status, concept_id]`: the previous round's reviewed `concept_candidates.csv`, or an ontology concept table |

Set the paths in `configs/default.yaml` (`data.gold_csv`, `data.messages`, `data.survey`).

**Gold spans.** Labels are normalized, so `What Matters`, `what-matters` and `wm` all become
`what_matters`. Offsets are checked against the text and repaired when they drift by up to 30
characters. Overlapping spans of the same M are reduced to the longest; overlaps across Ms are
kept. Every repair and drop is counted in the `prepare` report; only spans are ever dropped,
never messages.

**Joining gold to Mediprocity.** Each gold message is matched to the export to get its resident
ID (for grouped splits), thread context, facility and names (for scrubbing). Matching tries, in
order: the exact `mediprocity_id`; the ID without a trailing letter (`M02906a` → `M02906`); and the
exact message text, used only when every export row with that text belongs to one resident. The
`prepare` report counts each method (`match_methods`). The export row a gold message matched is
left out of the unlabelled pool, so no message is counted twice. Gold messages that still don't
match keep their text and spans, but have no resident ID, context or name scrubbing. By default
they go to the training split only (`splits.unmatched_policy: train_only`), so dev and test stay
strictly grouped by resident.

**De-identification.** Resident names are replaced with `[NAME]` in messages, survey text and
gold texts. In gold texts the span offsets are shifted to match. Name columns are never written
to disk.

**Survey notes.** Only Sections 1–3 free text is used, grouped by hindsight risk:

| Tier | Fields |
|---|---|
| low | Q8_3_TEXT, Q10, Q11, Q13, Q14, Q18, Q20, Q50_3_TEXT |
| moderate | Q25, Q27, Q28, Q30, Q47_74_TEXT, Q48_49_TEXT |
| higher_masked | Q33, Q45 (kept only after hindsight-phrase masking) |
| excluded | Q37, Q42, Q53, and all of Sections 4–5 |

Hindsight phrases in `configs/hindsight_phrases.txt` are masked in every tier, and the share of
notes containing one is reported. For the leakage ablation, set `survey_notes.include_tiers` to
a subset of tiers.

## Workflow at a glance

| Step | Commands | Output |
|---|---|---|
| 1. Prepare data | `prepare`, `split`, `build-corpus` | processed JSONL, locked split, Stage A corpus, silver pool |
| 2. Build lexicons | `lexicon-coverage`, `harvest`, RxClass script, `build-lexicon` | lexicon versions `seed_v1`, `seed_v1_gold`, `seed_v1_gold_rx` |
| 3. Train and compare models | `pretrain`, `train`, `predict`, `evaluate` | runs A0–A4; the best on dev becomes the round 0 model |
| 4. Loop rounds | `predict`, `assert-spans`, `loop-round`, expert review, `audit`, `train` | silver data, reviewed concepts, new gold, models for rounds 1–3 |
| 5. Facility sensitivity | `evaluate --by-facility`, `lofo` | per-facility and leave-one-facility-out results |
| Silver-training arms | `derive-split`, `lexicon-silver`, `train --no-gold / --silver-fraction` | progressive and gold-free runs, scored on locked and growing dev/test |
| Optional: expanded evaluation | `sample-eval`, expert annotation, `add-eval` | larger locked dev/test versions from the same held-out residents |

Choose everything (lexicon version, loop stopping round, thresholds) on the dev split. Report
the test split for every run, and score test only once all choices are fixed.

Config overrides go before the command name, one `--set` per value:
`mine4ms --set stage_b.lora_rank=4 --set stage_b.loss=focal train`.

## Step 1. Prepare the data

```bash
mine4ms prepare        # -> data/processed/{gold,unlabelled_messages,survey_notes}.jsonl + prepare_report.json
mine4ms split          # -> data/splits/split.json (locked) + split_report.json
mine4ms build-corpus   # -> data/processed/{pretrain_corpus,silver_pool}.jsonl + corpus_report.json
```

Check before going on:

- `prepare_report.json`: gold messages matched to Mediprocity (and by which method), spans repaired or dropped,
  survey notes built and the share with a masked hindsight phrase.
- `split_report.json`: spans per M in each split, and `resident_overlap_train_test` = 0.
- `corpus_report.json`: corpus size, test overlaps removed (by ID, exact text, near-duplicate),
  thread contexts blanked, and the silver pool after removing dev/test residents.

**Split.** Grouped by resident (a resident's messages all land in one split) and stratified by
each message's rarest M, or "none", so the share of messages without 4M content is similar
across splits. Gold messages with no resident ID go to train only (see the join above); the split
report shows `no_resident_id` per split, which should be 0 for dev and test. To reuse the earlier paper's split, set `splits.existing_split_file` (JSON with
train/dev/test lists, or CSV with `id,split`). If it has no dev list, one is carved from its
training IDs and the test IDs stay exactly as imported. The split file stores a hash of the test
IDs: `split` refuses to overwrite it, and every later step fails if the test list was edited.

**Stage A corpus.** Non-gold Mediprocity messages, gold train/dev texts with the labels
stripped, and survey notes, mixed together. Test messages are removed by ID, exact text, or
near-duplicate (token-set Jaccard ≥ 0.90). The silver pool is the non-gold messages after the
same removal.

## Step 2. Build the lexicon versions

`data/lexicon/seed_4m_lexicon.csv` (version `seed_v1`) is built from the expert 4M taxonomy
(Farmer et al., JAMIA 2025; not shipped with this code, see `data/taxonomy/README.md`): 396 classes in one tree under the four M roots. To rebuild it after
the taxonomy changes:

```bash
python scripts/owl_to_lexicon.py 4m_taxonomy_fixed.owl data/lexicon/seed_4m_lexicon.csv
```

Each row records its M, source class, parent, depth and how the term was derived (class label,
parenthetical synonym, slash variant, hyphen variant or singular form). Roots and the generic
nodes `condition`, `treatment`, `therapy`, `high_risk` and `low_risk` are left out; edit `EXCLUDE`
in the script to change that. A term listed under two Ms (e.g. *pain*, *fatigue*,
*independence*) is masked as a phrase in Stage A but gets no span-domain label.

The taxonomy describes concepts in formal language, not in the words staff write in messages.
It stays unchanged. A separate, versioned word layer is added automatically, with no new expert
work:

1. **Gold training spans** (`harvest`). The annotators' span texts are the candidates. For each
   candidate and M, term precision is the share of the term's occurrences in training messages
   that fall inside a gold span of that M. Terms occurring at least `harvest.min_freq` times with
   precision at or above a cutoff are kept. The cutoff is chosen on dev from
   `harvest.cutoff_grid`, by the F1 of lexicon match precision and gold-span coverage. The test
   split is never read. The report also lists the seed terms with the lowest training precision,
   as a check on the taxonomy.
2. **RxNorm drug names** (`scripts/rxclass_drug_names.py`, run on a machine with internet
   access). It maps each taxonomy drug class to ATC classes, then pulls member ingredients and,
   optionally, brand names from the public RxClass API (no license needed). "Anticholinergics"
   has no single ATC class and is approximated with A03B, N04A and G04BD.

```bash
mine4ms lexicon-coverage                          # seed coverage per M on train + most-missed span texts
mine4ms harvest                                   # -> data/lexicon/gold_train_terms.csv + _report.json
python scripts/rxclass_drug_names.py --out data/lexicon/rxnorm_drugs.csv
mine4ms build-lexicon --version seed_v1_gold    --add data/lexicon/gold_train_terms.csv
mine4ms build-lexicon --version seed_v1_gold_rx --add data/lexicon/gold_train_terms.csv data/lexicon/rxnorm_drugs.csv
mine4ms lexicon-coverage --lexicon data/lexicon/lexicon_seed_v1_gold_rx.csv --split dev
```

Use `lexicon-coverage` on train or dev only; it has no test option, since adding terms seen only
in test spans would leak.

## Step 3. Train and compare models

Five runs isolate each part of Stage A. All use the same Stage B settings and split.

| Run | Stage A | What it isolates |
|---|---|---|
| A0 | none (`train --init base`) | whether domain pretraining helps at all |
| A1 | random masking (`pretrain --no-lexicon`) | domain pretraining without the taxonomy |
| A2 | `seed_v1` | the taxonomy (A2 vs A1: everything else equal) |
| A3 | `seed_v1_gold` | terms from gold training spans |
| A4 | `seed_v1_gold_rx` | RxNorm drug names |

```bash
mine4ms --set stage_b.output_dir=runs/A0/stage_b train --init base

mine4ms --set stage_a.output_dir=runs/A1/stage_a pretrain --no-lexicon
mine4ms --set stage_b.init_from=runs/A1/stage_a/backbone --set stage_b.output_dir=runs/A1/stage_b train

mine4ms --set stage_a.output_dir=runs/A2/stage_a pretrain --lexicon data/lexicon/seed_4m_lexicon.csv
mine4ms --set stage_b.init_from=runs/A2/stage_a/backbone --set stage_b.output_dir=runs/A2/stage_b train
# A3, A4: the same pattern with data/lexicon/lexicon_seed_v1_gold.csv and lexicon_seed_v1_gold_rx.csv

# for each run X:
mine4ms predict  --model runs/X/stage_b/best --split dev  --output runs/X/pred_dev.jsonl
mine4ms evaluate --predictions runs/X/pred_dev.jsonl --split dev --output runs/X/metrics_dev.json
mine4ms predict  --model runs/X/stage_b/best --split test --output runs/X/pred_test.jsonl
mine4ms evaluate --predictions runs/X/pred_test.jsonl --output runs/X/metrics_test.json --by-facility
```

`--no-lexicon` gives the whole 15% masking budget to random tokens and turns the span-domain
head off. `pretrain` stops with an error if a lexicon file is missing, so a random-only run never
happens by accident. Each `stage_a_report.json` and `stage_b_report.json` records the masking
mode and lexicon version used, so every result traces back to its run. `evaluate` refuses a
predictions file that doesn't cover the split being scored.

Dev has few spans, so train Stage B with more than one seed per run (`--set seed=43`, a separate
`stage_b.output_dir`, and `metrics_dev_s43.json`-style names), then average:

```bash
mine4ms summarize --runs A0 A1 A2 A3 A4 --pattern "runs/{run}/metrics_dev*.json" --output runs/summary_dev.csv
```

It prints the mean ± SD over seeds per run, ranks the runs, and flags when the top two differ by
less than a seed SD. Use the same command with a `metrics_test*.json` pattern once test is scored.

The run with the best mean dev strict micro F1 becomes the **round 0 model** for the loop. Note its
lexicon: the loop starts from it.

## Step 4. Loop rounds

Experts review three exports between rounds; without experts, the loop still runs on automatic
filters alone (see the end of this step). Each round uses its own folders, so earlier
checkpoints are never overwritten. Round 1, starting from run A4 (replace with the round 0 run
you chose):

```bash
R=runs/loop/round_1
mine4ms predict --model runs/A4/stage_b/best --input data/processed/silver_pool.jsonl --output runs/loop/pred_pool_r1.jsonl
mine4ms assert-spans --predictions runs/loop/pred_pool_r1.jsonl --output runs/loop/assertions_r1.jsonl
mine4ms loop-round --predictions runs/loop/pred_pool_r1.jsonl --assertions runs/loop/assertions_r1.jsonl \
                   --lexicon data/lexicon/lexicon_seed_v1_gold_rx.csv --round 1
```

**Expert review of round 1's exports**

| File | Experts fill | Used for |
|---|---|---|
| `$R/audit_sample.csv` | `expert_correct` = 1 or 0 for 100 silver spans | silver precision, reported per round (`mine4ms audit`) |
| `$R/concept_candidates.csv` | `status` = accept or reject (optionally `concept_id`, `notes`) | accepted terms join the concept list and the lexicon next round |
| `$R/active_learning.csv` | `gold_spans`, in the gold format, for each whole message (`[]` if it has no 4M content; leave blank if not yet annotated, and it is skipped) | new gold training messages (`train --extra-gold`) |

`concept_candidates.csv` lists confident predicted span texts that the lexicon doesn't contain,
with their M, frequency, mean confidence and up to three example messages. This is how the
lexicon grows in message language with expert approval, without editing the taxonomy.
`active_learning.csv` holds messages with uncertain spans or a disagreement between the
predicted M and the lexicon, for full annotation.

```bash
mine4ms audit --sheet $R/audit_sample.csv

mine4ms --set stage_b.init_from=runs/A4/stage_a/backbone --set stage_b.output_dir=$R/stage_b \
        train --silver $R/silver.jsonl --extra-gold $R/active_learning.csv
mine4ms predict --model $R/stage_b/best --split dev --output $R/pred_dev.jsonl
mine4ms evaluate --predictions $R/pred_dev.jsonl --split dev --output $R/metrics_dev.json
```

**Round 2** uses the round 1 model and brings in the accepted concepts:

```bash
mine4ms predict --model runs/loop/round_1/stage_b/best --input data/processed/silver_pool.jsonl --output runs/loop/pred_pool_r2.jsonl
mine4ms assert-spans --predictions runs/loop/pred_pool_r2.jsonl --output runs/loop/assertions_r2.jsonl
mine4ms loop-round --predictions runs/loop/pred_pool_r2.jsonl --assertions runs/loop/assertions_r2.jsonl \
                   --lexicon runs/loop/round_1/lexicon_round1.csv \
                   --concepts runs/loop/round_1/concept_candidates.csv --round 2
# if runs/loop/round_2/round_report.json says "lexicon_grew": true, pretrain with the larger lexicon:
mine4ms --set stage_a.output_dir=runs/loop/round_2/stage_a pretrain --lexicon runs/loop/round_2/lexicon_round2.csv
mine4ms --set stage_b.init_from=runs/loop/round_2/stage_a/backbone --set stage_b.output_dir=runs/loop/round_2/stage_b \
        train --silver runs/loop/round_2/silver.jsonl \
              --extra-gold runs/loop/round_1/active_learning.csv runs/loop/round_2/active_learning.csv
```

Each round's silver set is made fresh by the current model, so use only that round's
`silver.jsonl`. Active-learning annotations are real gold, so they accumulate across rounds
(pass every completed `active_learning.csv`): the gold **training** set grows each round, while
dev and test stay the original expert annotations, unchanged, for every evaluation. Candidates
for silver and active learning come only from residents in the training split: `build-corpus`
removes dev and test residents' messages from the silver pool, and `train` refuses any silver or
added gold message from a dev or test resident. Stop after 3 rounds, or earlier if dev F1 stops
improving. Then score test for every round.

A message becomes silver only if every predicted span in it passes all of these checks:

- confidence ≥ `loop.silver_min_confidence`
- its normalized text matches a lexicon term or an accepted concept of the same M
- its assertion status is `affirmed` (when `loop.require_affirmed` is on, the default)

Silver examples are down-weighted (`stage_b.silver_weight`).

**Assertion status.** `assert-spans` is a transparent ConText-style rule tagger. Each span gets
one status: other_person > negated > hypothetical > uncertain > affirmed. Triggers are searched
in the same sentence (6 words before, 3 after), and words like "but" and "however" block them.
A medspaCy ConText pipeline can replace it by writing the same JSONL fields
(`id, start, end, assertion`). For What Matters, a negated phrase often states a preference
("does not want to go to the hospital"), so the affirmed-only filter drops some correct spans.
That's conservative, and worth noting in the methods.

**Without experts.** Skip the three reviews: omit `--concepts` and `--extra-gold`. The silver
filter is fully automatic, the lexicon does not grow (`lexicon_grew: false`, so Stage A is not
rerun), and the loop adds silver data only. Report an author spot-check of the audit sheet
instead (`--set loop.audit_sample_size=50`).

## Step 4b. The ontology between loop rounds (Figure 3: all three columns)

The loop runs through the ontology. Round 1 filters silver with the lexicon only (the
no-ontology comparison); each round's concept candidates then go through the whole agentic
workflow, and only a **released** version's concept table is used by the next round.

**Design.** The class hierarchy is a *type backbone* (what a concept is: drug, medication action,
clinical finding with five subtypes, clinical event, device, care procedure, goal or preference,
care planning, person or role); the top types are pairwise disjoint. The 4Ms are *domains*:
individuals of `FourMDomain`, linked with `inDomain`. A concept can belong to several Ms (one
concept, no duplicates). Defined classes (`MobilityConcept ≡ Concept4M ⊓ ∃inDomain.{Mobility}`)
give the 4M view after reasoning (Protégé: inferred hierarchy). Relations (`affects`,
`contributesToRiskOf`, `addresses`, `constrains`, `influencesManagementOf`) have domains and
ranges over the types and are asserted as `X ⊑ ∃rel.Y`. See `ontology/backbone.py`.

| Figure 3 | Step | Type | Command |
|---|---|---|---|
| left | normalize and cluster; retriever (seed taxonomy, earlier versions, UMLS) | rule | `ontology-map` |
| left | mapper agent (grounded / ambiguous / no fit / noise; relation exact, synonym, narrower, broader, mention) | LLM | `ontology-map` |
| left | meta-type agent (15 meta-types = backbone types); first version: seed classes aligned to UMLS and typed | LLM | `ontology-map` |
| left | **expert gate 1** (`review_2a.csv`) | expert | |
| left | concept inventory + evidence layer (assertion status from `assert-spans`) | rule | `ontology-structure` |
| middle | terminology placement: UMLS ancestors (ATC for drugs, SNOMED CT, MeSH) as parents; shared ancestors as grouping classes | rule | `ontology-structure` |
| middle | concept representations (SapBERT, or the loop's Stage A encoder) and the whole clustering tree: cohesive subtrees offered as grouping classes | rule + LLM | `ontology-structure` |
| middle | proposer agent ↔ critic agent (every placement checked, including "directly under the type"; bounded loop, `taxonomy.critic_rounds`) | LLM | `ontology-structure` |
| middle | structural checker (the proposer cannot create cycles) | rule | `ontology-structure` |
| middle | relations: MED-RT (may treat / prevent → `addresses`, induces → `contributesToRiskOf`), then the relation-typing agent for co-mentioned pairs | rule + LLM | `ontology-structure` |
| middle | **expert gate 2** (`review_2b.csv`) | expert | |
| right | OWL 2 encoding with SKOS alignment (UMLS, SNOMED CT, RxNorm, LOINC, MeSH) | rule | `ontology-validate` |
| right | HermiT, OBO-style checks, 14 competency questions (SPARQL) | rule | `ontology-validate` |
| right | **expert gate 3** (`review_2c.csv`) | expert | |
| right | release gate; a released version writes `concept_table.csv` | rule | `ontology-release` |

**Concept inventory rules.** One concept per UMLS CUI and per label within a type (seed classes
with the same label in two Ms are merged, children follow). Drug products and brands are
normalized to RxNorm ingredients (brands kept as related synonyms). Surface forms by kind: exact
synonyms, hidden labels (spelling and plural variants), related forms, and *mentions* (a concept
plus dose, route, frequency or order: term map only, never a class). Amounts and fragments are
noise. Every seed class keeps an opaque ID (`M4M:S000123`) and its source IRI.
Medication terms with dose, route, frequency or order words are mapped through their remainder
and recorded as mentions by rule (`mapper.strip_medication_context`). A grounding whose UMLS
strings do not resemble the term (`mapper.min_lexical_support`; brand names reached through
RxNorm count) goes to review instead of being accepted. New concepts are labelled with the
SNOMED CT, MeSH, RxNorm or ATC string, never a LOINC answer or a product string.

One-time setup on the GPU machine:

```bash
ollama pull qwen3:14b
mine4ms ontology-index-umls --meta-dir "<UMLS release>/META"   # MRCONSO, MRSTY, MRDEF, MRREL -> sqlite
# check the printed report: mrrel and mrdef true; hierarchy_links, medrt_relations, definitions > 0
```

SapBERT (`cambridgeltl/SapBERT-from-PubMedBERT-fulltext`) downloads from Hugging Face on first
use; set `ontology.taxonomy.embedding_model: stage_a` to use the loop's encoder instead. Java 11+ must be on PATH for HermiT (or set `ontology.reasoner.java`). Put the seed taxonomy at
`ontology.seed_owl` (default `data/taxonomy/4m_taxonomy_fixed.owl`). Set `ontology.metadata.license`,
`creator` and `base_iri` before a public release (warnings until then).

One version by hand (the run-loop below does all of this):

```bash
mine4ms ontology-map --candidates runs/loop/round_1/concept_candidates.csv --version v0.1
mine4ms ontology-structure --version v0.1 --review runs/ontology/v0.1/review_2a_reviewed.csv \
        --predictions runs/loop/pred_pool_r1.jsonl --assertions runs/loop/assertions_r1.jsonl \
        --embedding-model runs/A3/stage_a/backbone
mine4ms ontology-validate --version v0.1 --review runs/ontology/v0.1/review_2b_reviewed.csv
mine4ms ontology-release --version v0.1 --review runs/ontology/v0.1/review_2c_reviewed.csv
```

Later versions add `--previous v0.1` (the last released version) to `ontology-map` and
`ontology-structure`. Without experts, leave out `--review`: only confident agent decisions are
accepted and the expert gates' measures are reported as not assessed.

**Review sheets.** Gate 1 (`review_2a.csv`): `expert_decision` = accept, synonym, exact, narrower,
broader, mention, novel (+ `expert_label`), noise, or ambiguous; optional `expert_concept_id`,
`expert_m_domain`, `expert_meta_type`, `expert2_meta_type` (second expert, κ). Gate 2
(`review_2b.csv`): accept, reject or change (+ `expert_object_id` / `expert_predicate`) for is-a
links, new grouping classes and relations. Gate 3 (`review_2c.csv`): accept or reject sampled
mappings, definitions and links; validation findings can be acknowledged or set to `block`.

**Release gate** (`ontology.gates.block_on`): no structural errors, HermiT consistent with no
unsatisfiable class, no OBO-check errors, no expert block. The 2a measures (term-to-concept
accuracy > 0.90, unresolved < 20%, meta-type κ ≥ 0.70) and the competency questions are reported
in `release.json` and can be made blocking.

**Outputs** (`runs/ontology/<version>/`): `mapping.csv`; `2a/` (inventory, term map, evidence
layer, gate 1 measures); `2b/` (taxonomy and relation proposals, critic verdicts, structural
report); `concepts.csv`, `relations.csv`; `4m_ontology_<v>.owl` and `.ttl` (the release);
`evidence_<v>.ttl` (resident-level evidence graph: **local only, never release it**);
`validation_report.json` (HermiT, OBO checks, competency questions, inferred 4M view);
`release.json`; `concept_table.csv` (released) or `concept_table_candidate.csv` (not released).
Every LLM answer is cached in `runs/ontology/llm_cache.jsonl`; report the model and
`prompt_version`.

## Step 4c. The full loop end to end (`run-loop`)

```bash
ollama pull gemma3:12b
ollama pull llama3.1:8b
mine4ms run-loop --name runs/loop_full --rounds 3 --reviewers llm --release 0 0.5 1.0 \
        --start-model runs/A3/stage_b/best --start-backbone runs/A3/stage_a/backbone \
        --start-lexicon data/lexicon/lexicon_seed_v1_gold.csv --baseline-metrics "runs/A3/metrics_dev*.json"
```

Per round: release a share of the training gold into the growing dev/test (`--release`, by whole
residents, nested; the locked dev/test never change; at 1.0 training is silver only) → the
teacher labels the pool (evaluation residents' messages removed) → `loop-round` with the last
released ontology's concept table → silver audit → Stage A again if the lexicon grew → Stage B
per seed, scored on the locked dev and the growing dev → ontology v0.r through all of Figure 3 →
release gate. Active-learning annotations are not added unless `--active-learning` is given.

`--reviewers`: `llm` (two local LLMs fill every expert sheet; a **demonstration** that must be
reported as LLM-reviewed and never mixed with expert results), `expert` (the run stops at each
sheet until `<sheet>_reviewed.csv` exists), `none` (automatic decisions only).

Results: `<name>/progress.csv` (one row per round: release share, pool and training sizes,
silver per M, locked and growing dev F1, and the ontology version's concepts, relations,
placement, structural and OBO errors, HermiT, competency questions, release status; the data for
Figure 4), `<name>/compare/summary_lockeddev.csv` and `summary_growdev.csv` (mean ± SD over
seeds per round). The best checkpoint is always chosen on the locked dev. The growing test is
optimistic (earlier teachers and the Stage A corpus saw the released gold's texts); the locked
test is the clean result. Test is scored only after the loop, once.

**Safeguards.** A misspelled `--set` key is refused. Leakage settings have no defaults. A run
folder refuses to resume with a changed configuration (`--allow-config-change` only for changes
that cannot affect results) or another reviewer mode. `--split dev_grow` on a split without
released gold is an error, not a silent fallback. If no pool messages are left after removing
evaluation residents, the run stops and says so. Invalid LLM answers are counted in the reports
(`coerced_llm_answers`).

## Step 5. Facility sensitivity

The main split groups by resident, so the same nursing homes appear in both training and test.
Two checks show how the model does on facilities it hasn't seen:

```bash
# per-facility F1 on the main test split: the --by-facility flag in Step 3

# leave-one-facility-out, from the round 0 run's Stage A checkpoint and from plain BioClinicalBERT
mine4ms --set stage_b.init_from=runs/A4/stage_a/backbone lofo --output runs/lofo_stage_a
mine4ms lofo --init base --output runs/lofo_base
```

For each facility, `lofo` uses all of that facility's gold messages as the test set. It splits
the other facilities into train and dev (grouped by resident, balanced by M), trains Stage B
from the same starting point, and evaluates. It writes:

- `lofo_by_facility.csv`: one row per held-out facility, with strict and partial F1 per M,
  micro and macro F1, and span support per M.
- `lofo_summary.json`: mean, SD, median and range of each score across facilities, pooled F1
  over all held-out messages, skipped facilities and messages with no facility.
- `fold_<facility>/metrics.json`: per-fold metrics with bootstrap CIs, and a count of residents
  on both sides (should be 0).

Facilities with fewer than `lofo.min_test_messages` gold messages (default 20) are skipped and
reported. In a small facility, per-M F1 can rest on a handful of spans, so check the support
columns before averaging per-M scores; micro F1 and the pooled scores are more stable.
`--facilities NH01 NH02` runs a subset, `--silver FILE` adds silver data from the other
facilities only, and `--keep-models` keeps each fold's checkpoint (deleted by default).

**Caveat.** The Stage A checkpoint was pretrained on gold train and dev texts as unlabelled text,
so it may have seen the held-out facility's messages, without labels. The `--init base` run
shows how much that matters.

## Silver-training arms: from gold-trained to all-silver

These arms add a layer to the main experiments: how far silver can take over from gold in
training, while evaluation always stays on expert gold. Every result is reported on two views:

- **Locked dev/test** (`--split dev` / `--split test`): the original sets, never changed. The fixed
  benchmark, comparable across every round and arm.
- **Growing dev/test** (`--split dev_grow` / `--split test_grow`): the locked sets plus gold
  released from training. They grow as silver replaces gold, and reach all of the gold once
  training is all silver.

`derive-split` releases a share of the main split's training gold into the growing sets, by
whole residents (messages without a resident ID individually). By default about two thirds of the
released residents go to `test_grow` and one third to `dev_grow`. Releases are nested: the 0.5
release is contained in the 1.0 release. The locked lists are copied unchanged, and the command
checks that the test hash still matches the main split. Select a derived split with
`--set splits.name=<name>` before any command; its corpus, silver pool and reports are written
under that name, so arms never overwrite each other.

**Progressive arm.** Each round, release more training gold and let silver fill in, until
training is all silver:

```bash
mine4ms derive-split --name prog_r1 --release 0.5
mine4ms --set splits.name=prog_r1 build-corpus
mine4ms --set splits.name=prog_r1 --set stage_b.init_from=runs/A4/stage_a/backbone --set stage_b.output_dir=runs/prog_r1/stage_b \
        train --silver runs/loop/round_1/silver.jsonl --dev-set dev_grow
mine4ms --set splits.name=prog_r1 predict --model runs/prog_r1/stage_b/best --split test --output runs/prog_r1/pred_test.jsonl
mine4ms --set splits.name=prog_r1 evaluate --predictions runs/prog_r1/pred_test.jsonl --split test --output runs/prog_r1/metrics_test.json
mine4ms --set splits.name=prog_r1 predict --model runs/prog_r1/stage_b/best --split test_grow --output runs/prog_r1/pred_test_grow.jsonl
mine4ms --set splits.name=prog_r1 evaluate --predictions runs/prog_r1/pred_test_grow.jsonl --split test_grow --output runs/prog_r1/metrics_test_grow.json
# next round: derive-split --name prog_r2 --release 1.0, new silver from the prog_r1 model, train again
```

**Gold-free arm.** No gold in training at all: release everything, make round 1 silver from the
lexicon, then continue the loop with silver only:

```bash
mine4ms derive-split --name goldfree --release 1.0
mine4ms --set splits.name=goldfree build-corpus
mine4ms --set splits.name=goldfree lexicon-silver --lexicon data/lexicon/seed_4m_lexicon.csv --output runs/goldfree/silver_r1.jsonl
mine4ms --set splits.name=goldfree --set stage_b.output_dir=runs/goldfree/r1 \
        train --init base --silver runs/goldfree/silver_r1.jsonl --dev-set dev_grow
mine4ms --set splits.name=goldfree predict --model runs/goldfree/r1/best --split test_grow --output runs/goldfree/pred_test_grow.jsonl
mine4ms --set splits.name=goldfree evaluate --predictions runs/goldfree/pred_test_grow.jsonl --split test_grow --output runs/goldfree/metrics_test_grow.json
```

**Silver-only with a gold teacher (arm B).** `train --no-gold --silver FILE` on the main split:
the student sees only silver made by a gold-trained teacher (distillation), scored on the locked
test.

**Silver options for any arm.** `--silver` takes several files; a message in more than one keeps
the later file's labels, so `--silver round1.jsonl round2.jsonl` accumulates silver across rounds.
`--silver-fraction 0.25` trains on a seeded random quarter of it (a silver-size curve: run 0,
0.25, 0.5 and 1.0 and score each on the locked test).

**What each evaluation can claim**

- **Locked test:** clean in every arm and round; the primary comparison.
- **Growing test, gold-free arm:** clean on all of the gold. No model in this arm ever saw gold
  labels, so this is the arm's headline result.
- **Growing test, progressive arm:** optimistic. Released gold was in training in earlier rounds,
  so the teachers that made later silver learned from it. Report it as a secondary view only.
- **Growing dev:** for model selection (early stopping with `--dev-set dev_grow`) only.

**Gold-free arm, two rules.**

- **Lexicon.** Use a lexicon without terms harvested from gold spans (the seed lexicon, optionally
  plus RxNorm). `lexicon-silver` refuses a lexicon containing `gold_train_span` terms when the
  split has no gold training data.
- **Residents.** Every gold resident is an evaluation resident there, so the strict resident rule
  can leave few messages for silver. If the corpus report shows too few, set
  `--set splits.silver_pool_exclude_heldout_residents=false` for that arm (it applies to both the
  pool and the training guard) and report it. Labels still never come from gold; only those
  residents' unlabelled messages are used.

## Expanded evaluation arm (optional)

The original dev and test sets (version 1) stay the primary benchmark. Alongside them, dev and
test can grow with **new expert annotations**, still from the same held-out residents:

```bash
mine4ms sample-eval --split test --n 100     # -> data/splits/eval_sets/test_to_annotate.csv
# experts annotate the sheet blind and fill gold_spans ([] for no 4M content; blank = skipped)
mine4ms add-eval --split test --sheet data/splits/eval_sets/test_to_annotate.csv   # locks test v2
mine4ms build-corpus                         # re-protect: the new test messages are excluded downstream

# score every model on the same version
mine4ms predict  --model runs/X/stage_b/best --split test --eval-version 2 --output runs/X/pred_test_v2.jsonl
mine4ms evaluate --predictions runs/X/pred_test_v2.jsonl --eval-version 2 --output runs/X/metrics_test_v2.json
mine4ms evaluate --predictions runs/X/pred_test_v2.jsonl --eval-version 2 --added-only --output runs/X/metrics_test_v2_added.json
```

Rules the commands enforce:

- **Same residents only.** Test grows from the test residents' other messages and dev from the
  dev residents'. `add-eval` refuses any message from another resident, any message already in
  the gold set, and any message added before.
- **Random, not model-chosen.** `sample-eval` samples at random, spread across facilities in
  proportion to their messages. It skips exact copies of gold texts and messages under three
  words. Active learning picks hard cases for training; using it for test would bias the test.
- **Blind annotation.** The sheet carries no model predictions. Use the same guidelines and
  annotators as the original gold set, and double-annotate a sample to report agreement.
- **Locked versions.** Each `add-eval` creates the next version (v2, v3, ...) of that split:
  the original plus all additions so far, hashed so later edits are detected. Every metrics file
  records its `eval_set` (split, version, message count). Compare models only on the same version.
- **Never seen in training or pretraining.** The silver pool excludes dev and test residents, and
  `splits.pretrain_exclude_heldout_residents: true` (the default) keeps their unlabelled messages
  out of Stage A. Leave it on if you plan to expand the evaluation sets; set it before the first
  `pretrain`.

`train --dev-version N` uses an expanded dev set for early stopping. Keep the dev version fixed
across the runs you compare. Report the original test (v1) as the primary result, and the expanded
version as a second evaluation with more messages and tighter confidence intervals.

## Outputs for the paper

| Paper item | Source |
|---|---|
| Data and split description | `prepare_report.json`, `split_report.json`, `corpus_report.json` |
| Lexicon versions and coverage per M | `seed_4m_lexicon_report.json`, `coverage_*.json`, `gold_train_terms_report.json` |
| Main results and Stage A ablation (A0–A4) | `runs/A*/metrics_test.json` (strict/partial P/R/F1 per M, micro, macro, 95% CIs) |
| Loop results figure | `runs/loop/round_*/round_report.json` (silver size by M, filter outcomes, candidates exported, concepts accepted, lexicon growth), audit precision, `metrics_dev/test.json` per round |
| Facility sensitivity | `by_facility` in `metrics_test.json`, `lofo_*/lofo_summary.json` and `lofo_by_facility.csv` |
| Silver-training arms | `runs/prog_*/metrics_test*.json`, `runs/goldfree/metrics_test_grow.json`, `<name>_report.json` (released gold), `stage_b_report.json` (gold vs silver messages, silver fraction) |
| Expanded evaluation arm | `metrics_test_v*.json` and `metrics_test_v*_added.json`; `eval_sets/*_manifest.json` (additions per version) |
| Model details | `stage_b_report.json` (trainable parameters, per-M loss weights, dev F1 by epoch) |

## Leakage safeguards

- Test split locked by hash; resident-grouped splits.
- Test messages (by ID, exact text, or near-duplicate) removed from the Stage A corpus and the
  silver pool.
- Thread context that is test text is blanked in the silver pool and in the gold train/dev
  records (and per fold in `lofo`).
- Lexicon harvesting reads train only; its cutoff and every model choice are made on dev.
- The silver pool excludes every dev and test resident, so silver data and new gold come only
  from training residents; `train` also refuses or skips any that slip through.
- Dev and test are never edited or extended: they stay the original expert annotations.
- Survey notes: Sections 4–5 never read, process-failure fields excluded, hindsight phrases
  masked in every tier.

## Notes

- Requires a fast tokenizer (offset mapping); BioClinicalBERT provides one.
- Tested with transformers 5.x and written to also run on 4.x.
- `scripts/make_synthetic_data.py` creates fake files with the real column layouts and a tiny
  12-layer BERT, for testing without resident data.
- Every setting lives in `configs/default.yaml`.

## Data, privacy and third-party resources

This repository contains code only. No care-team messages, survey responses, annotations, model
weights, predictions or study results are included, and none can be shared: the data are protected
health information under the University of Missouri IRB approval and data use agreement.
Not included: the 4M seed taxonomy and its lexicon (see `data/taxonomy/README.md`), and any UMLS,
SNOMED CT or RxNorm content. Build the UMLS index from your own licensed UMLS release with
`mine4ms ontology-index-umls`. All tests run on synthetic data.

## Citation, license and funding

Please cite the preprint listed in `CITATION.cff`. The code is released under the MIT License (`LICENSE`).
Research reported here was supported by the National Institute on Aging of the National Institutes of Health
under award number R01AG078281. The content is solely the responsibility of the authors and does not
necessarily represent the official views of the National Institutes of Health. Claude (Anthropic) assisted with
software development; the authors reviewed the code and take responsibility for it.
