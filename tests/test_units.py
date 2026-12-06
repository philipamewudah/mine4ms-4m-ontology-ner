import itertools
import json
import math

import pytest
import torch

from mine4ms_encoder import LABELS


# ---------------- CRF ----------------

def _brute(crf, em, n):
    trans, start = crf._trans()
    scores = {}
    for path in itertools.product(range(3), repeat=n):
        s = start[path[0]] + em[0, path[0]]
        for t in range(1, n):
            s = s + trans[path[t - 1], path[t]] + em[t, path[t]]
        scores[path] = s + crf.end[path[-1]]
    return scores


def test_crf_matches_brute_force():
    from mine4ms_encoder.models.crf import CRF
    torch.manual_seed(0)
    crf = CRF(3)
    with torch.no_grad():
        crf.transitions.normal_(); crf.start.normal_(); crf.end.normal_()
    L = 5
    em = torch.randn(3, L, 3)
    lengths = [5, 3, 0]
    mask = torch.tensor([[i < n for i in range(L)] for n in lengths])
    tags = torch.randint(0, 2, (3, L))
    nll = crf.nll(em, tags, mask)
    paths = crf.decode(em, mask)
    marg = crf.marginals(em, mask)
    for b, n in enumerate(lengths):
        if n == 0:
            assert nll[b] == 0 and paths[b] == [] and marg[b].sum() == 0
            continue
        sc = _brute(crf, em[b], n)
        logz = torch.logsumexp(torch.stack(list(sc.values())), 0)
        assert torch.allclose(nll[b], logz - sc[tuple(tags[b, :n].tolist())], atol=1e-4)
        assert tuple(paths[b]) == max(sc, key=lambda p: float(sc[p]))
        probs = {p: math.exp(float(v - logz)) for p, v in sc.items()}
        for t in range(n):
            for k in range(3):
                exp = sum(v for p, v in probs.items() if p[t] == k)
                assert abs(float(marg[b, t, k]) - exp) < 1e-4


def test_crf_never_decodes_invalid_bio():
    from mine4ms_encoder.models.crf import CRF
    crf = CRF(3)
    em = torch.zeros(1, 4, 3)
    em[0, :, 2] = 5.0                      # emissions push hard for I everywhere
    path = crf.decode(em, torch.ones(1, 4, dtype=torch.bool))[0]
    assert path[0] != 2
    assert all(not (a == 0 and b == 2) for a, b in zip(path, path[1:]))


# ---------------- gold parsing ----------------

def test_parse_and_clean_spans():
    from mine4ms_encoder.data.io import clean_spans, parse_spans
    text = "getting ready to head into a care plan. but can call after."
    raw = "[{'start': 29, 'end': 38, 'label': 'what_matters', 'text': 'care plan'}]"
    spans, st = clean_spans(text, parse_spans(raw))
    assert spans == [{"start": 29, "end": 38, "label": "what_matters", "text": "care plan"}]
    drift = [{"start": 31, "end": 40, "label": "What Matters", "text": "care plan"}]
    spans, st = clean_spans(text, drift)
    assert spans[0]["start"] == 29 and st["repaired"] == 1
    bad = [{"start": 0, "end": 3, "label": "nonsense", "text": "get"}]
    assert clean_spans(text, bad)[1]["dropped_label"] == 1
    ov = [{"start": 29, "end": 38, "label": "what_matters", "text": "care plan"},
          {"start": 34, "end": 38, "label": "what_matters", "text": "plan"},
          {"start": 34, "end": 38, "label": "mobility", "text": "plan"}]
    spans, st = clean_spans(text, ov)
    assert st["dropped_overlap"] == 1 and len(spans) == 2          # cross-M overlap is kept


def test_scrub_names_keeps_offsets():
    from mine4ms_encoder.data.io import scrub_names_with_offsets
    text = "Mary had a fall, Mary uses walker"
    spans = [{"start": 11, "end": 15, "label": "mobility", "text": "fall"},
             {"start": 27, "end": 33, "label": "mobility", "text": "walker"}]
    new, sp = scrub_names_with_offsets(text, ["mary", "smith"], spans)
    assert "Mary" not in new and new.count("[NAME]") == 2
    assert [new[s["start"]:s["end"]] for s in sp] == ["fall", "walker"]


# ---------------- tokens <-> spans ----------------

def test_encode_and_decode_roundtrip(tokenizer):
    from mine4ms_encoder.data.labels import encode_record, tags_to_spans
    text = "pt unsteady on feet after new lorazepam"
    rec = {"id": "x", "text": text, "context": "bp stable", "spans": [
        {"start": 3, "end": 19, "label": "mobility", "text": "unsteady on feet"},
        {"start": 30, "end": 39, "label": "medication", "text": "lorazepam"}]}
    f = encode_record(tokenizer, rec, LABELS, 64, use_context=True)
    assert f["crf_len"] == len(tokenizer(text, add_special_tokens=False)["input_ids"])
    assert 1 in f["token_type_ids"]                                 # context is segment B
    for k, m in enumerate(LABELS):
        got = tags_to_spans(f["tags"][k], f["offsets"], text, m)
        want = [(s["start"], s["end"]) for s in rec["spans"] if s["label"] == m]
        assert [(g["start"], g["end"]) for g in got] == want


# ---------------- masking ----------------

def test_hybrid_masking_budget_and_targets(tokenizer):
    from mine4ms_encoder.lexicon import Lexicon
    from mine4ms_encoder.masking import NONE_CLASS, HybridMaskingCollator
    lex = Lexicon([("unsteady on feet", "mobility"), ("lorazepam", "medication")])
    coll = HybridMaskingCollator(tokenizer, lex, 64, mask_prob=0.5, span_mask_share=1.0, none_span_examples=1, seed=1)
    text = "pt unsteady on feet after new lorazepam family wants her kept comfortable"
    enc = coll.encode(text)
    assert len(enc["lex_tok_spans"]) == 2
    batch = coll([enc, coll.encode("bp stable eating well")])
    n_real = sum(1 for s in enc["special_tokens_mask"] if not s)
    n_masked = int((batch["labels"][0] != -100).sum())
    assert n_masked == max(1, round(0.5 * n_real))
    assert set(batch["span_label"].tolist()) <= set(range(NONE_CLASS + 1))
    assert (batch["labels"][:, 0] == -100).all()                   # [CLS] never masked


# ---------------- splits ----------------

def _records(n=120, residents=30):
    recs = []
    for i in range(n):
        lab = LABELS[i % 4] if i % 5 else None
        spans = [{"start": 0, "end": 1, "label": lab, "text": "x"}] if lab else []
        recs.append({"id": f"m{i}", "text": f"text {i}", "spans": spans, "resident_id": f"r{i % residents}"})
    return recs


def test_splits_grouped_and_locked(tmp_path):
    from mine4ms_encoder.data.splits import load_split, make_splits, save_split, split_report
    recs = _records()
    split = make_splits(recs, 0.2, 0.1, seed=3)
    rep = split_report(recs, split)
    assert rep["resident_overlap_train_test"] == 0
    assert set(split["train"]) | set(split["dev"]) | set(split["test"]) == {r["id"] for r in recs}
    p = tmp_path / "split.json"
    save_split(split, p, 3)
    with pytest.raises(FileExistsError):
        save_split(split, p, 3)
    data = json.loads(p.read_text()); data["test"] = data["test"][1:]
    p.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        load_split(p)


def test_overlap_removal():
    from mine4ms_encoder.data.splits import remove_overlap
    test = [{"id": "t1", "text": "Resident had a fall overnight, no injury, using walker now"}]
    pool = [{"id": "t1", "text": "anything"},
            {"id": "a", "text": "resident had a fall overnight no injury using walker now!"},
            {"id": "b", "text": "Resident had a fall overnight, no injury, using a walker now"},
            {"id": "c", "text": "completely different message about meds"}]
    kept, rep = remove_overlap(pool, test, 0.85)
    assert [r["id"] for r in kept] == ["c"]
    assert rep["same_id"] == 1 and rep["exact"] == 1 and rep["near_duplicate"] == 1


# ---------------- survey ----------------

def test_survey_notes_exclude_sections_and_mask(synth):
    from mine4ms_encoder.data.survey import build_survey_notes
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    notes, rep = build_survey_notes(synth["dir"] / "moqi_survey.xlsx", root / "configs/hindsight_phrases.txt")
    t = notes[0]["text"].lower()
    assert "in retrospect" not in t and "could have been" not in t        # hindsight masked
    assert "aprn not available" not in t and "dnr added" not in t          # Q37/Q53 excluded
    assert "might have been prevented" not in t                            # Section 5 never read
    assert "mary" not in t and "smith" not in t                            # names scrubbed
    assert "unsteady on feet" in t
    assert rep["share_with_masked_phrase"] == 1.0
    low_only, _ = build_survey_notes(synth["dir"] / "moqi_survey.xlsx", root / "configs/hindsight_phrases.txt",
                                     include_tiers=("low",))
    assert "unsteady" not in low_only[0]["text"].lower()


# ---------------- evaluation ----------------

def test_strict_and_partial_metrics():
    from mine4ms_encoder.evaluate import evaluate
    gold = [{"id": "a", "spans": [{"start": 0, "end": 10, "label": "mobility"},
                                  {"start": 20, "end": 25, "label": "medication"}]}]
    preds = [{"id": "a", "spans": [{"start": 0, "end": 10, "label": "mobility"},
                                   {"start": 21, "end": 25, "label": "medication"},
                                   {"start": 30, "end": 35, "label": "mentation"}]}]
    r = evaluate(gold, preds, n_boot=0)
    assert r["strict"]["mobility"]["f1"] == 1.0
    assert r["strict"]["medication"]["f1"] == 0.0 and r["partial"]["medication"]["f1"] == 1.0
    assert r["strict"]["micro"]["precision"] == pytest.approx(1 / 3)
    assert r["partial"]["micro"]["recall"] == 1.0


# ---------------- LoRA tagger ----------------

def test_lora_starts_as_identity_and_freezes_top_layers(synth):
    from transformers import AutoModel
    from mine4ms_encoder.models.tagger import FourMTagger
    bert = AutoModel.from_pretrained(synth["tiny"], add_pooling_layer=False)
    ids = torch.tensor([[2, 10, 11, 12, 3]])
    att = torch.ones_like(ids)
    ref = bert(input_ids=ids, attention_mask=att).last_hidden_state
    model = FourMTagger(bert, LABELS, shared_layers=8, lora_rank=4).eval()
    emb = model.bert.embeddings(input_ids=ids)
    from mine4ms_encoder.models.tagger import _attention_mask, _run_layer
    h = emb
    mask = _attention_mask(model.bert, att, emb)
    for layer in model.bert.encoder.layer:
        h = _run_layer(layer, h, mask)
    assert torch.allclose(h, ref, atol=1e-5)          # B=0 init: adapters do not change outputs
    top = [n for n, p in model.named_parameters() if p.requires_grad and ".layer.8." in n]
    assert top and all("lora_" in n for n in top)
    low = [n for n, p in model.named_parameters() if ".layer.3." in n]
    assert all(dict(model.named_parameters())[n].requires_grad for n in low)


# ---------------- LOFO ----------------

def test_facility_folds_skips_small_and_unknown():
    from mine4ms_encoder.lofo import facility_folds
    gold = ([{"id": f"a{i}", "nursing_home": "NH01"} for i in range(25)] +
            [{"id": f"b{i}", "nursing_home": "NH02"} for i in range(5)] +
            [{"id": f"c{i}", "nursing_home": None} for i in range(3)])
    folds, info = facility_folds(gold, min_test=20)
    assert folds == ["NH01"]
    assert info["skipped_small_facilities"] == {"NH02": 5} and info["messages_without_facility"] == 3
    assert facility_folds(gold, 1, facilities=["NH02"])[0] == ["NH02"]


def test_lexicon_multi_m_terms_and_owl_conversion(tmp_path, tokenizer):
    import sys
    from pathlib import Path
    from mine4ms_encoder.lexicon import Lexicon
    from mine4ms_encoder.masking import HybridMaskingCollator
    lex = Lexicon([("pain", "medication"), ("pain", "mobility"), ("walker", "mobility")])
    assert lex.ambiguous == ["pain"] and lex.terms["walker"] == "mobility"
    coll = HybridMaskingCollator(tokenizer, lex, 64, mask_prob=1.0, span_mask_share=1.0, none_span_examples=0)
    b = coll([coll.encode("pain with walker")])
    assert b["span_label"].tolist() == [2]                 # only walker -> mobility gets a span label
    owl = tmp_path / "t.owl"
    ns = "http://x/o#"
    def cls(n, p=None):
        sub = f'<rdfs:subClassOf rdf:resource="{ns}{p}"/>' if p else ""
        return f'<rdf:Description rdf:about="{ns}{n}">{sub}</rdf:Description>'
    owl.write_text('<rdf:RDF xmlns:rdf="r" xmlns:rdfs="s">' + "".join([
        cls("M4_mobility"), cls("M2_medication"), cls("Safety", "M4_mobility"), cls("Falls", "Safety"),
        cls("Fear_of_falls/falling", "Falls"), cls("Walking_(ambulate,_gait)", "M4_mobility"),
        cls("pain", "M2_medication"), cls("Pain", "Safety"), cls("treatment", "M2_medication"),
        cls("sun-downing", "M4_mobility")]) + "</rdf:RDF>")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from owl_to_lexicon import convert
    rep = convert(owl, tmp_path / "lex.csv")
    lex2 = Lexicon.load(tmp_path / "lex.csv")
    for t in ("fear of falls", "fear of falling", "walking", "ambulate", "gait", "sundowning", "sun downing"):
        assert t in lex2.terms, t
    assert "treatment" not in lex2.terms and "treatment" in rep["excluded"]
    assert rep["ambiguous_terms"] == {"pain": ["medication", "mobility"]} and lex2.terms["pain"] is None


# ---------------- automatic lexicon expansion ----------------

def _rec(i, text, spans):
    return {"id": f"h{i}", "text": text, "spans": [
        {"start": text.index(t), "end": text.index(t) + len(t), "label": m, "text": t} for t, m in spans]}


def test_harvest_precision_and_cutoff():
    from mine4ms_encoder.harvest import harvest, term_stats
    from mine4ms_encoder.lexicon import Lexicon
    train = [_rec(1, "pt unsteady on feet today", [("unsteady on feet", "mobility")]),
             _rec(2, "still unsteady on feet", [("unsteady on feet", "mobility")]),
             _rec(3, "unsteady on feet per aide", [("unsteady on feet", "mobility")]),
             _rec(4, "unsteady on feet joke, fine", []),
             _rec(5, "family asked about care plan", [("care plan", "what_matters")]),
             _rec(6, "care plan meeting at 2", [("care plan", "what_matters")]),
             _rec(7, "one-off phrase xyz", [("one-off phrase", "mentation")])]
    st = term_stats({"unsteady on feet"}, train)["unsteady on feet"]
    assert st["freq"] == 4 and st["hits"]["mobility"] == 3
    dev = [_rec(8, "unsteady on feet again", [("unsteady on feet", "mobility")]),
           _rec(9, "care plan tomorrow", [("care plan", "what_matters")])]
    rows, rep = harvest(train, dev, Lexicon([("walker", "mobility")]), min_freq=2)
    terms = {(r["term"], r["m_domain"]) for r in rows}
    assert ("unsteady on feet", "mobility") in terms and ("care plan", "what_matters") in terms
    assert not any(r["term"] == "one-off phrase" for r in rows)          # below min_freq
    assert rep["dev_quality_with_harvest"]["coverage"] == 1.0
    assert rep["dev_quality_seed_only"]["coverage"] == 0.0
    rows_strict, rep_s = harvest(train, dev, Lexicon([]), min_freq=2, grid=(0.9,))
    assert ("unsteady on feet", "mobility") not in {(r["term"], r["m_domain"]) for r in rows_strict}


def test_merge_lexicon_files_seed_wins(tmp_path):
    import pandas as pd
    from mine4ms_encoder.lexicon import Lexicon, merge_lexicon_files
    pd.DataFrame([{"term": "Fall", "m_domain": "mobility", "source": "class_label"}]).to_csv(tmp_path / "s.csv", index=False)
    pd.DataFrame([{"term": "fall", "m_domain": "mobility", "source": "gold_train_span"},
                  {"term": "pain", "m_domain": "mobility", "source": "gold_train_span"}]).to_csv(tmp_path / "g.csv", index=False)
    pd.DataFrame([{"term": "pain", "m_domain": "medication", "source": "rx"},
                  {"term": "lorazepam", "m_domain": "Medication", "source": "rx"}]).to_csv(tmp_path / "r.csv", index=False)
    df = merge_lexicon_files([tmp_path / "s.csv", tmp_path / "g.csv", tmp_path / "r.csv"], "v2")
    assert df.loc[df.term == "fall", "source"].tolist() == ["class_label"]
    assert df.loc[df.term == "pain", "ambiguous"].all() and set(df["version"]) == {"v2"}
    df.to_csv(tmp_path / "m.csv", index=False)
    lex = Lexicon.load(tmp_path / "m.csv")
    assert lex.terms["lorazepam"] == "medication" and lex.terms["pain"] is None and lex.version == "v2"


def test_rxclass_parsers():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from rxclass_drug_names import CLASS_MAP, parse_brands, parse_members
    members = {"drugMemberGroup": {"drugMember": [
        {"minConcept": {"rxcui": "6470", "name": "lorazepam", "tty": "IN"}, "nodeAttr": []},
        {"minConcept": {"rxcui": "596", "name": "alprazolam", "tty": "IN"}}]}}
    assert [m["name"] for m in parse_members(members)] == ["lorazepam", "alprazolam"]
    assert parse_members({}) == [] and parse_members({"drugMemberGroup": None}) == []
    brands = {"relatedGroup": {"conceptGroup": [{"tty": "BN", "conceptProperties": [{"rxcui": "202479", "name": "Ativan"}]}]}}
    assert parse_brands(brands) == [{"rxcui": "202479", "name": "Ativan", "tty": "BN"}]
    assert "N05AN" not in CLASS_MAP["antipsychotics"]                      # lithium excluded


def test_random_only_masking_has_no_span_targets(tokenizer):
    from mine4ms_encoder.masking import HybridMaskingCollator
    coll = HybridMaskingCollator(tokenizer, None, 64, mask_prob=0.3, span_mask_share=0.0, none_span_examples=0, seed=2)
    enc = coll.encode("pt unsteady on feet after new lorazepam family wants her kept comfortable")
    assert enc["lex_tok_spans"] == []
    b = coll([enc])
    n_real = sum(1 for s in enc["special_tokens_mask"] if not s)
    assert int((b["labels"][0] != -100).sum()) == max(1, round(0.3 * n_real))   # full budget, random tokens
    assert "span_index" not in b


def test_assertion_rules():
    from mine4ms_encoder.assertion import assert_span
    def a(text, span):
        i = text.index(span)
        return assert_span(text, i, i + len(span))[0]
    assert a("no fall overnight", "fall") == "negated"
    assert a("resident had a fall overnight", "fall") == "affirmed"
    assert a("monitor for sedation after new med", "sedation") == "hypothetical"
    assert a("possible delirium, will check ua", "delirium") == "uncertain"
    assert a("daughter has dementia", "dementia") == "other_person"
    assert a("not confused but agitated", "agitated") == "affirmed"       # terminator blocks "not"
    assert a("delirium ruled out", "delirium") == "negated"
    assert a("no new orders. started seroquel", "seroquel") == "affirmed"  # sentence boundary


def test_drop_test_context_and_import_split_dev(tmp_path):
    import json
    from mine4ms_encoder.data.splits import drop_test_context, import_split
    test = [{"id": "t", "text": "Resident fell in the hallway at noon"}]
    recs = [{"id": "a", "text": "x", "context": "resident fell in the hallway at noon"},
            {"id": "b", "text": "y", "context": "bp stable"}, {"id": "c", "text": "z", "context": None}]
    out, n = drop_test_context(recs, test)
    assert n == 1 and out[0]["context"] is None and out[1]["context"] == "bp stable"
    gold = _records(100, 25)
    p = tmp_path / "old.json"
    p.write_text(json.dumps({"train": [r["id"] for r in gold[:80]], "test": [r["id"] for r in gold[80:]]}))
    sp = import_split(p, {r["id"] for r in gold}, gold, 0.1, 1)
    assert sp["dev"] and sp["test"] == sorted(r["id"] for r in gold[80:])
    assert not set(sp["dev"]) & set(sp["train"]) and set(sp["dev"]) | set(sp["train"]) == {r["id"] for r in gold[:80]}


def test_every_readme_command_parses():
    import re, shlex
    from pathlib import Path
    from mine4ms_encoder.cli import build_parser
    text = Path(__file__).resolve().parents[1].joinpath("README.md").read_text()
    blocks = re.findall(r"```bash\n(.*?)```", text, re.S)
    lines, buf = [], ""
    for block in blocks:
        for raw in block.splitlines():
            line = raw.split("  #")[0].rstrip() if not raw.lstrip().startswith("#") else ""
            if line.endswith("\\"):
                buf += line[:-1] + " "
                continue
            line, buf = (buf + line).strip(), ""
            if line.startswith("mine4ms "):
                lines.append(line)
    assert len(lines) > 25
    ap = build_parser()
    for line in lines:
        argv = shlex.split(line.replace("$R", "runs/loop/round_1"))[1:]
        ap.parse_args(argv)                     # raises SystemExit on any unknown option


def test_loop_round_expert_review_cycle(tmp_path):
    import pandas as pd
    from mine4ms_encoder.config import Config
    from mine4ms_encoder.lexicon import Lexicon
    from mine4ms_encoder.loop import run_round
    cfg = Config({"silver_min_confidence": 0.9, "require_affirmed": False, "audit_sample_size": 10,
                  "active_learning_size": 10, "active_learning_band": [0.4, 0.7],
                  "concept_candidates_size": 50, "concept_candidate_min_freq": 2})
    def pred(i, text, span, m, conf):
        s = text.index(span)
        return {"id": f"p{i}", "text": text, "spans": [{"start": s, "end": s + len(span), "label": m,
                                                         "text": span, "confidence": conf}]}
    preds = [pred(1, "had a fall today", "fall", "mobility", 0.95),
             pred(2, "unsteady on feet this am", "unsteady on feet", "mobility", 0.97),
             pred(3, "still unsteady on feet", "unsteady on feet", "mobility", 0.96),
             pred(4, "maybe confused", "confused", "mentation", 0.5)]
    lex = Lexicon([("fall", "mobility")], version="v")
    # an unrelated concepts file must not stop known lexicon terms from passing
    pd.DataFrame([{"term": "walker", "m_domain": "mobility", "status": "accept"}]).to_csv(tmp_path / "c.csv", index=False)
    r1 = run_round(preds, tmp_path / "c.csv", lex, tmp_path, 1, cfg)
    assert r1["silver_messages"] == 1 and r1["lexicon_grew"] is True                 # fall passes; walker added
    cand = pd.read_csv(tmp_path / "round_1" / "concept_candidates.csv")
    assert cand["term"].tolist() == ["unsteady on feet"] and cand["freq"].tolist() == [2]
    assert pd.read_csv(tmp_path / "round_1" / "active_learning.csv")["mediprocity_id"].tolist() == ["p4"]
    # experts accept the candidate; next round it counts for silver and enters the lexicon
    cand["status"] = "accept"
    cand.to_csv(tmp_path / "reviewed.csv", index=False)
    lex2 = Lexicon.load(tmp_path / "round_1" / "lexicon_round1.csv")
    r2 = run_round(preds, tmp_path / "reviewed.csv", lex2, tmp_path, 2, cfg)
    assert r2["silver_messages"] == 3 and "unsteady on feet" in Lexicon.load(tmp_path / "round_2" / "lexicon_round2.csv").terms
    assert r2["concept_candidates"] == 0


def test_load_gold_skips_unannotated(tmp_path):
    import pandas as pd
    from mine4ms_encoder.data.io import load_gold
    pd.DataFrame([{"mediprocity_id": "a", "message": "had a fall", "gold_spans": "[{'start': 6, 'end': 10, 'label': 'mobility', 'text': 'fall'}]"},
                  {"mediprocity_id": "b", "message": "bp stable", "gold_spans": "[]"},
                  {"mediprocity_id": "c", "message": "not reviewed yet", "gold_spans": ""}]).to_csv(tmp_path / "al.csv", index=False)
    recs, st = load_gold(tmp_path / "al.csv", skip_unannotated=True)
    assert [r["id"] for r in recs] == ["a", "b"] and st["skipped_unannotated"] == 1
    assert len(load_gold(tmp_path / "al.csv")[0]) == 3


def test_prepare_stops_on_missing_file(tmp_path, monkeypatch):
    import pytest, yaml
    from pathlib import Path
    from mine4ms_encoder.cli import main
    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root / "configs/default.yaml").read_text())
    (tmp_path / "g.csv").write_text("mediprocity_id,message,gold_spans\nM1,hi,[]\n")
    cfg["data"].update(gold_csv=str(tmp_path / "g.csv"), messages=str(tmp_path / "missing.xlsx"), survey=None)
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="does not exist"):
        main(["--config", "c.yaml", "prepare"])


def test_read_table_handles_windows_csv(tmp_path):
    from mine4ms_encoder.data.io import read_table
    p = tmp_path / "w.csv"
    p.write_bytes("mediprocity_id,message\nM1,caf\xe9 visit with daughter\n".encode("cp1252"))
    assert read_table(p)["message"].tolist() == ["café visit with daughter"]
    q = tmp_path / "u.csv"
    q.write_bytes("﻿mediprocity_id,message\nM2,ok\n".encode("utf-8"))      # Excel "CSV UTF-8" adds a BOM
    assert list(read_table(q).columns) == ["mediprocity_id", "message"]


def test_attach_metadata_fallbacks():
    import pandas as pd
    from mine4ms_encoder.data.io import attach_metadata
    msgs = pd.DataFrame([
        {"mediprocity_id": "M1", "message": "had a fall", "resident_id_number": "R1", "nursing_home": "NH1",
         "thread": "T1", "timestamp": "", "context": None, "_names": []},
        {"mediprocity_id": "M2", "message": "Pt more confused today!", "resident_id_number": "R2",
         "nursing_home": "NH1", "thread": "T2", "timestamp": "", "context": None, "_names": []},
        {"mediprocity_id": "M3", "message": "bp stable", "resident_id_number": "R3", "nursing_home": "NH2",
         "thread": "", "timestamp": "", "context": None, "_names": []},
        {"mediprocity_id": "M4", "message": "bp stable", "resident_id_number": "R4", "nursing_home": "NH2",
         "thread": "", "timestamp": "", "context": None, "_names": []}])
    gold = [{"id": i, "text": t, "spans": [], "resident_id": None} for i, t in
            [("M1", "had a fall"), ("M1a", "had a fall, part 2"), ("X9", "pt more confused today"),
             ("X10", "bp stable"), ("X11", "never seen")]]
    rep = attach_metadata(gold, msgs)
    by = {r["id"]: r for r in gold}
    assert by["M1"]["match"] == "id" and by["M1a"]["match"] == "id_base" and by["M1a"]["resident_id"] == "R1"
    assert by["X9"]["match"] == "text" and by["X9"]["export_id"] == "M2" and by["X9"]["resident_id"] == "R2"
    assert by["X10"]["match"] == "none"            # same text under two residents: ambiguous, not matched
    assert rep["match_methods"] == {"id": 1, "id_base": 1, "text": 1, "text_ambiguous": 1, "none": 2}
    assert rep["matched"] == 3 and rep["unmatched"] == 2


def test_unmatched_go_to_train_only():
    from mine4ms_encoder.data.splits import make_splits, split_report
    recs = _records(120, 30)
    for r in recs[:20]:
        r["resident_id"] = None
    sp = make_splits(recs, 0.2, 0.1, seed=3)
    no_res = {r["id"] for r in recs[:20]}
    assert no_res <= set(sp["train"]) and not no_res & (set(sp["dev"]) | set(sp["test"]))
    rep = split_report(recs, sp)
    assert rep["test"]["no_resident_id"] == 0 and rep["train"]["no_resident_id"] == 20
    sp2 = make_splits(recs, 0.2, 0.1, seed=3, unmatched_policy="own_group")
    assert set(sp2["test"]) & no_res


def test_short_test_texts_do_not_blank_contexts():
    from mine4ms_encoder.data.splits import drop_test_context, remove_overlap
    test = [{"id": "t1", "text": "ok"}, {"id": "t2", "text": "thank you"},
            {"id": "t3", "text": "Resident fell in the hallway at noon, no injury noted by the nurse"}]
    recs = [{"id": "a", "text": "x", "context": "ok will call the doctor about her pain"},
            {"id": "b", "text": "y", "context": "thank you"},
            {"id": "c", "text": "z", "context": "resident fell in the hallway at noon no injury noted by the nurse"},
            {"id": "d", "text": "w", "context": "no injury noted by the nurse"}]      # truncated tail
    out, n = drop_test_context(recs, test)
    assert [r["id"] for r in out if r["context"] is None] == ["c", "d"] and n == 2
    kept, rep = remove_overlap([{"id": "p1", "text": "ok"}, {"id": "p2", "text": "thank you!"},
                                {"id": "p3", "text": "resident fell in the hallway at noon no injury noted by the nurse"}], test)
    assert [r["id"] for r in kept] == ["p1", "p2"] and rep["exact"] == 1


def test_folds_balanced_with_one_large_resident():
    from mine4ms_encoder.data.splits import make_splits, split_report
    recs = _records(400, 40)
    for r in recs[:120]:                      # one resident with 120 messages
        r["resident_id"] = "BIG"
    sp = make_splits(recs, 0.2, 0.1, seed=1)
    rep = split_report(recs, sp)
    assert rep["dev"]["residents"] >= 3 and rep["test"]["residents"] >= 3
    assert 0.1 <= rep["test"]["messages"] / 400 <= 0.3


def test_placeholder_resident_ids_are_missing():
    from mine4ms_encoder.data.io import clean_resident_id
    assert [clean_resident_id(v) for v in ["R12", " 0 ", "Unknown", "N/A", None, ""]] == ["R12", None, None, None, None, None]


def test_derive_split_nested_and_locked():
    from mine4ms_encoder.data.splits import derive_split, make_splits
    recs = _records(200, 40)
    for r in recs[:30]:
        r["resident_id"] = None
    base = make_splits(recs, 0.2, 0.1, seed=4)
    half = derive_split(base, recs, 0.5, 0.67, seed=4)
    full = derive_split(base, recs, 1.0, 0.67, seed=4)
    assert half["test"] == base["test"] and half["dev"] == base["dev"]            # locked sets unchanged
    assert set(half["test_grow"]) <= set(full["test_grow"]) and set(half["dev_grow"]) <= set(full["dev_grow"])
    assert full["train"] == [] and 0 < len(half["train"]) < len(base["train"])
    released = set(full["released_dev"]) | set(full["released_test"])
    assert released == set(base["train"])                                        # release 1.0 = all training gold
    by = {r["id"]: r for r in recs}
    res_side = {}
    for side in ("released_dev", "released_test"):
        for i in full[side]:
            rid = by[i]["resident_id"]
            if rid:
                assert res_side.setdefault(rid, side) == side                     # a resident stays on one side
    zero = derive_split(base, recs, 0.0, 0.67, seed=4)
    assert zero["train"] == sorted(base["train"]) and zero["test_grow"] == sorted(base["test"])


def test_summarize_means_over_seeds(tmp_path, monkeypatch, capsys):
    import json
    from mine4ms_encoder.cli import main
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    def metrics(f):
        per = {m: {"f1": f, "precision": f, "recall": f, "support": 1} for m in LABELS}
        block = {**per, "micro": {"f1": f}, "macro": {"f1": f}}
        return {"strict": block, "partial": block, "n_messages": 93, "eval_set": {"split": "dev"}}
    for run, vals in {"A1": [0.50, 0.54, 0.52], "A3": [0.56, 0.55, 0.60]}.items():
        d = tmp_path / "runs" / run
        d.mkdir(parents=True)
        for i, v in enumerate(vals):
            (d / f"metrics_dev{'' if i == 0 else f'_s{42 + i}'}.json").write_text(json.dumps(metrics(v)))
    monkeypatch.chdir(tmp_path)
    main(["--config", str(root / "configs/default.yaml"), "summarize", "--runs", "A1", "A3",
          "--pattern", "runs/{run}/metrics_dev*.json", "--output", "summary.csv"])
    out = capsys.readouterr().out
    assert "highest mean strict micro F1: A3" in out
    import csv
    rows = list(csv.DictReader(open("summary.csv")))
    assert rows[0]["run"] == "A3" and rows[0]["seeds"] == "3"
    assert abs(float(rows[0]["strict_micro_f1_mean"]) - 0.57) < 1e-6
