"""Synthetic data matching the real file layouts, plus a tiny BERT backbone, for smoke tests.

No real resident data is used. Usage:
    python scripts/make_synthetic_data.py --out data/synthetic
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd

TEMPLATES = [
    ("pt unsteady on feet after new {med}, family wants her kept comfortable",
     [("unsteady on feet", "mobility"), ("{med}", "medication"), ("kept comfortable", "what_matters")]),
    ("getting ready to head into a care plan. but can call after. i wonder if his h/h is low",
     [("care plan", "what_matters")]),
    ("resident more confused this am, possible delirium, held {med}",
     [("confused", "mentation"), ("delirium", "mentation"), ("{med}", "medication")]),
    ("{name} had a fall overnight, no injury, using walker now",
     [("fall", "mobility"), ("walker", "mobility")]),
    ("daughter asked about hospice and dnr status",
     [("hospice", "what_matters"), ("dnr", "what_matters")]),
    ("bp stable, eating well, no concerns today", []),
    ("started {med} for agitation, monitor for sedation",
     [("{med}", "medication"), ("agitation", "mentation"), ("sedation", "mentation")]),
    ("pt refused therapy, wants to stay in bed", [("refused therapy", "mobility"), ("wants to stay in bed", "what_matters")]),
]
MEDS = ["lorazepam", "haloperidol", "tramadol", "trazodone", "seroquel"]
FIRST = ["mary", "john", "ruth", "frank", "alice", "george"]
LAST = ["smith", "jones", "brown", "miller", "davis", "wilson"]
SURVEY_TEXT = {
    "Q10": "copd, chf, dementia", "Q14": "afib on warfarin", "Q18": "none", "Q20": "er visit for fall in may",
    "Q25": "increased confusion and poor intake", "Q27": "wbc elevated",
    "Q28": "resident found on floor, unsteady on feet, family wants hospital evaluation",
    "Q30": "uti", "Q33": "aprn assessed resident. in retrospect could have been managed here with iv fluids",
    "Q37": "aprn not available", "Q53": "dnr added", "Q69": "might have been prevented", "Q65": "Yes",
}


def make_message(i: int, rng: random.Random) -> tuple[str, list[dict], str, str]:
    tpl, ents = TEMPLATES[i % len(TEMPLATES)]
    med, first, last = rng.choice(MEDS), rng.choice(FIRST), rng.choice(LAST)
    text = tpl.replace("{med}", med).replace("{name}", first)
    spans, cursor = [], 0
    for phrase, label in ents:
        phrase = phrase.replace("{med}", med)
        idx = text.find(phrase, cursor if phrase != "fall" else 0)
        if idx == -1:
            idx = text.find(phrase)
        spans.append({"start": idx, "end": idx + len(phrase), "label": label, "text": phrase})
    return text, spans, first, last


def build(out: Path, n_gold: int = 160, n_unlabelled: int = 240, n_residents: int = 40, seed: int = 0) -> dict:
    rng = random.Random(seed)
    out.mkdir(parents=True, exist_ok=True)
    msgs, gold = [], []
    for i in range(n_gold + n_unlabelled):
        text, spans, first, last = make_message(i, rng)
        if i >= n_gold and i % 2:                 # half the unlabelled messages are unique texts
            text = f"{text}, update {i}"
        res = i % n_residents
        mid = f"M{10000 + i}"
        msgs.append({"mediprocity_id": mid, "resident_id_number": f"R{res:03d}", "resident_last_name": last,
                     "resident_middle_initial": "", "resident_first_name": first,
                     "nursing_home": f"NH{res % 16:02d}", "text_message_subject": "update",
                     "date": f"2016-0{1 + i % 9}-1{i % 9}", "time": f"{8 + i % 10}:00", "message": text,
                     "thread": f"T{i // 3:04d}"})
        if i < n_gold:
            gold.append({"mediprocity_id": mid, "message": text, "gold_spans": str(spans)})
    pd.DataFrame(gold).to_csv(out / "gold_dataset.csv", index=False)
    pd.DataFrame(msgs).to_excel(out / "mediprocity_text_messages.xlsx", index=False)
    survey = []
    for k in range(30):
        row = {"Qualtrics.Incident.ID": f"INC{k:04d}", "Resident ID #": f"R{k % n_residents:03d}", "Q3": "NH01",
               "lastname": "smith", "firstname": "mary", **SURVEY_TEXT}
        survey.append(row)
    pd.DataFrame(survey).to_excel(out / "moqi_survey.xlsx", index=False)
    lex = [("unsteady on feet", "mobility"), ("fall", "mobility"), ("walker", "mobility"),
           ("confused", "mentation"), ("delirium", "mentation"), ("agitation", "mentation"),
           ("hospice", "what_matters"), ("care plan", "what_matters"), ("dnr", "what_matters")] + \
          [(m, "medication") for m in MEDS[:3]]
    (out / "lexicon").mkdir(exist_ok=True)
    pd.DataFrame(lex, columns=["term", "m_domain"]).to_csv(out / "lexicon" / "seed_4m_lexicon.csv", index=False)
    concepts = lex + [("tramadol", "medication"), ("sedation", "mentation"), ("kept comfortable", "what_matters"),
                      ("trazodone", "medication"), ("seroquel", "medication"), ("refused therapy", "mobility"),
                      ("wants to stay in bed", "what_matters")]
    pd.DataFrame([{"term": t, "m_domain": m, "concept_id": f"C{i:04d}", "status": "accepted"}
                  for i, (t, m) in enumerate(concepts)]).to_csv(out / "accepted_concepts.csv", index=False)
    return {"gold": len(gold), "messages": len(msgs), "survey": len(survey)}


def build_tiny_backbone(out: Path, corpus_dir: Path) -> Path:
    """A 12-layer, 32-dim BERT with a WordPiece vocab built from the synthetic text."""
    import re
    from transformers import BertConfig, BertForMaskedLM, BertTokenizerFast

    words = set()
    for f in ["gold_dataset.csv"]:
        for t in pd.read_csv(corpus_dir / f)["message"]:
            words.update(re.findall(r"\w+|[^\w\s]", t.lower()))
    for t in list(SURVEY_TEXT.values()) + ["[NAME]", "name", ":", "other", "major", "diagnoses", "at", "admission"]:
        words.update(re.findall(r"\w+|[^\w\s]", t.lower()))
    chars = {c for w in words for c in w}
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + sorted(words) + sorted(f"##{c}" for c in chars) + sorted(chars - words)
    out.mkdir(parents=True, exist_ok=True)
    (out / "vocab.txt").write_text("\n".join(dict.fromkeys(vocab)), encoding="utf-8")
    from tokenizers import Tokenizer, decoders, normalizers, pre_tokenizers, processors
    from tokenizers.models import WordPiece
    vmap = {w: i for i, w in enumerate(dict.fromkeys(vocab))}
    core = Tokenizer(WordPiece(vmap, unk_token="[UNK]"))
    core.normalizer = normalizers.BertNormalizer(lowercase=True)
    core.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    core.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", vmap["[CLS]"]), ("[SEP]", vmap["[SEP]"])])
    core.decoder = decoders.WordPiece()
    tok = BertTokenizerFast(tokenizer_object=core, unk_token="[UNK]", sep_token="[SEP]", pad_token="[PAD]",
                            cls_token="[CLS]", mask_token="[MASK]")
    assert len(tok) == len(vmap), (len(tok), len(vmap))
    tok.save_pretrained(out)
    cfg = BertConfig(vocab_size=len(tok), hidden_size=32, num_hidden_layers=12, num_attention_heads=2,
                     intermediate_size=64, max_position_embeddings=128)
    BertForMaskedLM(cfg).save_pretrained(out)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--tiny-backbone", default=None, help="also write a tiny BERT here")
    a = ap.parse_args()
    print(build(Path(a.out)))
    if a.tiny_backbone:
        print(build_tiny_backbone(Path(a.tiny_backbone), Path(a.out)))
