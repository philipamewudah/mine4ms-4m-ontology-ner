"""Stage A hybrid masking: random tokens + whole 4M-taxonomy spans, with span-domain targets.

Budget: `mask_prob` of the non-special tokens in each sequence. Up to `span_mask_share` of the
budget goes to lexicon spans (masked as whole phrases, e.g. "unsteady on feet" -> 3 masks);
the rest goes to random non-lexicon spans (class "none" for the span-domain head) and random
single tokens. Selected positions follow BERT's 80/10/10 replacement rule.
"""
from __future__ import annotations

import random

import torch

from . import LABELS

NONE_CLASS = len(LABELS)          # span-domain classes: 4 Ms + none


def token_spans_from_chars(offsets: list[tuple[int, int]], char_spans: list[dict],
                           special: list[int]) -> list[tuple[list[int], int]]:
    out = []
    for sp in char_spans:
        toks = [i for i, (s, e) in enumerate(offsets)
                if not special[i] and e > s and s < sp["end"] and e > sp["start"]]
        if toks:
            out.append((toks, LABELS.index(sp["label"]) if sp["label"] in LABELS else -1))
    return out


class HybridMaskingCollator:
    def __init__(self, tokenizer, lexicon, max_length: int = 512, mask_prob: float = 0.15,
                 span_mask_share: float = 0.5, none_span_examples: int = 2, seed: int = 0):
        self.tok = tokenizer
        self.lex = lexicon
        self.max_length = max_length
        self.mask_prob = mask_prob
        self.span_share = span_mask_share
        self.n_none = none_span_examples
        self.rng = random.Random(seed)
        self.special_ids = set(tokenizer.all_special_ids)
        self.replace_ids = [i for i in range(len(tokenizer)) if i not in self.special_ids]

    def encode(self, text: str) -> dict:
        enc = self.tok(text, truncation=True, max_length=self.max_length, return_offsets_mapping=True,
                       return_special_tokens_mask=True)
        lex_spans = self.lex.find(text) if self.lex is not None else []
        enc["lex_tok_spans"] = token_spans_from_chars(enc["offset_mapping"], lex_spans,
                                                      enc["special_tokens_mask"])
        return enc

    def _select(self, enc: dict) -> tuple[set[int], list[tuple[list[int], int]]]:
        special = enc["special_tokens_mask"]
        cand = [i for i, s in enumerate(special) if not s]
        if not cand:
            return set(), []
        budget = max(1, round(self.mask_prob * len(cand)))
        span_budget = int(round(budget * self.span_share))
        chosen: set[int] = set()
        span_targets: list[tuple[list[int], int]] = []
        lex = list(enc["lex_tok_spans"])
        self.rng.shuffle(lex)
        for toks, lab in lex:
            if len(chosen) + len(toks) > span_budget:
                continue
            if chosen.isdisjoint(toks):
                chosen.update(toks)
                if lab >= 0:                       # multi-M terms are masked but get no span label
                    span_targets.append((toks, lab))
        in_lex = {t for toks, _ in enc["lex_tok_spans"] for t in toks}
        free = [i for i in cand if i not in in_lex and i not in chosen]
        for _ in range(self.n_none):
            if len(chosen) >= budget or not free:
                break
            length = self.rng.randint(1, 3)
            start = self.rng.choice(free)
            toks = [t for t in range(start, start + length) if t in set(free)]
            toks = toks[: max(0, budget - len(chosen))]
            if toks and chosen.isdisjoint(toks):
                chosen.update(toks)
                span_targets.append((toks, NONE_CLASS))
                free = [i for i in free if i not in chosen]
        remaining = [i for i in cand if i not in chosen]
        self.rng.shuffle(remaining)
        chosen.update(remaining[: max(0, budget - len(chosen))])
        return chosen, span_targets

    def __call__(self, batch: list[dict]) -> dict:
        maxlen = max(len(e["input_ids"]) for e in batch)
        pad = self.tok.pad_token_id
        ids, att, tti, labels = [], [], [], []
        span_batch, span_pos, span_lab = [], [], []
        for b, enc in enumerate(batch):
            x = list(enc["input_ids"])
            y = [-100] * len(x)
            chosen, spans = self._select(enc)
            for i in chosen:
                y[i] = x[i]
                r = self.rng.random()
                if r < 0.8:
                    x[i] = self.tok.mask_token_id
                elif r < 0.9 and self.replace_ids:
                    x[i] = self.rng.choice(self.replace_ids)
            n = len(x)
            ids.append(x + [pad] * (maxlen - n))
            labels.append(y + [-100] * (maxlen - n))
            att.append(list(enc["attention_mask"]) + [0] * (maxlen - n))
            tt = enc.get("token_type_ids") or [0] * n
            tti.append(list(tt) + [0] * (maxlen - n))
            for toks, lab in spans:
                span_batch.append(b)
                span_pos.append(toks)
                span_lab.append(lab)
        out = {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(att),
               "token_type_ids": torch.tensor(tti), "labels": torch.tensor(labels)}
        if span_pos:
            w = max(len(p) for p in span_pos)
            out["span_batch"] = torch.tensor(span_batch)
            out["span_index"] = torch.tensor([p + [-1] * (w - len(p)) for p in span_pos])
            out["span_label"] = torch.tensor(span_lab)
        return out
