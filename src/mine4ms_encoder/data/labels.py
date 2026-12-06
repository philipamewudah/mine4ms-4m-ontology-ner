"""Character spans <-> per-M BIO token tags, for a fast (offset-returning) tokenizer.

Each M gets its own tag sequence (O=0, B=1, I=2) over the tokens of segment A (the current
message). Segment B (previous thread message) is context only and is never tagged. Because
segment A always starts right after [CLS], its tokens form a prefix once position 0 is dropped,
which is the layout the CRF expects.
"""
from __future__ import annotations

import logging

log = logging.getLogger(__name__)

O, B, I = 0, 1, 2
TAGS = ("O", "B", "I")


def encode_record(tokenizer, record: dict, labels: tuple[str, ...], max_length: int = 512,
                  use_context: bool = True) -> dict:
    text = record["text"]
    context = record.get("context") if use_context else None
    if context:
        n_a = len(tokenizer(text, add_special_tokens=False)["input_ids"])
        if n_a > max_length - 4:
            context = None
    kwargs = dict(max_length=max_length, truncation="only_second" if context else True,
                  return_offsets_mapping=True)
    enc = tokenizer(text, context, **kwargs) if context else tokenizer(text, **kwargs)
    seq_ids = enc.sequence_ids()
    a_pos = [i for i, s in enumerate(seq_ids) if s == 0]
    if a_pos and a_pos != list(range(1, 1 + len(a_pos))):
        raise RuntimeError("Segment A tokens are not contiguous after [CLS]")
    offsets = [tuple(enc["offset_mapping"][i]) for i in a_pos]
    tags = [[O] * len(a_pos) for _ in labels]
    lost = 0
    for sp in record.get("spans", []):
        if sp["label"] not in labels:
            continue
        m = labels.index(sp["label"])
        hit = [j for j, (s, e) in enumerate(offsets) if e > s and s < sp["end"] and e > sp["start"]]
        if not hit:
            lost += 1
            continue
        tags[m][hit[0]] = B
        for j in hit[1:]:
            tags[m][j] = I
    if lost:
        log.debug("%s: %d span(s) fell outside the truncated sequence", record["id"], lost)
    return {
        "id": record["id"],
        "input_ids": enc["input_ids"],
        "attention_mask": enc["attention_mask"],
        "token_type_ids": enc.get("token_type_ids", [0] * len(enc["input_ids"])),
        "offsets": offsets,
        "crf_len": len(a_pos),
        "tags": tags,
        "weight": float(record.get("weight", 1.0)),
        "lost_spans": lost,
    }


def tags_to_spans(tags: list[int], offsets: list[tuple[int, int]], text: str, label: str,
                  probs: list[float] | None = None) -> list[dict]:
    """Decode one M's tag sequence into character spans (an orphan I starts a new span)."""
    spans, cur = [], None
    for j, t in enumerate(tags):
        s, e = offsets[j]
        if e <= s:
            continue
        if t == B or (t == I and cur is None):
            if cur:
                spans.append(cur)
            cur = {"start": s, "end": e, "tok": [j]}
        elif t == I and cur is not None:
            cur["end"] = e
            cur["tok"].append(j)
        else:
            if cur:
                spans.append(cur)
            cur = None
    if cur:
        spans.append(cur)
    out = []
    for sp in spans:
        conf = None
        if probs is not None:
            conf = float(sum(probs[j] for j in sp["tok"]) / len(sp["tok"]))
        out.append({"start": sp["start"], "end": sp["end"], "label": label,
                    "text": text[sp["start"]:sp["end"]], "confidence": conf})
    return out
