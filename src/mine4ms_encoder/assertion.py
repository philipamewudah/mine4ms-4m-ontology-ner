"""Lightweight ConText-style assertion tagging for predicted 4M spans.

Each span gets one status: other_person > negated > hypothetical > uncertain > affirmed
(first match in that priority wins). Triggers are searched in the same sentence, outside the
span: up to `pre_window` words before it and `post_window` words after it. A scope terminator
("but", "however", ...) between the trigger and the span blocks the trigger.

This is a transparent rule baseline so the loop can run without an external tagger. A medspaCy
ConText pipeline can replace it: write the same JSONL fields (id, start, end, assertion).

Note for What Matters: a negated phrase often states a preference ("does not want to go to
the hospital"), so a strict "affirmed only" silver filter drops such spans. That is
conservative, not wrong.
"""
from __future__ import annotations

import re

PRE = {
    "other_person": ["family history of", "family hx of", "fhx", "fh of", "mother has", "father has",
                     "husband has", "wife has", "daughter has", "son has", "sister has", "brother has",
                     "roommate", "another resident", "other resident"],
    "negated": ["no signs of", "no sign of", "no evidence of", "negative for", "free of", "absence of",
                "denies", "denied", "deny", "without", "never", "not", "no", "none"],
    "hypothetical": ["monitor for", "monitoring for", "watch for", "at risk for", "at risk of", "risk for",
                     "risk of", "to prevent", "prevent", "in case", "if"],
    "uncertain": ["suspicion of", "question of", "concern for", "concerned for", "rule out", "r/o",
                  "possible", "possibly", "probable", "probably", "likely", "suspected", "suspect",
                  "questionable", "maybe", "may", "might", "could", "versus", "vs"],
}
POST = {
    "negated": ["ruled out", "not present", "negative", "denied", "absent"],
    "uncertain": ["?", "possible", "suspected", "questionable"],
}
TERMINATORS = {"but", "however", "although", "though", "except", "aside", "which", "who", "yet"}
PRIORITY = ("other_person", "negated", "hypothetical", "uncertain")
_SENT = re.compile(r"[.;!\n]+")
_WORD = re.compile(r"\?|[\w/&']+")


def _sentence_bounds(text: str, start: int, end: int) -> tuple[int, int]:
    lo = 0
    for m in _SENT.finditer(text):
        if m.end() <= start:
            lo = m.end()
        elif m.start() >= end:
            return lo, m.start()
    return lo, len(text)


def _phrase_hits(words: list[str], phrases: list[str]) -> list[tuple[int, str]]:
    """(position of the phrase's first word, phrase) for every phrase match in the word list."""
    hits = []
    for ph in phrases:
        toks = ph.split()
        n = len(toks)
        for i in range(len(words) - n + 1):
            if words[i:i + n] == toks:
                hits.append((i, ph))
    return hits


def assert_span(text: str, start: int, end: int, pre_window: int = 6, post_window: int = 3) -> tuple[str, str | None]:
    lo, hi = _sentence_bounds(text, start, end)
    before = [w.lower() for w in _WORD.findall(text[lo:start])]
    after = [w.lower() for w in _WORD.findall(text[end:hi])]
    before = before[-pre_window:]
    after = after[:post_window]
    found: dict[str, str] = {}
    for status in PRIORITY:
        for pos, ph in _phrase_hits(before, PRE.get(status, [])):
            between = before[pos + len(ph.split()):]
            if not TERMINATORS & set(between):
                found.setdefault(status, ph)
        for pos, ph in _phrase_hits(after, POST.get(status, [])):
            if not TERMINATORS & set(after[:pos]):
                found.setdefault(status, ph)
    for status in PRIORITY:
        if status in found:
            return status, found[status]
    return "affirmed", None


def assert_predictions(predictions: list[dict], pre_window: int = 6, post_window: int = 3) -> list[dict]:
    out = []
    for p in predictions:
        for sp in p["spans"]:
            status, trig = assert_span(p["text"], sp["start"], sp["end"], pre_window, post_window)
            out.append({"id": p["id"], "start": sp["start"], "end": sp["end"], "label": sp["label"],
                        "text": sp["text"], "assertion": status, "trigger": trig})
    return out
