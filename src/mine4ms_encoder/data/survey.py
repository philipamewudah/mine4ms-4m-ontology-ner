"""Build unlabelled survey narratives from the MOQI INTERACT transfer-review export.

Only free-text fields from Sections 1-3 are used, grouped by hindsight risk tier (design plan,
Section 7). Sections 4 (transfer description, outcome) and 5 (avoidability, improvement) are
never read, which removes the most direct label leakage. Higher-risk fields that describe
process failures are excluded entirely; Q33 and Q45 are kept only after hindsight-phrase masking.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .io import read_table, scrub_names

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class SurveyField:
    column: str
    heading: str
    tier: str          # low | moderate | higher_masked
    section: int


SURVEY_FIELDS: tuple[SurveyField, ...] = (
    # Section 1 - risk factors (pre-existing background facts): low risk
    SurveyField("Q8_3_TEXT", "Primary goal of admission (other)", "low", 1),
    SurveyField("Q10", "Other major diagnoses at admission", "low", 1),
    SurveyField("Q11", "Chronic pain location at admission", "low", 1),
    SurveyField("Q13", "Chronic pain noted at admission", "low", 1),
    SurveyField("Q14", "Other major diagnosis at admission", "low", 1),
    SurveyField("Q18", "Hospitalizations in prior 30 days", "low", 1),
    SurveyField("Q20", "Hospitalizations or ED visits in past 12 months", "low", 1),
    # Section 2 - acute change in condition: written afterwards, describes pre-transfer events
    SurveyField("Q25", "Other new or worsening symptoms", "moderate", 2),
    SurveyField("Q27", "Other abnormal labs or tests", "moderate", 2),
    SurveyField("Q28", "Change that led to the transfer", "moderate", 2),
    SurveyField("Q30", "Other or presumed diagnosis", "moderate", 2),
    # Section 3 - evaluation and management
    SurveyField("Q47_74_TEXT", "Other testing before transfer", "moderate", 3),
    SurveyField("Q48_49_TEXT", "Other interventions before transfer", "moderate", 3),
    SurveyField("Q50_3_TEXT", "CPR status (other)", "low", 3),
    SurveyField("Q33", "Evaluation and management of the change", "higher_masked", 3),
    SurveyField("Q45", "Other evaluations or communications", "higher_masked", 3),
)

# Never used as model text (process-failure explanations or post-transfer by definition).
EXCLUDED_FIELDS = ("Q37", "Q42", "Q53")
# Columns holding names in the Qualtrics export; used only for scrubbing.
SURVEY_NAME_COLUMNS = ("lastname", "firstname", "RecipientLastName", "RecipientFirstName")
INCIDENT_ID = "Qualtrics.Incident.ID"
RESIDENT_ID = "Resident ID #"
FACILITY = "Q3"


def load_hindsight_phrases(path: str | Path) -> list[tuple[str, str]]:
    phrases = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        cat, _, phrase = line.partition("\t") if "\t" in line else ("other", "", line)
        phrases.append((cat.strip(), phrase.strip().lower()))
    return phrases


class HindsightMasker:
    def __init__(self, phrases: list[tuple[str, str]], mode: str = "remove"):
        if mode not in {"remove", "placeholder"}:
            raise ValueError("mask_mode must be 'remove' or 'placeholder'")
        self.mode = mode
        ordered = sorted({p for _, p in phrases}, key=len, reverse=True)
        self.category = {p: c for c, p in phrases}
        self.pattern = re.compile(r"\b(" + "|".join(re.escape(p) for p in ordered) + r")\b", re.IGNORECASE) \
            if ordered else None

    def __call__(self, text: str) -> tuple[str, list[str]]:
        if not self.pattern or not text:
            return text, []
        hits = [self.category.get(m.group(0).lower(), "other") for m in self.pattern.finditer(text)]
        repl = "" if self.mode == "remove" else "[HINDSIGHT]"
        out = self.pattern.sub(repl, text)
        out = re.sub(r"\s{2,}", " ", out).strip()
        return out, hits


def _clean(value) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    s = str(value).strip()
    return "" if s.lower() in {"nan", "none", "n/a", "na", "-99"} else s


def build_survey_notes(path: str | Path, phrases_path: str | Path, include_tiers=("low", "moderate", "higher_masked"),
                       mask_mode: str = "remove", exclude_incident_ids: set[str] | None = None,
                       scrub: bool = True) -> tuple[list[dict], dict]:
    df = read_table(path).fillna("")
    if INCIDENT_ID not in df.columns:
        raise ValueError(f"Survey export must contain {INCIDENT_ID!r}")
    masker = HindsightMasker(load_hindsight_phrases(phrases_path), mode=mask_mode)
    fields = [f for f in SURVEY_FIELDS if f.tier in set(include_tiers) and f.column in df.columns]
    missing = [f.column for f in SURVEY_FIELDS if f.column not in df.columns]
    if missing:
        log.warning("Survey columns not found and skipped: %s", missing)
    exclude_incident_ids = exclude_incident_ids or set()
    notes, n_masked_notes, hit_counts = [], 0, {}
    for _, row in df.iterrows():
        inc = _clean(row[INCIDENT_ID])
        if not inc or inc in exclude_incident_ids:
            continue
        names = [row[c] for c in SURVEY_NAME_COLUMNS if c in df.columns]
        parts, note_hits = [], []
        for f in fields:
            val = _clean(row[f.column])
            if not val:
                continue
            if scrub:
                val = scrub_names(val, names)
            val, hits = masker(val)       # applied to every tier, not just higher_masked
            note_hits += hits
            if val:
                parts.append(f"{f.heading}: {val}")
        if not parts:
            continue
        if note_hits:
            n_masked_notes += 1
            for h in note_hits:
                hit_counts[h] = hit_counts.get(h, 0) + 1
        notes.append({"id": f"survey_{inc}", "text": "\n".join(parts), "context": None, "spans": [],
                      "resident_id": _clean(row.get(RESIDENT_ID, "")) or None,
                      "nursing_home": _clean(row.get(FACILITY, "")) or None, "thread": None,
                      "timestamp": None, "source": "survey", "weight": 1.0})
    report = {"notes": len(notes), "fields_used": [f.column for f in fields],
              "excluded_fields": list(EXCLUDED_FIELDS), "sections_used": [1, 2, 3],
              "notes_with_masked_phrase": n_masked_notes,
              "share_with_masked_phrase": round(n_masked_notes / max(1, len(notes)), 4),
              "masked_phrase_hits_by_category": hit_counts, "mask_mode": mask_mode,
              "include_tiers": list(include_tiers)}
    return notes, report
