"""Loaders for the gold set, the Mediprocity message export and generic tables.

Record format used throughout the package (one dict per text):
    {"id": str, "text": str, "context": str | None, "spans": [Span dicts],
     "resident_id": str | None, "nursing_home": str | None, "thread": str | None,
     "timestamp": str | None, "source": "gold" | "silver" | "unlabelled" | "survey",
     "weight": float}
Span dict: {"start": int, "end": int, "label": str, "text": str}
"""
from __future__ import annotations

import ast
import json
import logging
import re
from pathlib import Path
from typing import Iterable

import pandas as pd

from .. import LABELS

log = logging.getLogger(__name__)

LABEL_ALIASES = {
    "medication": "medication", "medications": "medication", "med": "medication", "meds": "medication",
    "mentation": "mentation", "ment": "mentation", "mind": "mentation", "mentation_4m": "mentation",
    "mobility": "mobility", "mob": "mobility",
    "what_matters": "what_matters", "whatmatters": "what_matters", "what_matters_most": "what_matters",
    "wm": "what_matters", "matters": "what_matters", "what_matters_4m": "what_matters",
}

MESSAGE_PII_COLUMNS = ["resident_last_name", "resident_middle_initial", "resident_first_name"]


def normalize_label(label: str) -> str | None:
    key = re.sub(r"[\s\-]+", "_", str(label).strip().lower())
    return LABEL_ALIASES.get(key, key if key in LABELS else None)


def read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path, dtype=str)
    if path.suffix.lower() in {".jsonl"}:
        return pd.read_json(path, lines=True, dtype=False)
    # Excel on Windows often saves CSVs as cp1252 rather than UTF-8; try the common encodings in turn.
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding=enc)
        except UnicodeDecodeError:
            continue
        if enc != "utf-8-sig":
            log.info("%s read with %s encoding (not UTF-8)", path.name, enc)
        return df
    raise ValueError(f"Could not decode {path}")


def parse_spans(raw) -> list[dict]:
    """Parse the gold_spans cell (Python-literal or JSON list of dicts)."""
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return []
    if isinstance(raw, list):
        return raw
    raw = str(raw).strip()
    if not raw or raw in {"[]", "nan", "None"}:
        return []
    try:
        val = json.loads(raw)
    except json.JSONDecodeError:
        val = ast.literal_eval(raw)
    return list(val)


def repair_span(text: str, span: dict, window: int = 30) -> dict | None:
    """Check offsets against the text; if they drift, search nearby for the span text."""
    start, end, stext = int(span["start"]), int(span["end"]), str(span.get("text", ""))
    if text[start:end] == stext or not stext:
        return {**span, "start": start, "end": end, "text": text[start:end]}
    lo = max(0, start - window)
    idx = text.find(stext, lo)
    if idx == -1 or idx > start + window:
        idx = text.lower().find(stext.lower(), lo)
    if idx != -1 and abs(idx - start) <= window:
        return {**span, "start": idx, "end": idx + len(stext), "text": text[idx: idx + len(stext)]}
    return None


def clean_spans(text: str, spans: Iterable[dict], record_id: str = "") -> tuple[list[dict], dict]:
    """Normalize labels, repair offsets, drop invalid spans and same-M overlaps (keep longest)."""
    stats = {"repaired": 0, "dropped_offset": 0, "dropped_label": 0, "dropped_overlap": 0}
    out: list[dict] = []
    for sp in spans:
        label = normalize_label(sp.get("label", ""))
        if label is None:
            stats["dropped_label"] += 1
            log.warning("%s: unknown label %r dropped", record_id, sp.get("label"))
            continue
        fixed = repair_span(text, sp)
        if fixed is None:
            stats["dropped_offset"] += 1
            log.warning("%s: span %r does not match text; dropped", record_id, sp)
            continue
        if fixed["start"] != int(sp["start"]):
            stats["repaired"] += 1
        fixed["label"] = label
        out.append({k: fixed[k] for k in ("start", "end", "label", "text")})
    # BIO per M cannot hold overlapping spans of the same M: keep the longest.
    final: list[dict] = []
    for label in LABELS:
        cand = sorted((s for s in out if s["label"] == label), key=lambda s: -(s["end"] - s["start"]))
        kept: list[dict] = []
        for s in cand:
            if any(s["start"] < k["end"] and k["start"] < s["end"] for k in kept):
                stats["dropped_overlap"] += 1
                continue
            kept.append(s)
        final.extend(kept)
    final.sort(key=lambda s: (s["start"], s["end"], s["label"]))
    return final, stats


def scrub_names(text: str, names: Iterable[str]) -> str:
    for name in names:
        name = str(name or "").strip()
        if len(name) >= 2 and name.lower() not in {"nan", "none"}:
            text = re.sub(rf"\b{re.escape(name)}\b", "[NAME]", text, flags=re.IGNORECASE)
    return text


def scrub_names_with_offsets(text: str, names: Iterable[str], spans: list[dict]) -> tuple[str, list[dict]]:
    """Replace names with [NAME] and shift span offsets. Name matches inside a span are left alone."""
    hits = []
    for name in names:
        name = str(name or "").strip()
        if len(name) < 2 or name.lower() in {"nan", "none"}:
            continue
        for m in re.finditer(rf"\b{re.escape(name)}\b", text, flags=re.IGNORECASE):
            if not any(m.start() < s["end"] and s["start"] < m.end() for s in spans):
                hits.append((m.start(), m.end()))
    hits = sorted(set(hits))
    merged: list[tuple[int, int]] = []
    for a, b in hits:
        if merged and a < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    new_spans = [dict(s) for s in spans]
    for a, b in reversed(merged):
        delta = len("[NAME]") - (b - a)
        text = text[:a] + "[NAME]" + text[b:]
        for s in new_spans:
            if s["start"] >= b:
                s["start"] += delta
                s["end"] += delta
    for s in new_spans:
        s["text"] = text[s["start"]:s["end"]]
    return text, new_spans


def load_messages(path: str | Path, scrub: bool = True, context: bool = True,
                  context_max_chars: int = 400) -> pd.DataFrame:
    """Load the Mediprocity export, scrub resident names and attach the previous thread message.

    Name columns are dropped from the output; the names are kept only in the private `_names`
    column so gold texts can be scrubbed with offset correction in `attach_metadata`.
    Never write `_names` to disk.
    """
    df = read_table(path).fillna("")
    required = {"mediprocity_id", "message"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Messages file is missing columns: {sorted(missing)}")
    df["mediprocity_id"] = df["mediprocity_id"].astype(str).str.strip()
    ts = (df.get("date", "").astype(str) + " " + df.get("time", "").astype(str)).str.strip()
    df["timestamp"] = ts
    df["_order"] = pd.to_datetime(ts, errors="coerce")
    if scrub:
        name_cols = [c for c in ("resident_first_name", "resident_last_name") if c in df.columns]
        df["message_clean"] = [
            scrub_names(str(r["message"]), [r[c] for c in name_cols]) for _, r in df.iterrows()
        ]
    else:
        df["message_clean"] = df["message"].astype(str)
    df["context"] = None
    if context and "thread" in df.columns:
        df = df.sort_values(["thread", "_order", "mediprocity_id"], kind="stable")
        prev = df.groupby("thread", sort=False)["message_clean"].shift(1)
        has_thread = df["thread"].astype(str).str.strip() != ""
        df["context"] = prev.where(has_thread & prev.notna(), None)
        df["context"] = df["context"].map(lambda c: c[-context_max_chars:] if isinstance(c, str) else None)
    name_cols = [c for c in ("resident_first_name", "resident_last_name") if c in df.columns]
    df["_names"] = [[r[c] for c in name_cols] for _, r in df.iterrows()] if scrub else [[] for _ in range(len(df))]
    drop = [c for c in MESSAGE_PII_COLUMNS if c in df.columns]
    return df.drop(columns=drop + ["_order"]).reset_index(drop=True)


def load_gold(path: str | Path, skip_unannotated: bool = False) -> tuple[list[dict], dict]:
    """skip_unannotated: drop rows whose gold_spans cell is blank (not yet annotated). A cell
    holding "[]" means annotated with no 4M spans and is kept."""
    df = read_table(path)
    need = {"mediprocity_id", "message", "gold_spans"}
    if need - set(df.columns):
        raise ValueError(f"Gold file must have columns {sorted(need)}; found {list(df.columns)}")
    records, totals = [], {"repaired": 0, "dropped_offset": 0, "dropped_label": 0, "dropped_overlap": 0,
                           "skipped_unannotated": 0}
    for _, row in df.iterrows():
        if skip_unannotated and not str(row["gold_spans"]).strip():
            totals["skipped_unannotated"] += 1
            continue
        rid = str(row["mediprocity_id"]).strip()
        text = str(row["message"])
        spans, st = clean_spans(text, parse_spans(row["gold_spans"]), rid)
        for k, v in st.items():
            totals[k] += v
        records.append({"id": rid, "text": text, "context": None, "spans": spans,
                        "resident_id": clean_resident_id(row.get("resident_id")) if "resident_id" in df.columns else None,
                        "nursing_home": (str(row.get("nursing_home") or "") or None) if "nursing_home" in df.columns else None,
                        "thread": None,
                        "timestamp": None, "source": "gold", "weight": 1.0})
    ids = [r["id"] for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate mediprocity_id values in the gold file")
    return records, totals


PLACEHOLDER_IDS = {"", "0", "00", "000", "-", "--", "na", "n/a", "nan", "none", "null", "unknown", "unk",
                   "missing", "?", "tbd", "999", "9999"}


def clean_resident_id(value) -> str | None:
    """Resident ID, or None for blanks and common placeholders that would otherwise group many
    unrelated messages as one 'resident'."""
    v = str(value or "").strip()
    return None if v.lower() in PLACEHOLDER_IDS else v


def _norm_msg(t: str) -> str:
    return re.sub(r"\W+", " ", str(t).lower()).strip()


def attach_metadata(gold: list[dict], messages: pd.DataFrame | None) -> dict:
    """Add resident, nursing home, thread, timestamp and thread context to gold records.

    Matching, in order: (1) exact mediprocity_id; (2) the ID without a trailing letter suffix
    (M02906a -> M02906); (3) exact normalized message text, used only when every export row with
    that text belongs to one resident. Each matched record gets `export_id` (the export row it
    matched) and `match` (id / id_base / text); unmatched records get match = "none"."""
    counts = {"id": 0, "id_base": 0, "text": 0, "text_ambiguous": 0, "none": 0}
    if messages is None:
        for r in gold:
            r["match"] = "none"
        counts["none"] = len(gold)
        return {"matched": 0, "unmatched": len(gold), "match_methods": counts}
    meta = messages.drop_duplicates("mediprocity_id").set_index("mediprocity_id")
    by_text: dict[str, list[str]] = {}
    for mid, msg in zip(messages["mediprocity_id"], messages["message"]):
        by_text.setdefault(_norm_msg(msg), []).append(mid)
    for r in gold:
        export_id, how = None, "none"
        if r["id"] in meta.index:
            export_id, how = r["id"], "id"
        else:
            base = re.sub(r"[A-Za-z]+$", "", r["id"])
            if base != r["id"] and base in meta.index:
                export_id, how = base, "id_base"
            else:
                cands = by_text.get(_norm_msg(r["text"]), [])
                residents = {clean_resident_id(meta.loc[c].get("resident_id_number")) for c in cands}
                if cands and len(residents) == 1 and None not in residents:
                    export_id, how = cands[0], "text"
                elif cands:
                    counts["text_ambiguous"] += 1
        counts[how] += 1
        r["match"] = how
        if export_id is None:
            continue
        row = meta.loc[export_id]
        r["export_id"] = export_id
        r["resident_id"] = clean_resident_id(row.get("resident_id_number"))
        r["nursing_home"] = str(row.get("nursing_home", "") or "") or None
        r["thread"] = str(row.get("thread", "") or "") or None
        r["timestamp"] = str(row.get("timestamp", "") or "") or None
        ctx = row.get("context")
        r["context"] = ctx if isinstance(ctx, str) and ctx else None
        names = row.get("_names") or []
        if names:
            r["text"], r["spans"] = scrub_names_with_offsets(r["text"], names, r["spans"])
    matched = len(gold) - counts["none"]
    return {"matched": matched, "unmatched": counts["none"], "match_methods": counts}


def messages_to_records(messages: pd.DataFrame, exclude_ids: set[str] | None = None) -> list[dict]:
    exclude_ids = exclude_ids or set()
    out = []
    for _, row in messages.iterrows():
        mid = row["mediprocity_id"]
        if mid in exclude_ids or not str(row["message_clean"]).strip():
            continue
        out.append({"id": mid, "text": str(row["message_clean"]),
                    "context": row["context"] if isinstance(row.get("context"), str) else None,
                    "spans": [], "resident_id": clean_resident_id(row.get("resident_id_number")),
                    "nursing_home": str(row.get("nursing_home", "") or "") or None,
                    "thread": str(row.get("thread", "") or "") or None,
                    "timestamp": row.get("timestamp") or None, "source": "unlabelled", "weight": 1.0})
    return out


def write_jsonl(records: Iterable[dict], path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
