"""Expanded evaluation arm: grow dev and test with new expert annotations, without leakage.

Rules enforced here:
  * New evaluation messages come only from residents already in that split (test grows from test
    residents, dev from dev residents), so no resident ever crosses into training.
  * Candidates are sampled at random (spread across facilities), never chosen by the model, and the
    annotation sheet carries no model predictions, so annotators are not anchored.
  * Each expansion is a locked, versioned set. Version 1 is the original split; version N is the
    original plus every addition up to N. Every model is re-scored on the same version.

Files (in <splits.dir>/eval_sets/):
  <split>_additions.jsonl   annotated records added to the split (all versions)
  <split>_manifest.json     versions: cumulative added IDs, hash, source files, time
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .data.io import load_gold, read_jsonl, write_jsonl


def _dir(splits_dir: str | Path) -> Path:
    return Path(splits_dir) / "eval_sets"


def _norm(t: str) -> str:
    return re.sub(r"\W+", " ", str(t).lower()).strip()


def _hash(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def load_manifest(splits_dir, split: str) -> dict:
    p = _dir(splits_dir) / f"{split}_manifest.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"split": split, "versions": []}


def latest_version(splits_dir, split: str) -> int:
    vs = load_manifest(splits_dir, split)["versions"]
    return vs[-1]["version"] if vs else 1


def additions(splits_dir, split: str, version: int | None = None) -> list[dict]:
    """Records added to `split` up to `version` (1 or None -> none). Fails if a version was edited."""
    if not version or version <= 1:
        return []
    man = load_manifest(splits_dir, split)
    match = [v for v in man["versions"] if v["version"] == version]
    if not match:
        have = [1] + [v["version"] for v in man["versions"]]
        raise ValueError(f"{split} has no evaluation version {version}; available: {have}")
    ids = match[0]["ids"]
    if _hash(ids) != match[0]["sha256"]:
        raise ValueError(f"{split} evaluation version {version} was modified after locking")
    recs = {r["id"]: r for r in read_jsonl(_dir(splits_dir) / f"{split}_additions.jsonl")}
    missing = [i for i in ids if i not in recs]
    if missing:
        raise ValueError(f"{len(missing)} records of {split} v{version} are missing from the additions file")
    return [recs[i] for i in ids]


def all_added_ids(splits_dir) -> set[str]:
    out = set()
    for split in ("dev", "test"):
        for v in load_manifest(splits_dir, split)["versions"]:
            out |= set(v["ids"])
    return out


def sample_candidates(unlabelled: list[dict], residents: set[str], exclude_ids: set[str],
                      exclude_texts: set[str], n: int, seed: int, min_tokens: int = 3) -> list[dict]:
    """Random sample of `n` unlabelled messages from `residents`, spread across facilities in
    proportion to their share of candidates. Skips IDs already used, exact copies of existing
    gold/evaluation texts, and messages shorter than `min_tokens` words."""
    cands = [r for r in unlabelled
             if r.get("resident_id") in residents and r["id"] not in exclude_ids
             and _norm(r["text"]) not in exclude_texts and len(_norm(r["text"]).split()) >= min_tokens]
    rng = random.Random(seed)
    by_fac = defaultdict(list)
    for r in cands:
        by_fac[r.get("nursing_home") or "unknown"].append(r)
    for v in by_fac.values():
        rng.shuffle(v)
    n = min(n, len(cands))
    picked: list[dict] = []
    if n:
        quotas = {f: int(n * len(v) / len(cands)) for f, v in by_fac.items()}
        for f, q in quotas.items():
            picked += by_fac[f][:q]
        rest = [r for f, v in by_fac.items() for r in v[quotas[f]:]]
        rng.shuffle(rest)
        picked += rest[: n - len(picked)]
    rng.shuffle(picked)
    return picked


def write_annotation_sheet(records: list[dict], path: str | Path) -> None:
    """Blind sheet: message and metadata only, no model output. Annotators fill gold_spans in the
    gold format ([] when a message has no 4M content; blank = not yet annotated)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"mediprocity_id": r["id"], "message": r["text"], "resident_id": r.get("resident_id") or "",
                   "nursing_home": r.get("nursing_home") or "", "gold_spans": ""} for r in records],
                 columns=["mediprocity_id", "message", "resident_id", "nursing_home", "gold_spans"]) \
        .to_csv(path, index=False)


def add_version(splits_dir, split: str, sheet: str | Path, split_residents: set[str],
                used_ids: set[str], context_by_id: dict[str, str | None] | None = None) -> dict:
    """Validate an annotated sheet and lock it as the next evaluation version of `split`."""
    recs, st = load_gold(sheet, skip_unannotated=True)
    bad_res = [r["id"] for r in recs if r.get("resident_id") not in split_residents]
    if bad_res:
        raise ValueError(f"{len(bad_res)} messages are not from {split} residents: {bad_res[:5]}")
    man = load_manifest(splits_dir, split)
    prev_ids = man["versions"][-1]["ids"] if man["versions"] else []
    dup = [r["id"] for r in recs if r["id"] in used_ids or r["id"] in set(prev_ids)]
    if dup:
        raise ValueError(f"{len(dup)} messages are already gold or already added: {dup[:5]}")
    if not recs:
        raise ValueError("No annotated messages in the sheet (gold_spans is blank everywhere)")
    for r in recs:
        r["source"] = f"{split}_addition"
        r["match"] = "id"
        if context_by_id is not None:
            r["context"] = context_by_id.get(r["id"])
    d = _dir(splits_dir)
    d.mkdir(parents=True, exist_ok=True)
    add_path = d / f"{split}_additions.jsonl"
    existing = read_jsonl(add_path) if add_path.exists() else []
    write_jsonl(existing + recs, add_path)
    ids = prev_ids + [r["id"] for r in recs]
    version = (man["versions"][-1]["version"] if man["versions"] else 1) + 1
    man["versions"].append({"version": version, "ids": ids, "sha256": _hash(ids), "added": len(recs),
                            "skipped_unannotated": st["skipped_unannotated"], "source": str(sheet),
                            "created_utc": datetime.now(timezone.utc).isoformat()})
    (d / f"{split}_manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")
    spans = sum(len(r["spans"]) for r in recs)
    return {"split": split, "version": version, "added_messages": len(recs), "added_spans": spans,
            "total_added": len(ids), "skipped_unannotated": st["skipped_unannotated"]}
