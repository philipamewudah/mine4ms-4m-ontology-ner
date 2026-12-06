"""Resident-grouped, M-stratified splits with a locked test set, plus test-overlap removal."""
from __future__ import annotations

import hashlib
import json
import logging
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from .. import LABELS

log = logging.getLogger(__name__)


def stratum(record: dict, label_counts: Counter) -> str:
    present = {s["label"] for s in record["spans"]}
    if not present:
        return "none"
    return min(present, key=lambda m: label_counts[m])   # rarest M present


def _group(record: dict) -> str:
    return record.get("resident_id") or f"msg::{record['id']}"


def _fold_score(records: list[dict], test_idx: list[int], frac: float, totals: Counter) -> float:
    """How far a candidate held-out fold is from the target: message share plus span share per M,
    with a penalty for folds made of fewer than 3 residents."""
    held = [records[i] for i in test_idx]
    score = abs(len(held) / len(records) - frac)
    c = Counter(sp["label"] for r in held for sp in r["spans"])
    for m, tot in totals.items():
        score += abs(c.get(m, 0) / tot - frac)
    n_groups = len({_group(r) for r in held})
    return score + (1.0 if n_groups < 3 else 0.0)


def _fold(records: list[dict], test_frac: float, seed: int, tries: int = 25) -> tuple[list[int], list[int]]:
    """Resident-grouped held-out fold. Residents can differ a lot in size, so the first fold of a
    single StratifiedGroupKFold run can be lopsided (e.g. one large resident). All folds from
    `tries` shuffles are scored on message share and per-M span share, and the closest is kept.
    Deterministic for a given seed."""
    counts = Counter(s["label"] for r in records for s in r["spans"])
    y = [stratum(r, counts) for r in records]
    groups = [_group(r) for r in records]
    n_splits = max(2, int(round(1 / test_frac)))
    n_groups = len(set(groups))
    if n_groups < n_splits:
        raise ValueError(f"Only {n_groups} groups; cannot make {n_splits} folds")
    best, best_score = None, float("inf")
    for t in range(tries):
        skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed * 1000 + t)
        for tr, te in skf.split(np.zeros(len(records)), y, groups):
            sc = _fold_score(records, list(te), test_frac, counts)
            if sc < best_score - 1e-12:
                best, best_score = (list(tr), list(te)), sc
    return best


def make_splits(records: list[dict], test_size: float, dev_size: float, seed: int,
                unmatched_policy: str = "train_only") -> dict:
    """unmatched_policy for messages with no resident ID:
    train_only - kept out of dev and test (test stays strictly resident-grouped; the default);
    own_group  - each such message is its own group and can land in any split."""
    if unmatched_policy not in {"train_only", "own_group"}:
        raise ValueError("splits.unmatched_policy must be 'train_only' or 'own_group'")
    no_res = [r for r in records if not r.get("resident_id")]
    pool = records
    if no_res:
        if unmatched_policy == "train_only":
            log.warning("%d gold messages have no resident ID; they go to train only", len(no_res))
            pool = [r for r in records if r.get("resident_id")]
        else:
            log.warning("%d gold messages have no resident ID; each is its own group", len(no_res))
    rest_idx, test_idx = _fold(pool, test_size, seed)
    rest = [pool[i] for i in rest_idx]
    tr_local, dev_local = _fold(rest, dev_size, seed + 1)
    train = [rest[i]["id"] for i in tr_local]
    if unmatched_policy == "train_only":
        train += [r["id"] for r in no_res]
    split = {
        "train": sorted(train),
        "dev": sorted(rest[i]["id"] for i in dev_local),
        "test": sorted(pool[i]["id"] for i in test_idx),
        "unmatched_policy": unmatched_policy,
    }
    return split


def split_report(records: list[dict], split: dict) -> dict:
    by_id = {r["id"]: r for r in records}
    rep = {}
    for name, ids in split.items():
        if name not in {"train", "dev", "test", "dev_grow", "test_grow"}:
            continue
        rs = [by_id[i] for i in ids if i in by_id]
        c = Counter(s["label"] for r in rs for s in r["spans"])
        rep[name] = {"messages": len(rs), "residents": len({r["resident_id"] for r in rs if r.get("resident_id")}),
                     "no_resident_id": sum(1 for r in rs if not r.get("resident_id")),
                     **{f"spans_{m}": c.get(m, 0) for m in LABELS}}
    tr = {_group(by_id[i]) for i in split["train"] if i in by_id}
    te = {_group(by_id[i]) for i in split["test"] if i in by_id}
    rep["resident_overlap_train_test"] = len(tr & te)
    return rep


def save_split(split: dict, path: str | Path, seed: int, force: bool = False, note: str = "") -> dict:
    path = Path(path)
    if path.exists() and not force:
        raise FileExistsError(f"{path} exists and the test split is locked. Use --force only if you mean it.")
    digest = hashlib.sha256("\n".join(split["test"]).encode()).hexdigest()
    payload = {**split, "seed": seed, "created_utc": datetime.now(timezone.utc).isoformat(),
               "test_sha256": digest, "note": note, "locked": True}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def load_split(path: str | Path) -> dict:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    digest = hashlib.sha256("\n".join(payload["test"]).encode()).hexdigest()
    if payload.get("test_sha256") and payload["test_sha256"] != digest:
        raise ValueError(f"Test split in {path} was modified after locking (hash mismatch)")
    return payload


def import_split(path: str | Path, all_ids: set[str], records: list[dict] | None = None,
                 dev_size: float = 0.1, seed: int = 42) -> dict:
    """Import a split from the earlier paper: JSON with train/dev/test lists or CSV with id,split.
    If it has no dev list, a resident-grouped dev split is carved from its training IDs (the test
    IDs are kept exactly as imported)."""
    path = Path(path)
    if path.suffix == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        split = {k: sorted(map(str, raw[k])) for k in ("train", "dev", "test") if k in raw}
    else:
        import pandas as pd
        df = pd.read_csv(path, dtype=str)
        split = {k: sorted(df.loc[df["split"] == k, df.columns[0]]) for k in ("train", "dev", "test")}
    split.setdefault("dev", [])
    unknown = set().union(*split.values()) - all_ids
    if unknown:
        log.warning("%d ids in the imported split are not in the gold file", len(unknown))
    missing = all_ids - set().union(*split.values())
    if missing:
        log.warning("%d gold messages are not in the imported split; they are left out of all splits",
                    len(missing))
    if not split["dev"] and records is not None:
        by_id = {r["id"]: r for r in records}
        train = [by_id[i] for i in split["train"] if i in by_id]
        tr, dv = _fold(train, dev_size, seed + 1)
        split["dev"] = sorted(train[i]["id"] for i in dv)
        split["train"] = sorted(train[i]["id"] for i in tr)
        split["dev_carved_from_train"] = True
        log.info("Imported split had no dev list; carved %d dev messages from train", len(split["dev"]))
    return split


# ---------- overlap removal ----------

def norm_text(text: str) -> str:
    text = re.sub(r"\[name\]", " ", text.lower())
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text)).strip()


MIN_PROTECT_TOKENS = 3


def remove_overlap(pool: list[dict], protected: list[dict], jaccard: float = 0.9,
                   min_tokens: int = MIN_PROTECT_TOKENS) -> tuple[list[dict], dict]:
    """Drop pool texts that equal or nearly equal any protected (test) text. Test texts shorter than
    `min_tokens` words ("ok", "thank you") are not protected: they are generic, and removing every
    copy from a 30,000-message corpus would only throw away data."""
    prot_ids = {r["id"] for r in protected}
    prot_norm = {t for t in (norm_text(r["text"]) for r in protected) if len(t.split()) >= min_tokens}
    prot_sets = [set(n.split()) for n in prot_norm if n]
    by_len: dict[int, list[set]] = {}
    for s in prot_sets:
        by_len.setdefault(len(s), []).append(s)
    kept, dropped = [], Counter()
    for r in pool:
        if r["id"] in prot_ids:
            dropped["same_id"] += 1
            continue
        n = norm_text(r["text"])
        if n in prot_norm:
            dropped["exact"] += 1
            continue
        toks = set(n.split())
        near = False
        if toks and jaccard < 1.0:
            lo, hi = int(np.floor(len(toks) * jaccard)), int(np.ceil(len(toks) / jaccard))
            for L in range(lo, hi + 1):
                for s in by_len.get(L, ()):
                    inter = len(toks & s)
                    if inter and inter / len(toks | s) >= jaccard:
                        near = True
                        break
                if near:
                    break
        if near:
            dropped["near_duplicate"] += 1
            continue
        kept.append(r)
    return kept, {"kept": len(kept), **dropped}


def drop_test_context(records: list[dict], protected: list[dict], jaccard: float = 0.9,
                      min_tokens: int = MIN_PROTECT_TOKENS) -> tuple[list[dict], int]:
    """Blank the thread context (segment B) when it is a protected (test) message: the same text,
    a near-duplicate, or the tail of a longer test message (contexts are cut to the last 400
    characters). Test texts shorter than `min_tokens` words ("ok", "thank you") are ignored: they
    carry no test-specific information and would otherwise match almost every context."""
    prot = [t for t in (norm_text(r["text"]) for r in protected) if len(t.split()) >= min_tokens]
    prot_set = set(prot)
    prot_sets = [set(t.split()) for t in prot]
    out, n = [], 0
    for r in records:
        ctx = r.get("context")
        if ctx:
            c = norm_text(ctx)
            toks = set(c.split())
            hit = bool(c) and (
                c in prot_set
                or (len(c.split()) >= min_tokens and any(t.endswith(c) for t in prot))
                or (toks and any(len(toks & s) / len(toks | s) >= jaccard for s in prot_sets
                                 if abs(len(s) - len(toks)) <= len(toks) * (1 - jaccard) + 1)))
            if hit:
                r = {**r, "context": None}
                n += 1
        out.append(r)
    return out, n


def derive_split(base: dict, records: list[dict], release: float, test_share: float, seed: int) -> dict:
    """Derived split for the progressive / gold-free arms.

    A `release` share of the base training gold leaves training and joins the growing evaluation
    sets: whole residents for matched messages, individual messages for those with no resident
    ID. Releases are nested (the same seed's 0.5 release is contained in its 1.0 release), and
    each released resident goes to dev_grow or test_grow by a seeded draw with P(test) =
    test_share. The locked dev and test lists are copied unchanged.

    Keys: train (remaining gold), dev and test (locked), dev_grow = dev + released dev share,
    test_grow = test + released test share.
    """
    import random
    if not 0.0 <= release <= 1.0:
        raise ValueError("release must be between 0 and 1")
    by_id = {r["id"]: r for r in records}
    train = [by_id[i] for i in base["train"] if i in by_id]
    rng = random.Random(seed)
    groups = sorted({_group(r) for r in train})
    rng.shuffle(groups)                                    # one fixed order per seed -> nested releases
    side = {g: ("test" if random.Random(f"{seed}:{g}").random() < test_share else "dev") for g in groups}
    resident_groups = [g for g in groups if not g.startswith("msg::")]
    single = [g for g in groups if g.startswith("msg::")]
    k_res = round(release * len(resident_groups))
    k_single = round(release * len(single))
    released = set(resident_groups[:k_res]) | set(single[:k_single])
    rel_dev = sorted(r["id"] for r in train if _group(r) in released and side[_group(r)] == "dev")
    rel_test = sorted(r["id"] for r in train if _group(r) in released and side[_group(r)] == "test")
    keep = sorted(r["id"] for r in train if _group(r) not in released)
    return {"train": keep, "dev": list(base["dev"]), "test": list(base["test"]),
            "dev_grow": sorted(set(base["dev"]) | set(rel_dev)), "test_grow": sorted(set(base["test"]) | set(rel_test)),
            "released_dev": rel_dev, "released_test": rel_test, "release": release, "test_share": test_share}
