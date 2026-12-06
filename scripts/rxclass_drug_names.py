"""Pull drug names for the taxonomy's Medication classes from RxNorm's public RxClass API.

Run on a machine with internet access (no UMLS license needed):

    python scripts/rxclass_drug_names.py --out data/lexicon/rxnorm_drugs.csv [--no-brands]

Each taxonomy drug class is mapped to ATC classes; the members (RxNorm ingredients, tty=IN) and,
optionally, their brand names (tty=BN) become Medication terms with full provenance. The ATC
mapping below is an approximation for "anticholinergics", which has no single ATC class: it uses
belladonna alkaloids, anticholinergic antiparkinson agents and urinary antispasmodics.
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.parse
import urllib.request

import pandas as pd

API = "https://rxnav.nlm.nih.gov/REST"
CLASS_MAP = {   # taxonomy concept -> ATC classes
    "benzodiazepines": ["N05BA", "N05CD", "N03AE"],
    "opiods": ["N02A"],
    "antipsychotics": ["N05AA", "N05AB", "N05AC", "N05AD", "N05AE", "N05AF", "N05AG", "N05AH",
                       "N05AL", "N05AX"],                     # N05A without N05AN (lithium)
    "antidepressants": ["N06A"],
    "anticholinergics": ["A03B", "N04A", "G04BD"],
    "antiinflamators": ["M01A"],
}


def _get(url: str, retries: int = 3) -> dict:
    for i in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                return json.loads(r.read().decode())
        except Exception:                       # noqa: BLE001 - retry any network error
            if i == retries - 1:
                raise
            time.sleep(2 ** i)
    return {}


def parse_members(payload: dict) -> list[dict]:
    members = ((payload or {}).get("drugMemberGroup") or {}).get("drugMember") or []
    out = []
    for m in members:
        c = m.get("minConcept") or {}
        if c.get("name"):
            out.append({"rxcui": c.get("rxcui"), "name": c["name"], "tty": c.get("tty", "IN")})
    return out


def parse_brands(payload: dict) -> list[dict]:
    groups = ((payload or {}).get("relatedGroup") or {}).get("conceptGroup") or []
    out = []
    for g in groups:
        for c in g.get("conceptProperties") or []:
            if c.get("name"):
                out.append({"rxcui": c.get("rxcui"), "name": c["name"], "tty": "BN"})
    return out


def collect(brands: bool = True, pause: float = 0.1) -> pd.DataFrame:
    rows, seen_brand = [], set()
    for concept, atcs in CLASS_MAP.items():
        for atc in atcs:
            q = urllib.parse.urlencode({"classId": atc, "relaSource": "ATC", "ttys": "IN"})
            for d in parse_members(_get(f"{API}/rxclass/classMembers.json?{q}")):
                rows.append({"term": d["name"].lower(), "m_domain": "medication", "concept": concept,
                             "parent": "M2_medication", "source": f"rxclass_atc:{atc}", "rxcui": d["rxcui"],
                             "tty": "IN"})
                if brands and d["rxcui"] not in seen_brand:
                    seen_brand.add(d["rxcui"])
                    for b in parse_brands(_get(f"{API}/rxcui/{d['rxcui']}/related.json?tty=BN")):
                        rows.append({"term": b["name"].lower(), "m_domain": "medication", "concept": concept,
                                     "parent": "M2_medication", "source": f"rxclass_atc:{atc}:brand_of:{d['name'].lower()}",
                                     "rxcui": b["rxcui"], "tty": "BN"})
                    time.sleep(pause)
            time.sleep(pause)
    df = pd.DataFrame(rows)
    df = df[df["term"].str.len() >= 4].drop_duplicates(["term"], keep="first")
    return df.sort_values(["concept", "tty", "term"]).reset_index(drop=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/lexicon/rxnorm_drugs.csv")
    ap.add_argument("--no-brands", action="store_true")
    a = ap.parse_args()
    df = collect(brands=not a.no_brands)
    df.to_csv(a.out, index=False)
    print(df.groupby(["concept", "tty"]).size().to_string())
    print(f"wrote {len(df)} terms to {a.out}")
