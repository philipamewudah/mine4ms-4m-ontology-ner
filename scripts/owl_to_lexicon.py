"""Convert the expert 4M taxonomy (OWL/RDF-XML) into the seed lexicon CSV used by Stage A.

    python scripts/owl_to_lexicon.py 4m_taxonomy_fixed.owl data/lexicon/seed_4m_lexicon.csv

Each class is traced up to its root (M1_what_matters, M2_medication, M3_mentation, M4_mobility).
Terms come from the class name:
  * underscores -> spaces, lower-cased
  * parenthesised items become synonyms: Walking_(ambulate,_gait) -> walking, ambulate, gait
    (pure descriptors such as "(stages)" and "(types)" are dropped)
  * slash variants: Fear_of_falls/falling -> fear of falls, fear of falling
  * hyphenated terms also get spaced and joined forms: sun-downing -> sun downing, sundowning
  * singular form of a plural last word: Falls -> fall; benzodiazepines -> benzodiazepine
A term listed under two Ms is kept once per M; Stage A masks it but gives it no span-domain label.
Roots and the generic nodes in EXCLUDE are not used as terms (listed in the report).
"""
from __future__ import annotations

import html
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOTS = {"M1_what_matters": "what_matters", "M2_medication": "medication",
         "M3_mentation": "mentation", "M4_mobility": "mobility"}
# Category nodes too generic to mask as 4M phrases. Edit as the experts decide.
EXCLUDE = {"condition", "treatment", "therapy", "high_risk", "low_risk"}
DESCRIPTORS = {"stages", "types"}
TYPO_FIXES = {"dis-order": "disorder", "opiods": "opioids", "antiinflamators": "anti-inflammatories"}


def parse_owl(path: str | Path) -> dict[str, str | None]:
    s = Path(path).read_text(encoding="utf-8")
    parent: dict[str, str | None] = {}
    for name, body in re.findall(r'<rdf:Description rdf:about="[^"]*#([^"]+)">(.*?)</rdf:Description>', s, re.S):
        ps = re.findall(r'subClassOf rdf:resource="[^"]*#([^"]+)"', body)
        if len(ps) > 1:
            raise ValueError(f"{name} has several parents; the converter expects a tree")
        parent[name] = ps[0] if ps else None
        for p in ps:
            parent.setdefault(p, None)
    return parent


def root_of(c: str, parent: dict) -> tuple[str, int]:
    depth, seen = 0, set()
    while parent.get(c):
        if c in seen:
            raise ValueError(f"cycle at {c}")
        seen.add(c)
        c = parent[c]
        depth += 1
    return c, depth


def clean(t: str) -> str:
    t = html.unescape(t).replace("_", " ").strip().lower()
    for bad, good in TYPO_FIXES.items():
        t = t.replace(bad, good)
    return re.sub(r"\s+", " ", t).strip(" ,")


def terms_for(name: str) -> list[tuple[str, str]]:
    raw = html.unescape(name)
    out: list[tuple[str, str]] = []
    m = re.match(r"^(.*?)_?\((.*)\)$", raw)
    main, paren = (m.group(1), m.group(2)) if m else (raw, "")
    parts = main.split("/")
    base = clean(parts[0])
    out.append((base, "class_label"))
    for alt in parts[1:]:
        alt_c = clean(alt)
        if " " in alt_c or " " not in base:
            out.append((alt_c, "slash_variant"))
        else:
            out.append((base.rsplit(" ", 1)[0] + " " + alt_c, "slash_variant"))
    for syn in paren.split(","):
        syn_c = clean(syn)
        if syn_c and syn_c not in DESCRIPTORS:
            out.append((syn_c, "parenthetical_synonym"))
    extra = []
    for t, src in out:
        if "-" in t:
            extra.append((t.replace("-", " "), "hyphen_variant"))
            if t.count("-") == 1 and " " not in t:
                extra.append((t.replace("-", ""), "hyphen_variant"))
    for t, src in list(out) + list(extra):
        head, _, last = t.rpartition(" ")
        if len(last) < 4 or not last.isalpha():
            continue
        if last.endswith("ies"):
            alt = last[:-3] + "y"
        elif last.endswith("s") and not last.endswith(("ss", "us", "is")):
            alt = last[:-1]
        else:
            continue          # singular forms only; naive plurals of verbs/adjectives are junk
        extra.append(((head + " " + alt).strip(), "number_variant"))
    seen, final = set(), []
    for t, src in out + extra:
        if len(t) >= 3 and t not in seen:
            seen.add(t)
            final.append((t, src))
    return final


def convert(owl: str | Path, out_csv: str | Path) -> dict:
    parent = parse_owl(owl)
    rows, excluded = [], []
    for c in sorted(parent):
        root, depth = root_of(c, parent)
        if root not in ROOTS:
            raise ValueError(f"{c} does not trace to a 4M root (got {root})")
        if c in ROOTS or c in EXCLUDE:
            excluded.append(c)
            continue
        for term, src in terms_for(c):
            rows.append({"term": term, "m_domain": ROOTS[root], "concept": c, "parent": parent[c],
                         "depth": depth, "source": src})
    df = pd.DataFrame(rows).drop_duplicates(["term", "m_domain"])
    per_term = df.groupby("term")["m_domain"].nunique()
    df["ambiguous"] = df["term"].map(per_term) > 1
    df["version"] = "seed_v1"
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    df.sort_values(["m_domain", "term"]).to_csv(out_csv, index=False)
    amb = defaultdict(list)
    for t, m in df[df["ambiguous"]][["term", "m_domain"]].itertuples(index=False):
        amb[t].append(m)
    return {"classes": len(parent), "excluded": excluded, "terms": int(df["term"].nunique()),
            "rows": len(df), "terms_by_m": df.groupby("m_domain")["term"].nunique().to_dict(),
            "rows_by_source": df["source"].value_counts().to_dict(),
            "ambiguous_terms": {t: sorted(ms) for t, ms in sorted(amb.items())}}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    print(json.dumps(convert(sys.argv[1], sys.argv[2]), indent=2))
