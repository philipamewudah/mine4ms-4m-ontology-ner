"""Term normalization and clustering of near-equivalent surface forms (variants kept as synonyms)."""
from __future__ import annotations

import re
from difflib import SequenceMatcher

# Common care-team abbreviations, expanded for retrieval only (the original form stays a synonym).
# Deliberately leaves ambiguous ones (pt, ot, ms) alone.
ABBREVIATIONS = {
    "w/c": "wheelchair", "wc": "wheelchair", "rw": "rolling walker", "fww": "front wheeled walker",
    "amb": "ambulate", "ambulating": "ambulate", "ambulates": "ambulate", "fx": "fracture",
    "hx": "history", "bp": "blood pressure", "prn": "as needed", "po": "by mouth", "sob": "shortness of breath",
    "loc": "level of consciousness", "ams": "altered mental status", "uti": "urinary tract infection",
    "dnr": "do not resuscitate", "dni": "do not intubate", "poa": "power of attorney", "dpoa": "power of attorney",
    "polst": "physician orders for life sustaining treatment", "adl": "activities of daily living",
    "adls": "activities of daily living", "rom": "range of motion", "wbat": "weight bearing as tolerated",
    "nwb": "non weight bearing", "sba": "stand by assist", "cga": "contact guard assist",
    "min a": "minimal assist", "max a": "maximal assist", "mod a": "moderate assist",
    "abx": "antibiotic", "abt": "antibiotic", "meds": "medications", "med": "medication",
    "psych": "psychiatric", "w/": "with", "b/c": "because",
}
_PUNCT = re.compile(r"[^\w\s/\-]")


def norm(t: str) -> str:
    """Same normalization as the loop's concept matching (lower case, punctuation removed)."""
    return re.sub(r"\s+", " ", _PUNCT.sub(" ", str(t).lower())).strip()


def singular(word: str) -> str:
    if len(word) < 4 or not word.isalpha():
        return word
    if word.endswith("ies"):
        return word[:-3] + "y"
    if word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def canonical(t: str) -> str:
    """Key for clustering: normalized, abbreviations expanded, hyphens spaced, last word singular."""
    t = norm(t).replace("-", " ")
    for ab in sorted(ABBREVIATIONS, key=len, reverse=True):
        t = re.sub(rf"(?<![\w/]){re.escape(ab)}(?![\w/])", ABBREVIATIONS[ab], t)
    words = re.sub(r"\s+", " ", t).strip().split(" ")
    if words and words[-1]:
        words[-1] = singular(words[-1])
    return " ".join(w for w in words if w)


def expanded(t: str) -> str:
    """Retrieval query: abbreviations expanded, original word order kept."""
    return canonical(t)


def similar(a: str, b: str, threshold: float) -> bool:
    if min(len(a), len(b)) < 6:
        return a == b
    return SequenceMatcher(None, a, b).ratio() >= threshold


def cluster_terms(rows: list[dict], threshold: float = 0.92) -> list[dict]:
    """Group candidate rows of the same M whose canonical forms are equal or nearly equal.
    Each cluster's representative is its most frequent term; all members become synonyms."""
    by_m: dict[str, list[dict]] = {}
    for r in rows:
        by_m.setdefault(r["m_domain"], []).append(r)
    clusters = []
    for m, rs in by_m.items():
        rs = sorted(rs, key=lambda r: (-int(r.get("freq") or 0), r["term"]))
        groups: list[dict] = []
        for r in rs:
            key = canonical(r["term"])
            for g in groups:
                if g["key"] == key or similar(g["key"], key, threshold):
                    g["members"].append(r)
                    break
            else:
                groups.append({"key": key, "m_domain": m, "members": [r]})
        for g in groups:
            rep = g["members"][0]
            clusters.append({"cluster_id": f"{m}:{len(clusters):05d}", "term": rep["term"], "key": g["key"],
                             "m_domain": m, "freq": sum(int(x.get("freq") or 0) for x in g["members"]),
                             "variants": [x["term"] for x in g["members"]],
                             "mean_confidence": max(float(x.get("mean_confidence") or 0) for x in g["members"]),
                             "examples": [e for x in g["members"] for e in (x.get("example_1"), x.get("example_2"),
                                          x.get("example_3")) if e][:3]})
    return clusters


# Dose, strength, route, frequency, form and order words around a drug name. A medication term
# whose remainder after removing them is shorter is a *mention* of the remainder (term map only).
_MED_CONTEXT = re.compile(
    r"\b(\d+(\.\d+)?\s*(mg|mcg|g|ml|units?|unt|iu|meq|%|mg/ml|mg/hr|hr)?|x\s*\d+\s*(days?|d|weeks?)?|"
    r"p\s*o|po|by mouth|ds|iv|ivpb|im|sq|sc|subq|subcut|sl|pr|top|topical|inh|neb|nebs|nebulizer|nebulizers|patch|"
    r"prn|as needed|bid|tid|qid|qd|qhs|hs|qam|qpm|q\s*\d+\s*h(rs?)?|daily|nightly|weekly|twice|once|"
    r"tab|tabs|tablet|tablets|cap|caps|capsule|capsules|cream|ointment|gel|injection|inj|solution|susp|"
    r"suspension|syrup|drops|spray|er|xr|sr|dr|ec|course|dose|doses|dosing|regimen|order|orders|"
    r"started|start|stop|stopped|dc|d/c|increased|decreased|held|hold|given|treatment|tx|therapy|administration|administered)\b", re.I)


def strip_medication_context(term: str) -> str:
    """Canonical remainder of a medication term without dose/route/frequency/order words; '' if
    nothing is left."""
    t = norm(term).replace("-", " ")
    t = _MED_CONTEXT.sub(" ", t)
    t = re.sub(r"[/()+,]", " ", t)
    return canonical(re.sub(r"\s+", " ", t).strip()) if t.strip() else ""
