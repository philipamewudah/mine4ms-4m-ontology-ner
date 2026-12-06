"""Retriever: narrows each candidate term to a short list of concepts before the mapper agent sees it.

Sources: the seed taxonomy (SEED:<class>), concepts added in earlier ontology versions
(M4M:<number>), and UMLS (UMLS:<CUI>) filtered to the semantic types allowed for the term's M.
"""
from __future__ import annotations

from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd

from .normalize import canonical, expanded, norm


CONCEPT_COLUMNS = ["concept_id", "label", "type", "top_type", "domains", "parent", "placement", "status",
                   "umls_cui", "codes", "exact_synonyms", "hidden_labels", "related_synonyms", "definition",
                   "definition_source", "source_iri", "version_added", "provenance", "evidence_spans"]


def _split(v) -> set[str]:
    return {x for x in str(v or "").split("|") if x}


def load_local_concepts(seed_owl: str | Path, seed_lexicon: str | Path | None = None,
                        previous_concepts: str | Path | None = None) -> list[dict]:
    """Concepts already in the ontology: the previous version's inventory if given, otherwise the
    seed taxonomy (all classes from the OWL file, with the converted seed lexicon's terms as
    synonyms)."""
    if previous_concepts:
        pc = pd.read_csv(previous_concepts, dtype=str, keep_default_na=False)
        miss = set(CONCEPT_COLUMNS) - set(pc.columns)
        if miss:
            raise SystemExit(f"{previous_concepts} lacks columns {sorted(miss)}; it was built by an older version "
                             "of the package. Start a new ontology folder from the seed taxonomy.")
        out = []
        for r in pc.to_dict("records"):
            out.append({"concept_id": r["concept_id"], "label": r["label"], "type": r["type"],
                        "domains": _split(r["domains"]), "parent": r["parent"], "source": r["status"],
                        "umls_cui": r["umls_cui"],
                        "synonyms": {norm(x) for x in _split(r["exact_synonyms"]) | _split(r["hidden_labels"])
                                     | _split(r["related_synonyms"])} | {norm(r["label"])}})
        return out
    from .seed import load_seed
    seed = load_seed(seed_owl)
    by_frag = {c["source_iri"].split("#")[-1].split("/")[-1]: c for c in seed.values()}
    for c in seed.values():
        c.update(type="", parent=c["seed_parent"], source="seed", umls_cui="", synonyms={norm(c["label"])})
    if seed_lexicon and Path(seed_lexicon).exists():
        df = pd.read_csv(seed_lexicon, dtype=str, keep_default_na=False)
        if "concept" in df.columns:
            for r in df.itertuples(index=False):
                c = by_frag.get(r.concept)
                if c is not None:
                    c["synonyms"].add(norm(r.term))
    return list(seed.values())


def _score(q: str, syn: str) -> float:
    if q == syn:
        return 1.0
    qt, st = set(q.split()), set(syn.split())
    contain = 0.85 if st and st <= qt else (0.75 if qt and qt <= st else 0.0)
    return max(contain, SequenceMatcher(None, q, syn).ratio())


class Retriever:
    def __init__(self, concepts: list[dict], umls=None, m_types: dict[str, list[str]] | None = None,
                 top_k_local: int = 5, top_k_umls: int = 8, min_local_score: float = 0.6):
        self.concepts = concepts
        self.keyed = [(c, {canonical(s) for s in c["synonyms"]} | {canonical(c["label"])}) for c in concepts]
        self.umls, self.m_types = umls, {m: set(v) for m, v in (m_types or {}).items()}
        self.k_local, self.k_umls, self.min_local = top_k_local, top_k_umls, min_local_score

    def local(self, term: str, m: str) -> list[dict]:
        q = canonical(term)
        scored = []
        for c, keys in self.keyed:
            s = max(_score(q, k) for k in keys)
            if s >= self.min_local:
                scored.append((s + (0.05 if m in c["domains"] else 0.0), c))
        scored.sort(key=lambda x: (-x[0], x[1]["concept_id"]))
        return [{"id": c["concept_id"], "label": c["label"], "source": c["source"],
                 "m_domain": "|".join(sorted(c["domains"])), "type": c.get("type", ""),
                 "synonyms": sorted(c["synonyms"])[:6], "score": round(min(s, 1.0), 3),
                 "lexical": round(min(s, 1.0), 3), "umls_cui": c.get("umls_cui", "")} for s, c in scored[: self.k_local]]

    def umls_hits(self, term: str, m: str) -> list[dict]:
        if not self.umls:
            return []
        hits = self.umls.search(expanded(term), self.m_types.get(m), self.k_umls)
        return [{"id": f"UMLS:{h['cui']}", "label": h["pref"], "source": "umls", "m_domain": m,
                 "semantic_types": h["tuis"], "codes": h["codes"], "score": h["score"], "lexical": h["lexical"]}
                for h in hits]

    def retrieve(self, term: str, m: str) -> list[dict]:
        return self.local(term, m) + self.umls_hits(term, m)
