"""The expert seed taxonomy, read from its OWL file (all classes, including intermediate nodes).

Each seed class gets a stable opaque id M4M:S<6 digits> (order of the sorted source IRIs), keeps
its source IRI, takes its label from rdfs:label or the IRI fragment, and its 4M domain from the
root it sits under. The four root classes become the 4M domains, not classes.
"""
from __future__ import annotations

from pathlib import Path

ROOT_DOMAIN = {"M1_what_matters": "what_matters", "M2_medication": "medication", "M3_mentation": "mentation",
               "M4_mobility": "mobility"}


def _label(iri: str) -> str:
    frag = iri.split("#")[-1].split("/")[-1]
    return frag.replace("_", " ").strip()


def load_seed(owl_path: str | Path) -> dict[str, dict]:
    import rdflib
    from rdflib.namespace import OWL, RDF, RDFS
    if not Path(owl_path).exists():
        raise SystemExit(f"Seed taxonomy {owl_path} not found; set ontology.seed_owl to your copy of the 4M seed taxonomy (see data/taxonomy/README.md)")
    g = rdflib.Graph()
    g.parse(str(owl_path))
    nodes = {str(s) for s in g.subjects(RDF.type, OWL.Class)} | {str(s) for s in g.subjects(RDFS.subClassOf, None)} \
        | {str(o) for o in g.objects(None, RDFS.subClassOf) if isinstance(o, rdflib.URIRef)}
    parent = {}
    for s, o in g.subject_objects(RDFS.subClassOf):
        if isinstance(o, rdflib.URIRef):
            parent.setdefault(str(s), str(o))
    frag = {n: n.split("#")[-1].split("/")[-1] for n in nodes}
    roots = {n for n in nodes if frag[n] in ROOT_DOMAIN}
    if len(roots) != 4:
        raise SystemExit(f"{owl_path}: expected the four M root classes {sorted(ROOT_DOMAIN)}, found "
                         f"{sorted(frag[r] for r in roots)}")

    def domain_of(n, seen=()):
        if n in roots:
            return ROOT_DOMAIN[frag[n]]
        p = parent.get(n)
        return domain_of(p, seen + (n,)) if p and p not in seen else None

    classes = sorted(n for n in nodes if n not in roots)
    ids = {n: f"M4M:S{i + 1:06d}" for i, n in enumerate(classes)}
    out = {}
    for n in classes:
        lab = next((str(x) for x in g.objects(rdflib.URIRef(n), RDFS.label)), None) or _label(n)
        p = parent.get(n)
        out[ids[n]] = {"concept_id": ids[n], "label": lab, "source_iri": n,
                       "seed_parent": ids.get(p, "") if p and p not in roots else "",
                       "domains": {domain_of(n)} - {None}}
    return out
