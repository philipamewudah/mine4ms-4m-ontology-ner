"""Minimal OWL 2 (RDF/XML) writer for a concept inventory version. Taxonomy induction, relations,
alignment axioms and reasoner checks come in stage 2b/2c; here every concept is an owl:Class with
its label, synonyms, 4M domain, meta-type, placement status, provenance and UMLS cross-reference."""
from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd

ROOTS = {"SEED:M1_what_matters": "What Matters", "SEED:M2_medication": "Medication",
         "SEED:M3_mentation": "Mentation", "SEED:M4_mobility": "Mobility"}


def _iri(base: str, cid: str) -> str:
    return base + cid.split(":", 1)[1] if cid.startswith("SEED:") else base + cid.replace(":", "_")


def write_owl(concepts: pd.DataFrame, path, version: str, base_iri: str) -> None:
    b = base_iri if base_iri.endswith(("#", "/")) else base_iri + "#"
    onto = b.rstrip("#/")
    out = ['<?xml version="1.0" encoding="UTF-8"?>',
           f'<rdf:RDF xmlns="{b}" xml:base="{onto}" xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" '
           'xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#" xmlns:owl="http://www.w3.org/2002/07/owl#" '
           'xmlns:skos="http://www.w3.org/2004/02/skos/core#" xmlns:dc="http://purl.org/dc/elements/1.1/" '
           f'xmlns:oboInOwl="http://www.geneontology.org/formats/oboInOwl#" xmlns:m4m="{b}">',
           f'<owl:Ontology rdf:about="{onto}"><owl:versionInfo>{escape(version)}</owl:versionInfo>'
           f'<owl:versionIRI rdf:resource="{onto}/{escape(version)}"/></owl:Ontology>']
    for p in ("mDomain", "metaType", "placement", "conceptStatus", "provenance", "versionAdded", "umlsCui"):
        out.append(f'<owl:AnnotationProperty rdf:about="{b}{p}"/>')
    for cid, label in ROOTS.items():
        out.append(f'<owl:Class rdf:about="{_iri(b, cid)}"><rdfs:label>{label}</rdfs:label></owl:Class>')
    for r in concepts.to_dict("records"):
        if r["concept_id"] in ROOTS:
            continue
        parts = [f'<owl:Class rdf:about="{_iri(b, r["concept_id"])}">',
                 f'<rdfs:label>{escape(str(r["label"]))}</rdfs:label>']
        if r.get("parent"):
            parts.append(f'<rdfs:subClassOf rdf:resource="{_iri(b, r["parent"])}"/>')
        for s in str(r.get("synonyms", "")).split("|"):
            if s and s != str(r["label"]).lower():
                parts.append(f"<oboInOwl:hasExactSynonym>{escape(s)}</oboInOwl:hasExactSynonym>")
        for prop, col in (("mDomain", "m_domain"), ("metaType", "meta_type"), ("placement", "placement"),
                          ("conceptStatus", "status"), ("provenance", "provenance"), ("versionAdded", "version_added"),
                          ("umlsCui", "umls_cui")):
            if r.get(col):
                parts.append(f"<m4m:{prop}>{escape(str(r[col]))}</m4m:{prop}>")
        if r.get("umls_cui"):
            parts.append(f'<skos:exactMatch rdf:resource="http://identifiers.org/umls:{escape(str(r["umls_cui"]))}"/>')
        parts.append("</owl:Class>")
        out.append("".join(parts))
    out.append("</rdf:RDF>")
    Path(path).write_text("\n".join(out), encoding="utf-8")
