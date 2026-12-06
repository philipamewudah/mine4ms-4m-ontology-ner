"""Figure 3, right column: OWL 2 encoding with alignment.

TBox (the ontology release): type backbone with disjoint top types; the 4M domains as
individuals of FourMDomain with defined view classes (MobilityConcept = Concept4M and inDomain
value Mobility); every concept with its label, definition, synonyms (exact, related, hidden),
is-a parent, inDomain restrictions, relation restrictions (rel some Y, with source and confidence
as axiom annotations) and SKOS mappings to UMLS, SNOMED CT, RxNorm, LOINC and MeSH.

ABox (evidence, kept local, never released): one EvidenceRecord per mapped span, linked to its
concept, message, resident, time, author role and assertion status.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from .backbone import DOMAIN_VIEW, DOMAINS, META_TYPE_HELP, META_TYPES, RELATIONS, TOP_TYPES, TYPES
from .taxonomy import TYPE_PREFIX

CODE_IRI = {"SNOMEDCT_US": "http://snomed.info/id/", "RXNORM": "http://purl.bioontology.org/ontology/RXNORM/",
            "LNC": "http://loinc.org/rdf/", "MSH": "http://id.nlm.nih.gov/mesh/"}
ASSERTIONS = ("affirmed", "negated", "uncertain", "hypothetical", "other_person")


def _ns(base: str) -> str:
    return base if base.endswith(("#", "/")) else base + "#"


def concept_iri(base: str, cid: str) -> str:
    if cid.startswith(TYPE_PREFIX):
        return _ns(base) + cid[len(TYPE_PREFIX):]
    return _ns(base) + cid.replace(":", "_")


def build_tbox(concepts: dict, relations: list[dict], version: str, cfg_ont):
    import rdflib
    from rdflib import BNode, Literal, URIRef
    from rdflib.collection import Collection
    from rdflib.namespace import DCTERMS, OWL, RDF, RDFS, SKOS, XSD
    base = cfg_ont.base_iri
    M = rdflib.Namespace(_ns(base))
    OBO = rdflib.Namespace("http://www.geneontology.org/formats/oboInOwl#")
    g = rdflib.Graph()
    g.bind("m4m", M); g.bind("owl", OWL); g.bind("skos", SKOS); g.bind("oboInOwl", OBO); g.bind("dcterms", DCTERMS)
    onto = URIRef(_ns(base).rstrip("#/"))
    meta = cfg_ont.metadata
    g.add((onto, RDF.type, OWL.Ontology))
    g.add((onto, OWL.versionIRI, URIRef(f"{onto}/{version}")))
    g.add((onto, OWL.versionInfo, Literal(version)))
    for prop, key in ((DCTERMS.title, "title"), (DCTERMS.description, "description"), (DCTERMS.license, "license"),
                      (DCTERMS.creator, "creator")):
        if meta.get(key):
            val = meta[key]
            g.add((onto, prop, URIRef(val) if key == "license" and str(val).startswith("http") else Literal(val)))
    # annotation properties (declared so the ontology stays in OWL 2 DL)
    ann = {"conceptStatus": "concept status", "placement": "placement", "provenance": "provenance",
           "versionAdded": "version added", "umlsCui": "UMLS CUI", "sourceIri": "seed taxonomy IRI",
           "definitionSource": "definition source", "confidence": "confidence", "source": "source",
           "metaType": "meta-type"}
    for p, lab in ann.items():
        g.add((M[p], RDF.type, OWL.AnnotationProperty)); g.add((M[p], RDFS.label, Literal(lab)))
    for p in (SKOS.definition, SKOS.exactMatch, SKOS.closeMatch, SKOS.hiddenLabel, OBO.hasExactSynonym,
              OBO.hasRelatedSynonym, RDFS.label, DCTERMS.title, DCTERMS.description, DCTERMS.license,
              DCTERMS.creator):
        g.add((p, RDF.type, OWL.AnnotationProperty))

    def union(types):
        u = BNode()
        lst = BNode()
        Collection(g, lst, [M[t] for t in sorted(types)])
        g.add((u, RDF.type, OWL.Class)); g.add((u, OWL.unionOf, lst))
        return u

    # backbone
    for t, (lab, parent) in TYPES.items():
        g.add((M[t], RDF.type, OWL.Class)); g.add((M[t], RDFS.label, Literal(lab, lang="en")))
        if parent:
            g.add((M[t], RDFS.subClassOf, M[parent]))
        meta_name = next((m for m, tt in META_TYPES.items() if tt == t), None)
        if meta_name:
            g.add((M[t], SKOS.definition, Literal(META_TYPE_HELP[meta_name].capitalize() + ".", lang="en")))
    g.add((M["Concept4M"], SKOS.definition, Literal("A concept relevant to the Age-Friendly 4Ms in the care of an "
                                                     "older adult.", lang="en")))
    dis = BNode()
    lst = BNode()
    Collection(g, lst, [M[t] for t in TOP_TYPES])
    g.add((dis, RDF.type, OWL.AllDisjointClasses)); g.add((dis, OWL.members, lst))
    # 4M domains and their defined view classes
    g.add((M.FourMDomain, RDF.type, OWL.Class)); g.add((M.FourMDomain, RDFS.label, Literal("4M domain", lang="en")))
    g.add((M.FourMDomain, OWL.disjointWith, M.Concept4M))
    g.add((M.inDomain, RDF.type, OWL.ObjectProperty)); g.add((M.inDomain, RDFS.label, Literal("in domain", lang="en")))
    g.add((M.inDomain, RDFS.domain, M.Concept4M)); g.add((M.inDomain, RDFS.range, M.FourMDomain))
    inds = []
    for m, (ind, lab) in DOMAINS.items():
        g.add((M[ind], RDF.type, OWL.NamedIndividual)); g.add((M[ind], RDF.type, M.FourMDomain))
        g.add((M[ind], RDFS.label, Literal(lab, lang="en")))
        inds.append(M[ind])
        view = M[DOMAIN_VIEW[m]]
        g.add((view, RDF.type, OWL.Class)); g.add((view, RDFS.label, Literal(f"{lab} concept", lang="en")))
        g.add((view, SKOS.definition, Literal(f"A 4M concept in the {lab} domain (defined; filled by the reasoner).",
                                              lang="en")))
        r, inter, lst = BNode(), BNode(), BNode()
        g.add((r, RDF.type, OWL.Restriction)); g.add((r, OWL.onProperty, M.inDomain)); g.add((r, OWL.hasValue, M[ind]))
        Collection(g, lst, [M.Concept4M, r])
        g.add((inter, RDF.type, OWL.Class)); g.add((inter, OWL.intersectionOf, lst))
        g.add((view, OWL.equivalentClass, inter))
    diff, lst = BNode(), BNode()
    Collection(g, lst, inds)
    g.add((diff, RDF.type, OWL.AllDifferent)); g.add((diff, OWL.distinctMembers, lst))
    # relations
    for rel, (lab, subj, obj, definition) in RELATIONS.items():
        g.add((M[rel], RDF.type, OWL.ObjectProperty)); g.add((M[rel], RDFS.label, Literal(lab, lang="en")))
        g.add((M[rel], SKOS.definition, Literal(definition, lang="en")))
        g.add((M[rel], RDFS.domain, union(subj))); g.add((M[rel], RDFS.range, union(obj)))
    # concepts
    for cid, c in concepts.items():
        u = URIRef(concept_iri(base, cid))
        g.add((u, RDF.type, OWL.Class)); g.add((u, RDFS.label, Literal(c["label"], lang="en")))
        if c["parent"]:
            g.add((u, RDFS.subClassOf, URIRef(concept_iri(base, c["parent"]))))
        for m in sorted(c["domains"]):
            r = BNode()
            g.add((r, RDF.type, OWL.Restriction)); g.add((r, OWL.onProperty, M.inDomain))
            g.add((r, OWL.hasValue, M[DOMAINS[m][0]])); g.add((u, RDFS.subClassOf, r))
        if c.get("definition"):
            g.add((u, SKOS.definition, Literal(c["definition"], lang="en")))
            g.add((u, M.definitionSource, Literal(c["definition_source"])))
        for s in sorted(c["exact"]):
            g.add((u, OBO.hasExactSynonym, Literal(s)))
        for s in sorted(c["related"]):
            g.add((u, OBO.hasRelatedSynonym, Literal(s)))
        for s in sorted(c["hidden"]):
            g.add((u, SKOS.hiddenLabel, Literal(s)))
        if c.get("umls_cui"):
            g.add((u, M.umlsCui, Literal(c["umls_cui"])))
            g.add((u, SKOS.exactMatch, URIRef(f"https://identifiers.org/umls:{c['umls_cui']}")))
            for sab, code in (c.get("codes") or {}).items():
                if sab in CODE_IRI and code:
                    g.add((u, SKOS.exactMatch, URIRef(CODE_IRI[sab] + str(code))))
        for p, k in (("conceptStatus", "status"), ("placement", "placement"), ("provenance", "provenance"),
                     ("versionAdded", "version_added"), ("sourceIri", "source_iri")):
            if c.get(k):
                g.add((u, M[p], Literal(c[k])))
    for r in relations:
        s, o = URIRef(concept_iri(base, r["subject"])), URIRef(concept_iri(base, r["object"]))
        rest = BNode()
        g.add((rest, RDF.type, OWL.Restriction)); g.add((rest, OWL.onProperty, M[r["predicate"]]))
        g.add((rest, OWL.someValuesFrom, o)); g.add((s, RDFS.subClassOf, rest))
        ax = BNode()
        g.add((ax, RDF.type, OWL.Axiom)); g.add((ax, OWL.annotatedSource, s))
        g.add((ax, OWL.annotatedProperty, RDFS.subClassOf)); g.add((ax, OWL.annotatedTarget, rest))
        g.add((ax, M.source, Literal(r.get("source", ""))))
        if str(r.get("confidence", "")) not in ("", "nan"):
            g.add((ax, M.confidence, Literal(float(r["confidence"]), datatype=XSD.decimal)))
    return g


def build_abox(evidence_rows: list[dict], cfg_ont):
    import rdflib
    from rdflib import Literal, URIRef
    from rdflib.namespace import OWL, RDF, RDFS, XSD
    base = cfg_ont.base_iri
    M = rdflib.Namespace(_ns(base))
    g = rdflib.Graph()
    g.bind("m4m", M)
    for cls, lab in (("EvidenceRecord", "evidence record"), ("OlderAdult", "older adult"), ("Message", "message"),
                     ("AssertionStatus", "assertion status")):
        g.add((M[cls], RDF.type, OWL.Class)); g.add((M[cls], RDFS.label, Literal(lab, lang="en")))
    for a in ASSERTIONS:
        g.add((M[a], RDF.type, M.AssertionStatus)); g.add((M[a], RDFS.label, Literal(a.replace("_", " "))))
    for p in ("mentionsConcept", "aboutResident", "fromMessage", "hasAssertionStatus"):
        g.add((M[p], RDF.type, OWL.ObjectProperty))
    for p in ("spanText", "recordedAt", "facility", "authorRole", "confidence"):
        g.add((M[p], RDF.type, OWL.DatatypeProperty))
    h = lambda s: hashlib.sha1(str(s).encode("utf-8")).hexdigest()[:12]
    for e in evidence_rows:
        ev = M["ev_" + h(f"{e['message_id']}|{e['start']}|{e['end']}|{e['concept_id']}")]
        g.add((ev, RDF.type, M.EvidenceRecord))
        g.add((ev, M.mentionsConcept, URIRef(concept_iri(base, e["concept_id"]))))
        msg = M["msg_" + h(e["message_id"])]
        g.add((msg, RDF.type, M.Message)); g.add((ev, M.fromMessage, msg))
        if e.get("resident_id"):
            res = M["res_" + h(e["resident_id"])]
            g.add((res, RDF.type, M.OlderAdult)); g.add((ev, M.aboutResident, res))
        g.add((ev, M.spanText, Literal(e["text"])))
        g.add((ev, M.hasAssertionStatus, M[e.get("assertion") or "affirmed"]
               if (e.get("assertion") or "affirmed") in ASSERTIONS else M.affirmed))
        if e.get("timestamp"):
            g.add((ev, M.recordedAt, Literal(str(e["timestamp"]))))
        if e.get("nursing_home"):
            g.add((ev, M.facility, Literal(str(e["nursing_home"]))))
        if e.get("author_role"):
            g.add((ev, M.authorRole, Literal(str(e["author_role"]))))
        if e.get("confidence") is not None:
            g.add((ev, M.confidence, Literal(float(e["confidence"]), datatype=XSD.decimal)))
    return g


def write(g, path_owl: Path, path_ttl: Path | None = None):
    g.serialize(destination=str(path_owl), format="xml")
    if path_ttl:
        g.serialize(destination=str(path_ttl), format="turtle")
