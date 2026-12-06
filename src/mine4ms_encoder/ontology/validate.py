"""Figure 3, right column: validation. HermiT (through owlready2), OBO-style checks, and the
competency questions as SPARQL queries over the ontology (and, for application-level questions,
the local evidence graph)."""
from __future__ import annotations

import logging
import re
from collections import Counter
from pathlib import Path

from .backbone import DOMAIN_VIEW
from .encode import _ns

log = logging.getLogger(__name__)


# ------------------------------------------------------------------------------------ HermiT
def run_hermit(owl_path: Path, java: str | None = None) -> dict:
    try:
        import owlready2
    except ImportError:
        return {"ran": False, "reason": "owlready2 is not installed (pip install owlready2)"}
    if java:
        owlready2.JAVA_EXE = java
    world = owlready2.World()
    try:
        # load from an open file object: a file:// URI of a Windows path ("/C:/...") is not a valid path
        with open(Path(owl_path), "rb") as fh:
            onto = world.get_ontology("http://mine4ms.local/reasoner-input.owl").load(fileobj=fh)
    except Exception as exc:                   # noqa: BLE001 - reported, and run-loop stops
        return {"ran": False, "reason": f"OWL file could not be loaded: {exc}"}
    try:
        with onto:
            owlready2.sync_reasoner_hermit(world, infer_property_values=False, debug=0)
        consistent = True
    except owlready2.OwlReadyInconsistentOntologyError:
        consistent = False
    except (FileNotFoundError, OSError, owlready2.OwlReadyJavaError) as exc:
        return {"ran": False, "reason": f"Java/HermiT could not run: {exc}. Install Java 11+ or set "
                                        "ontology.reasoner.java to java.exe"}
    unsat = [] if not consistent else sorted(str(c.iri) for c in world.inconsistent_classes()
                                             if c is not owlready2.Nothing)
    views = {}
    if consistent:
        for m, v in DOMAIN_VIEW.items():
            cls = onto.search_one(iri="*" + v)
            views[m] = len(list(cls.descendants(include_self=False))) if cls else None
    return {"ran": True, "reasoner": "HermiT (owlready2 " + owlready2.VERSION + ")", "consistent": consistent,
            "unsatisfiable": unsat, "n_unsatisfiable": len(unsat), "inferred_4m_view": views}


# ------------------------------------------------------------------------------------ OBO-style checks
ID_RE = re.compile(r"^M4M_S?\d{6}$")


def obo_checks(g, cfg_ont) -> dict:
    """A ROBOT-report-like check of the release graph."""
    from rdflib import URIRef
    from rdflib.namespace import DCTERMS, OWL, RDF, RDFS, SKOS
    M = _ns(cfg_ont.base_iri)
    issues = []

    def add(level, check, subject, detail=""):
        issues.append({"level": level, "check": check, "subject": str(subject), "detail": detail})

    onto = next(g.subjects(RDF.type, OWL.Ontology), None)
    if onto is None:
        add("ERROR", "no_ontology_header", "")
    else:
        for p, name, level in ((DCTERMS.title, "title", "ERROR"), (DCTERMS.description, "description", "ERROR"),
                               (OWL.versionIRI, "versionIRI", "ERROR"), (DCTERMS.license, "license", "WARN"),
                               (DCTERMS.creator, "creator", "WARN")):
            if (onto, p, None) not in g:
                add(level, f"missing_{name}", onto)
    if "example.org" in M:
        add("WARN", "placeholder_base_iri", M)
    labels = Counter()
    concepts = [s for s in g.subjects(RDF.type, OWL.Class)
                if isinstance(s, URIRef) and str(s).startswith(M) and ID_RE.match(str(s)[len(M):])]
    names = {str(s)[len(M):] for s in g.subjects(RDF.type, OWL.Class) if isinstance(s, URIRef) and str(s).startswith(M)}
    for s in g.subjects(RDF.type, OWL.Class):
        if isinstance(s, URIRef) and str(s).startswith(M):
            local = str(s)[len(M):]
            if not ID_RE.match(local) and local not in _schema_names():
                add("ERROR", "non_opaque_iri", s)
    for s in concepts:
        labs = list(g.objects(s, RDFS.label))
        if not labs:
            add("ERROR", "missing_label", s)
        elif len(labs) > 1:
            add("ERROR", "multiple_labels", s)
        else:
            labels[str(labs[0]).strip().lower()] += 1
            if str(labs[0]) != str(labs[0]).strip():
                add("WARN", "label_whitespace", s)
        if (s, SKOS.definition, None) not in g:
            add("WARN", "missing_definition", s)
        lab = str(labs[0]).lower() if labs else ""
        for syn in g.objects(s, URIRef("http://www.geneontology.org/formats/oboInOwl#hasExactSynonym")):
            if str(syn).lower() == lab:
                add("WARN", "synonym_equals_label", s, str(syn))
        parents = [o for o in g.objects(s, RDFS.subClassOf) if isinstance(o, URIRef)]
        if not parents:
            add("ERROR", "no_named_parent", s)
        for o in parents:
            if str(o).startswith(M) and str(o)[len(M):] not in names:
                add("ERROR", "undeclared_parent", s, str(o))
        has_domain = any((r, OWL.onProperty, URIRef(M + "inDomain")) in g for r in g.objects(s, RDFS.subClassOf))
        if not has_domain:
            add("ERROR", "no_4m_domain", s)
    for s in concepts:
        labs = list(g.objects(s, RDFS.label))
        if labs and labels[str(labs[0]).strip().lower()] > 1:
            add("ERROR", "duplicate_label", s, str(labs[0]))
    counts = Counter((i["level"], i["check"]) for i in issues)
    n_def = sum(1 for s in concepts if (s, SKOS.definition, None) in g)
    return {"concepts": len(concepts), "errors": sum(1 for i in issues if i["level"] == "ERROR"),
            "warnings": sum(1 for i in issues if i["level"] == "WARN"),
            "by_check": {f"{lvl}:{chk}": n for (lvl, chk), n in sorted(counts.items())},
            "definition_coverage": round(n_def / len(concepts), 4) if concepts else None,
            "issues": issues}


def _schema_names():
    from .backbone import DOMAIN_VIEW, TYPES
    return set(TYPES) | set(DOMAIN_VIEW.values()) | {"FourMDomain"}


# ------------------------------------------------------------------------------------ competency questions
_DOMAIN = "?{c} rdfs:subClassOf ?_{c}r . ?_{c}r owl:onProperty m4m:inDomain ; owl:hasValue ?{d} ."


def _dom(c, d):
    return _DOMAIN.format(c=c, d=d)


CQS = [
    ("Q1", "Which 4M domains are documented for each older adult, and which are missing?", "application",
     "SELECT ?resident ?domain (COUNT(?ev) AS ?n) WHERE { ?ev a m4m:EvidenceRecord ; m4m:aboutResident ?resident ; "
     "m4m:mentionsConcept ?c ; m4m:hasAssertionStatus m4m:affirmed . " + _dom("c", "domain") +
     " } GROUP BY ?resident ?domain"),
    ("Q2", "Which specific findings fall under each domain?", "ontology",
     "SELECT ?domain ?c ?label WHERE { ?c rdfs:subClassOf+ m4m:ClinicalFinding ; rdfs:label ?label . "
     + _dom("c", "domain") + " }"),
    ("Q3", "Is the older adult on any high-risk medications, and have they changed recently?", "application",
     "SELECT ?resident ?drug ?label (COUNT(?act) AS ?medication_actions) WHERE { ?ev m4m:mentionsConcept ?drug ; "
     "m4m:aboutResident ?resident ; m4m:hasAssertionStatus m4m:affirmed . ?drug rdfs:subClassOf+ m4m:Drug ; "
     "rdfs:label ?label ; rdfs:subClassOf ?r . ?r owl:onProperty m4m:contributesToRiskOf . "
     "OPTIONAL { ?ev2 m4m:aboutResident ?resident ; m4m:mentionsConcept ?act . ?act rdfs:subClassOf+ "
     "m4m:MedicationAction } } GROUP BY ?resident ?drug ?label"),
    ("Q4", "Which SNOMED CT, RxNorm or other standard concept does each finding map to?", "ontology",
     "SELECT ?c ?label ?match WHERE { ?c rdfs:subClassOf+ m4m:Concept4M ; rdfs:label ?label ; skos:exactMatch ?match }"),
    ("Q5", "Which medications are known to affect mentation or mobility?", "ontology",
     "SELECT DISTINCT ?drug ?p ?target ?domain WHERE { ?drug rdfs:subClassOf+ m4m:Drug ; rdfs:subClassOf ?r . "
     "?r owl:onProperty ?p ; owl:someValuesFrom ?target . FILTER(?p IN (m4m:affects, m4m:contributesToRiskOf)) "
     + _dom("target", "domain") + " FILTER(?domain IN (m4m:Mentation, m4m:Mobility)) }"),
    ("Q6", "Which mentation findings change how mobility is assessed or managed?", "ontology",
     "SELECT DISTINCT ?finding ?p ?target WHERE { ?finding rdfs:subClassOf ?r . ?r owl:onProperty ?p ; "
     "owl:someValuesFrom ?target . FILTER(?p IN (m4m:influencesManagementOf, m4m:affects, m4m:contributesToRiskOf)) "
     + _dom("finding", "d1") + " FILTER(?d1 = m4m:Mentation) " + _dom("target", "d2") + " FILTER(?d2 = m4m:Mobility) }"),
    ("Q7", "How does what matters to the older adult limit or set priorities for medication and mobility decisions?",
     "ontology",
     "SELECT DISTINCT ?goal ?target ?domain WHERE { ?goal rdfs:subClassOf ?r . ?r owl:onProperty m4m:constrains ; "
     "owl:someValuesFrom ?target . " + _dom("goal", "d1") + " FILTER(?d1 = m4m:WhatMatters) " + _dom("target", "domain")
     + " FILTER(?domain IN (m4m:Medication, m4m:Mobility)) }"),
    ("Q8", "Which interventions address more than one M at the same time?", "ontology",
     "SELECT ?x (COUNT(DISTINCT ?domain) AS ?n) WHERE { ?x rdfs:subClassOf+ m4m:CareProcedure . "
     "{ ?x rdfs:subClassOf ?r . ?r owl:onProperty m4m:addresses ; owl:someValuesFrom ?t . " + _dom("t", "domain") +
     " } UNION { " + _dom("x", "domain") + " } } GROUP BY ?x HAVING (COUNT(DISTINCT ?domain) > 1)"),
    ("Q9", "Which source text supports this assertion, and who wrote it?", "application",
     "SELECT ?ev ?text ?msg ?role WHERE { ?ev a m4m:EvidenceRecord ; m4m:spanText ?text ; m4m:fromMessage ?msg . "
     "OPTIONAL { ?ev m4m:authorRole ?role } } LIMIT 50"),
    ("Q10", "Is the finding affirmed, negated, uncertain, or about someone else?", "application",
     "SELECT ?status (COUNT(?ev) AS ?n) WHERE { ?ev a m4m:EvidenceRecord ; m4m:hasAssertionStatus ?status } "
     "GROUP BY ?status"),
    ("Q11", "Which concepts represent decline in mobility?", "ontology",
     "SELECT DISTINCT ?c ?label WHERE { ?c rdfs:subClassOf+ m4m:Concept4M ; rdfs:label ?label . " + _dom("c", "d") +
     " FILTER(?d = m4m:Mobility) OPTIONAL { ?c oboInOwl:hasExactSynonym ?s } "
     "FILTER(REGEX(CONCAT(STR(?label), ' ', COALESCE(STR(?s), '')), "
     "'declin|decreas|worse|weak|unable|unsteady|needs? (more )?assist|immobil|bedbound|non.?ambulat', 'i')) }"),
    ("Q12", "Which drugs or drug classes are associated with fall risk?", "ontology",
     "SELECT DISTINCT ?drug ?label ?target WHERE { ?drug rdfs:subClassOf+ m4m:Drug ; rdfs:label ?label ; "
     "rdfs:subClassOf ?r . ?r owl:onProperty m4m:contributesToRiskOf ; owl:someValuesFrom ?target . "
     "?target rdfs:subClassOf* m4m:FallOrInjuryEvent }"),
    ("Q13", "Which concepts express hospitalization or care-setting preferences, including unclear ones?", "ontology",
     "SELECT DISTINCT ?c ?label WHERE { { ?c rdfs:subClassOf+ m4m:GoalOrPreference } UNION "
     "{ ?c rdfs:subClassOf+ m4m:CarePlanning } ?c rdfs:label ?label . OPTIONAL { ?c oboInOwl:hasExactSynonym ?s } "
     "FILTER(REGEX(CONCAT(STR(?label), ' ', COALESCE(STR(?s), '')), "
     "'hospital|\\\\ber\\\\b|emergency|transfer|send|home|hospice|setting|stay|unclear|undecided|unsure|comfort', 'i')) }"),
    ("Q14", "Which mentation findings can follow a medication change?", "ontology",
     "SELECT DISTINCT ?cause ?finding WHERE { ?cause rdfs:subClassOf ?r . ?r owl:onProperty ?p ; "
     "owl:someValuesFrom ?finding . FILTER(?p IN (m4m:affects, m4m:contributesToRiskOf)) "
     "{ ?cause rdfs:subClassOf+ m4m:Drug } UNION { ?cause rdfs:subClassOf+ m4m:MedicationAction } "
     + _dom("finding", "d") + " FILTER(?d = m4m:Mentation) }"),
]


def run_cqs(tbox, abox, cfg_ont) -> list[dict]:
    from rdflib import Graph
    g = Graph()
    for t in tbox:
        g.add(t)
    if abox is not None:
        for t in abox:
            g.add(t)
    prefix = (f"PREFIX m4m: <{_ns(cfg_ont.base_iri)}>\nPREFIX owl: <http://www.w3.org/2002/07/owl#>\n"
              "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\nPREFIX skos: <http://www.w3.org/2004/02/skos/core#>\n"
              "PREFIX oboInOwl: <http://www.geneontology.org/formats/oboInOwl#>\n")
    out = []
    for qid, text, layer, q in CQS:
        try:
            rows = [[str(x) if x is not None else "" for x in r] for r in g.query(prefix + q)]
            err = ""
        except Exception as exc:              # noqa: BLE001 - a query error is reported as a failed CQ
            rows, err = [], f"{type(exc).__name__}: {exc}"
        needs_abox = layer == "application"
        out.append({"id": qid, "question": text, "layer": layer, "rows": len(rows), "answerable": bool(rows),
                    "error": err, "sample": rows[:5],
                    "note": ("no evidence graph" if needs_abox and abox is None else "")})
    return out
