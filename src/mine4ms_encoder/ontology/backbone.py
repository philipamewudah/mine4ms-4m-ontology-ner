"""Upper structure of the 4M ontology: a type backbone (what a concept IS), the four 4M domains
(what a concept BELONGS TO, linked with inDomain), and the relation schema.

Design decisions (Nov 23, 2026):
- is-a links only between concepts of the same backbone type; the top types are pairwise disjoint,
  so the reasoner flags any concept placed under two types.
- The 4Ms are individuals of FourMDomain. A concept can belong to more than one M. Defined
  classes (MedicationConcept = Concept4M and inDomain value Medication, ...) give the 4M view
  after reasoning.
- Relations are asserted as existential restrictions (X subClassOf rel some Y); each has a
  domain and range over backbone types, used both to validate proposals and by the reasoner.
"""
from __future__ import annotations

# backbone class id -> (label, parent id). "Concept4M" is the top.
TYPES = {
    "Concept4M": ("4M concept", None),
    "Drug": ("Drug or drug class", "Concept4M"),
    "MedicationAction": ("Medication action", "Concept4M"),
    "ClinicalFinding": ("Clinical finding", "Concept4M"),
    "CognitiveFinding": ("Cognitive finding", "ClinicalFinding"),
    "MoodBehaviourFinding": ("Mood or behaviour finding", "ClinicalFinding"),
    "FunctionalStatusFinding": ("Functional status finding", "ClinicalFinding"),
    "SymptomFinding": ("Symptom or physical finding", "ClinicalFinding"),
    "AdverseDrugEffect": ("Adverse drug effect", "ClinicalFinding"),
    "ClinicalEvent": ("Clinical event", "Concept4M"),
    "FallOrInjuryEvent": ("Fall or injury event", "ClinicalEvent"),
    "CareTransitionEvent": ("Care transition event", "ClinicalEvent"),
    "Device": ("Assistive device or equipment", "Concept4M"),
    "CareProcedure": ("Care procedure", "Concept4M"),
    "TherapyOrIntervention": ("Therapy or intervention", "CareProcedure"),
    "AssessmentOrScreening": ("Assessment or screening", "CareProcedure"),
    "GoalOrPreference": ("Goal, preference or value", "Concept4M"),
    "CarePlanning": ("Care planning or advance directive", "Concept4M"),
    "PersonOrRole": ("Person, role or relationship", "Concept4M"),
}
TOP_TYPES = [t for t, (_, p) in TYPES.items() if p == "Concept4M"]   # pairwise disjoint

# meta-type (what the agents and experts assign) -> backbone leaf class
META_TYPES = {
    "Drug or drug class": "Drug",
    "Medication action": "MedicationAction",
    "Adverse drug effect": "AdverseDrugEffect",
    "Cognitive finding": "CognitiveFinding",
    "Mood or behaviour finding": "MoodBehaviourFinding",
    "Functional status finding": "FunctionalStatusFinding",
    "Symptom or physical finding": "SymptomFinding",
    "Fall or injury event": "FallOrInjuryEvent",
    "Care transition event": "CareTransitionEvent",
    "Assistive device or equipment": "Device",
    "Therapy or intervention": "TherapyOrIntervention",
    "Assessment or screening": "AssessmentOrScreening",
    "Goal, preference or value": "GoalOrPreference",
    "Care planning or advance directive": "CarePlanning",
    "Person, role or relationship": "PersonOrRole",
}
META_TYPE_HELP = {
    "Drug or drug class": "a medicine, ingredient, brand or drug class (not a dose or order)",
    "Medication action": "starting, stopping, changing, giving, refusing or reviewing a medication",
    "Adverse drug effect": "an unwanted effect attributed to a medication",
    "Cognitive finding": "memory, orientation, confusion, delirium, dementia, mental status",
    "Mood or behaviour finding": "mood, anxiety, agitation, behaviours, psychiatric findings",
    "Functional status finding": "ability to walk, transfer, perform ADLs; balance, gait, strength as function",
    "Symptom or physical finding": "pain, fatigue, weakness, dizziness and other bodily findings",
    "Fall or injury event": "a fall, near fall, found on floor, fracture or other injury",
    "Care transition event": "transfer, sending out, ER visit, hospital admission or return",
    "Assistive device or equipment": "walker, wheelchair, lift, gait belt and similar",
    "Therapy or intervention": "therapy, exercise, repositioning, a care intervention",
    "Assessment or screening": "an assessment, scale, test or screening",
    "Goal, preference or value": "what the older adult wants, values or prefers",
    "Care planning or advance directive": "code status, advance directive, hospice decision, care plan",
    "Person, role or relationship": "family members, caregivers, roles",
}

DOMAINS = {"what_matters": ("WhatMatters", "What Matters"), "medication": ("Medication", "Medication"),
           "mentation": ("Mentation", "Mentation"), "mobility": ("Mobility", "Mobility")}
DOMAIN_VIEW = {"what_matters": "WhatMattersConcept", "medication": "MedicationConcept",
               "mentation": "MentationConcept", "mobility": "MobilityConcept"}

_FINDING = {"ClinicalFinding", "ClinicalEvent"}
# relation -> (label, allowed subject top types, allowed object top types, definition)
RELATIONS = {
    "affects": ("affects", {"Drug", "MedicationAction", "CareProcedure", "Device"}, _FINDING,
                "The subject is known to change the object (e.g. a sedative affects alertness)."),
    "contributesToRiskOf": ("contributes to risk of", {"Drug", "MedicationAction", "ClinicalFinding", "Device"},
                            _FINDING, "The subject raises the likelihood of the object (e.g. a benzodiazepine "
                                      "contributes to risk of falls)."),
    "addresses": ("addresses", {"CareProcedure", "Drug", "Device", "CarePlanning", "MedicationAction"},
                  _FINDING | {"GoalOrPreference"}, "The subject is done to treat, prevent or meet the object."),
    "constrains": ("constrains", {"GoalOrPreference", "CarePlanning"},
                   {"Drug", "MedicationAction", "CareProcedure", "Device", "ClinicalEvent"},
                   "What matters to the older adult limits or sets priorities for the object."),
    "influencesManagementOf": ("influences management of", {"ClinicalFinding"},
                               {"CareProcedure", "Device", "MedicationAction", "Drug"},
                               "The finding changes how the object is assessed or managed."),
}


def top_type(t: str) -> str:
    """Top backbone type of a backbone class (e.g. CognitiveFinding -> ClinicalFinding)."""
    while t and TYPES.get(t, (None, None))[1] not in (None, "Concept4M"):
        t = TYPES[t][1]
    return t


# pairs the top-level domain/range would allow but that are not meaningful
EXCLUDED_PAIRS = {
    ("addresses", "Drug", "GoalOrPreference"), ("addresses", "MedicationAction", "GoalOrPreference"),
    ("addresses", "Drug", "CareTransitionEvent"), ("addresses", "Device", "CareTransitionEvent"),
    ("addresses", "CareProcedure", "CareTransitionEvent"), ("addresses", "MedicationAction", "CareTransitionEvent"),
    ("affects", "Drug", "CareTransitionEvent"), ("affects", "CareProcedure", "CareTransitionEvent"),
    ("affects", "Device", "CareTransitionEvent"), ("affects", "MedicationAction", "CareTransitionEvent"),
}


def relation_allowed(rel: str, subj_type: str, obj_type: str) -> bool:
    if rel not in RELATIONS:
        return False
    _, subj, obj, _ = RELATIONS[rel]
    ts, to = top_type(subj_type), top_type(obj_type)
    if (rel, ts, obj_type) in EXCLUDED_PAIRS or (rel, ts, to) in EXCLUDED_PAIRS:
        return False
    return ts in subj and to in obj
