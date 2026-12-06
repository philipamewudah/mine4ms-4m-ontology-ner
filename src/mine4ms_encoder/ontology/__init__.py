"""Agentic 4M ontology engineering, stage 2a: normalize candidate terms, retrieve concepts from the
seed taxonomy, earlier ontology versions and UMLS, map them with a local LLM, assign a semantic
meta-type, route uncertain decisions to expert review, and build a versioned concept inventory.

The inventory's concept table feeds the next loop round (`loop-round --concepts`).
"""
