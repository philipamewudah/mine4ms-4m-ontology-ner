# Seed taxonomy (not included)

The study used the expert 4M taxonomy of Farmer, Popescu and Powell, converted to OWL
(`4m_taxonomy_fixed.owl`, 396 classes):

Farmer MS, Popescu M, Powell K. Development and evaluation of a 4M taxonomy from nursing home staff
text messages using a fine-tuned generative language model. J Am Med Inform Assoc 2025;32(3):535-44.
https://doi.org/10.1093/jamia/ocaf006

The file is not distributed here. Place your copy at `data/taxonomy/4m_taxonomy_fixed.owl` or set
`ontology.seed_owl`. The tests build a small synthetic seed taxonomy (`tests/ontology_stubs.py`) and
do not need this file.
