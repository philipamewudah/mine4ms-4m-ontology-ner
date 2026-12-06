# Lexicons (not included)

`seed_4m_lexicon.csv` is generated from the 4M seed taxonomy (see `data/taxonomy/README.md`):

    python scripts/owl_to_lexicon.py data/taxonomy/4m_taxonomy_fixed.owl data/lexicon/seed_4m_lexicon.csv

Lexicons harvested from annotated messages (`gold_train_terms.csv` and the `lexicon_seed_v1_gold*`
versions) contain text from protected care-team messages and must never be committed.
`scripts/make_synthetic_data.py` writes a synthetic lexicon for the tests.
