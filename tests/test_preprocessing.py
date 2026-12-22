"""Tests for Module 2: preprocessing and matched-sample alignment."""

import pandas as pd
from omniprotea.preprocessing import preprocess_cohort, standardize_gene_symbols


def test_standardize_gene_symbols_deduplicates_and_cleans():
    df = pd.DataFrame(
        {"S1": [1.0, 3.0, 5.0], "S2": [2.0, 4.0, 6.0]},
        index=[" erbb2 ", "ERBB2|1234", "TP53.1"],
    )
    cleaned = standardize_gene_symbols(df)
    assert list(cleaned.index) == ["ERBB2", "TP53"]
    assert cleaned.loc["ERBB2", "S1"] == 2.0


def test_preprocess_cohort_matches_samples(brca_bundle):
    aligned = preprocess_cohort(brca_bundle)
    assert aligned.report.matched_samples == 36
    assert aligned.report.tumor_samples == 24
    assert aligned.report.normal_samples == 12
    assert list(aligned.rna.columns) == list(aligned.protein.columns)
