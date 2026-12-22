"""Tests for Module 3: differential expression and BH-FDR."""

import numpy as np
from omniprotea.differential import benjamini_hochberg, run_differential_expression
from omniprotea.preprocessing import preprocess_cohort


def test_benjamini_hochberg_monotonic_and_bounded():
    raw_p = np.array([0.001, 0.01, 0.04, 0.50, np.nan])
    adj = benjamini_hochberg(raw_p)
    assert np.isnan(adj[-1])
    assert np.all((adj[:-1] >= 0.0) & (adj[:-1] <= 1.0))
    assert adj[0] <= adj[1] <= adj[2] <= adj[3]


def test_differential_expression_detects_known_signals(brca_bundle):
    aligned = preprocess_cohort(brca_bundle)
    rna_de = run_differential_expression(aligned.rna, aligned.clinical, modality="RNA")
    up_genes = set(rna_de.loc[rna_de["de_status"] == "Up", "gene_symbol"])
    assert "MKI67" in up_genes
    assert "ERBB2" in up_genes
