"""Tests for Module 7: explainable candidate prioritisation."""

from omniprotea.differential import run_differential_expression
from omniprotea.integration import integrate_rna_protein
from omniprotea.preprocessing import preprocess_cohort
from omniprotea.prioritization import prioritize_candidates


def test_prioritization_ranks_concordant_candidates_above_background(brca_bundle):
    aligned = preprocess_cohort(brca_bundle)
    rna_de = run_differential_expression(aligned.rna, aligned.clinical, modality="RNA")
    prot_de = run_differential_expression(aligned.protein, aligned.clinical, modality="Protein")
    integrated = integrate_rna_protein(aligned.rna, aligned.protein, rna_de, prot_de)
    ranked = prioritize_candidates(integrated)

    assert "priority_score" in ranked.columns
    assert "evidence_summary" in ranked.columns
    top15 = set(ranked.head(15)["gene_symbol"])
    assert "MKI67" in top15 or "ERBB2" in top15
