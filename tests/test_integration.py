"""Tests for Module 4: matched-sample RNA-protein integration."""

from omniprotea.differential import run_differential_expression
from omniprotea.integration import integrate_rna_protein
from omniprotea.preprocessing import preprocess_cohort


def test_integration_distinguishes_concordant_and_discordant(brca_bundle):
    aligned = preprocess_cohort(brca_bundle)
    rna_de = run_differential_expression(aligned.rna, aligned.clinical, modality="RNA")
    prot_de = run_differential_expression(aligned.protein, aligned.clinical, modality="Protein")
    integrated = integrate_rna_protein(aligned.rna, aligned.protein, rna_de, prot_de)

    classes = dict(zip(integrated["gene_symbol"], integrated["concordance_class"]))
    assert classes["MKI67"] == "Concordant Up"
    assert classes["ERBB2"] == "Concordant Up"
    assert classes["MYC"].startswith("Discordant")
