"""Module 6: Cross-cancer comparison (shared vs cancer-specific proteogenomic signatures)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import pandas as pd


@dataclass
class CrossCancerSummary:
    """Aggregated pan-cancer matrices and shared/specific candidate classifications."""

    rna_log2fc_matrix: pd.DataFrame
    protein_log2fc_matrix: pd.DataFrame
    spearman_rho_matrix: pd.DataFrame
    concordance_matrix: pd.DataFrame
    signature_summary: pd.DataFrame


def compare_across_cancers(
    integration_by_cohort: Dict[str, pd.DataFrame],
) -> CrossCancerSummary:
    """Compare RNA log2FC, protein log2FC, correlations, and concordance across cohorts."""
    cohorts = sorted(integration_by_cohort.keys())
    if not cohorts:
        raise ValueError("At least one cohort integration table is required for cross-cancer comparison.")

    frames = []
    for cohort in cohorts:
        df = integration_by_cohort[cohort].copy()
        df["cohort"] = cohort
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)

    rna_mat = combined.pivot(index="gene_symbol", columns="cohort", values="rna_log2fc")
    prot_mat = combined.pivot(index="gene_symbol", columns="cohort", values="protein_log2fc")
    rho_mat = combined.pivot(index="gene_symbol", columns="cohort", values="spearman_rho")
    conc_mat = combined.pivot(index="gene_symbol", columns="cohort", values="concordance_class")

    # Classify each gene as Pan-Cancer Shared, Multi-Cancer, Cancer-Specific, or Discordant/Weak
    records = []
    for gene in conc_mat.index:
        classes = conc_mat.loc[gene].dropna().to_dict()
        concordant_up = [c for c, v in classes.items() if v == "Concordant Up"]
        concordant_down = [c for c, v in classes.items() if v == "Concordant Down"]
        discordant = [c for c, v in classes.items() if str(v).startswith("Discordant")]

        n_cohorts = len(cohorts)
        n_conc_up = len(concordant_up)
        n_conc_down = len(concordant_down)
        n_conc_total = n_conc_up + n_conc_down

        if n_conc_up == n_cohorts and n_cohorts >= 2:
            pan_label = "Shared Pan-Cancer Up"
        elif n_conc_down == n_cohorts and n_cohorts >= 2:
            pan_label = "Shared Pan-Cancer Down"
        elif n_conc_up >= 2 or n_conc_down >= 2:
            pan_label = "Multi-Cancer Concordant"
        elif n_conc_total == 1:
            specific_cohort = (concordant_up + concordant_down)[0]
            pan_label = f"Cancer-Specific ({specific_cohort})"
        elif len(discordant) >= 2:
            pan_label = "Recurrently Discordant"
        elif len(discordant) == 1:
            pan_label = f"Discordant ({discordant[0]})"
        else:
            pan_label = "Background / Non-Signature"

        records.append(
            {
                "gene_symbol": gene,
                "pan_cancer_category": pan_label,
                "n_concordant_up": n_conc_up,
                "n_concordant_down": n_conc_down,
                "n_discordant": len(discordant),
                "concordant_cohorts": ", ".join(concordant_up + concordant_down),
                "mean_spearman_rho": round(float(rho_mat.loc[gene].mean(skipna=True)), 4),
                "mean_rna_log2fc": round(float(rna_mat.loc[gene].mean(skipna=True)), 4),
                "mean_protein_log2fc": round(float(prot_mat.loc[gene].mean(skipna=True)), 4),
            }
        )

    sig_df = (
        pd.DataFrame(records)
        .sort_values(
            by=["n_concordant_up", "n_concordant_down", "mean_spearman_rho"],
            ascending=[False, False, False],
        )
        .reset_index(drop=True)
    )

    return CrossCancerSummary(
        rna_log2fc_matrix=rna_mat,
        protein_log2fc_matrix=prot_mat,
        spearman_rho_matrix=rho_mat,
        concordance_matrix=conc_mat,
        signature_summary=sig_df,
    )
