"""Biological target prioritization without ML double-counting."""
from __future__ import annotations

from typing import Dict
import numpy as np
import pandas as pd


def prioritize_targets(
    integration_df: pd.DataFrame,
    cross_cancer_df: pd.DataFrame,
    ml_importances_df: pd.DataFrame,
    weights: Dict[str, float],
) -> pd.DataFrame:
    """Score genes strictly on non-redundant biological signals; keep ML support in a separate column.

    ``cross_cancer_df`` should hold evidence from the OTHER cohorts only (see
    ``cross_cancer.leave_one_out_cross_cancer``) so this cohort's own concordance is not counted twice.
    If there is no cross-cancer evidence at all (single-cohort run) the remaining weights are
    renormalised to sum to 1 instead of capping every score at 1 - cross_cancer weight.
    """
    cc_cols = ["gene", "cross_cancer_score", "cross_cancer_label", "n_cohorts_concordant"]
    has_cross = cross_cancer_df is not None and not cross_cancer_df.empty
    cc = cross_cancer_df[cc_cols] if has_cross else pd.DataFrame(columns=cc_cols)

    df = integration_df.merge(cc, on="gene", how="left").merge(
        ml_importances_df[["gene", "ml_classifier_support"]], on="gene", how="left"
    )

    df["cross_cancer_score"] = df["cross_cancer_score"].fillna(0.0).astype(float)
    df["cross_cancer_label"] = df["cross_cancer_label"].fillna("No Other-Cohort Evidence")
    df["n_cohorts_concordant"] = df["n_cohorts_concordant"].fillna(0).astype(int)
    df["ml_classifier_support"] = df["ml_classifier_support"].fillna(0.0)

    def _de_score(log2fc: pd.Series, fdr: pd.Series) -> pd.Series:
        sig_factor = np.clip(-np.log10(np.clip(fdr.fillna(1.0), 1e-10, 1.0)) / 5.0, 0.0, 1.0)
        fc_factor = np.clip(log2fc.abs().fillna(0.0) / 3.0, 0.0, 1.0)
        return 0.5 * sig_factor + 0.5 * fc_factor

    df["rna_de_score"] = _de_score(df["rna_log2fc"], df["rna_fdr"])
    df["prot_de_score"] = _de_score(df["prot_log2fc"], df["prot_fdr"])

    concordance_bonus = df["integration_class"].isin(["Concordant Up", "Concordant Down"]).astype(float)
    corr_component = np.clip(df["spearman_r_tumor"].fillna(0.0), 0.0, 1.0)
    df["concordance_score"] = 0.6 * concordance_bonus + 0.4 * corr_component

    w = {k: float(weights[k]) for k in ("rna_de", "protein_de", "concordance", "cross_cancer")}
    if not has_cross:
        remaining = 1.0 - w["cross_cancer"]
        w = {k: (0.0 if k == "cross_cancer" else v / remaining) for k, v in w.items()}

    # Strictly biological weighted sum (NO ML term here -> zero DE double-counting)
    df["biological_priority_score"] = (
        w["rna_de"] * df["rna_de_score"]
        + w["protein_de"] * df["prot_de_score"]
        + w["concordance"] * df["concordance_score"]
        + w["cross_cancer"] * df["cross_cancer_score"]
    )

    # Deterministic ordering: ties are broken by gene symbol.
    df = df.sort_values(
        ["biological_priority_score", "gene"], ascending=[False, True], kind="mergesort"
    ).reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)
    return df
