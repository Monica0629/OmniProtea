"""Module 3: Differential expression analysis (Tumour vs Normal) with BH-FDR control."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from scipy import stats


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """Deterministic Benjamini-Hochberg FDR adjustment handling NaNs safely."""
    p = np.asarray(p_values, dtype=float)
    adjusted = np.full_like(p, np.nan, dtype=float)
    valid_mask = ~np.isnan(p)
    valid_p = p[valid_mask]
    n = valid_p.size
    if n == 0:
        return adjusted

    order = np.argsort(valid_p)
    ranked_p = valid_p[order]
    ranks = np.arange(1, n + 1, dtype=float)
    q = ranked_p * n / ranks
    # Enforce monotonicity from largest to smallest p-value
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)

    out_valid = np.empty_like(valid_p)
    out_valid[order] = q
    adjusted[valid_mask] = out_valid
    return adjusted


def run_differential_expression(
    matrix: pd.DataFrame,
    clinical: pd.DataFrame,
    modality: str = "RNA",
    test: Literal["welch", "mannwhitney"] = "welch",
    fdr_threshold: float = 0.05,
    log2fc_threshold: float = 1.0,
) -> pd.DataFrame:
    """Compute Tumour vs Normal log2 fold change, p-value, and BH-adjusted p-value.

    Assumes input expression values are already on a log2 scale (standard for
    processed RNA-seq log2 TPM/FPKM and TMT/LFQ proteomics log2 ratios).
    """
    tumor_ids = clinical.loc[clinical["sample_type"] == "Tumor", "sample_id"].tolist()
    normal_ids = clinical.loc[clinical["sample_type"] == "Normal", "sample_id"].tolist()

    tumor_cols = [s for s in tumor_ids if s in matrix.columns]
    normal_cols = [s for s in normal_ids if s in matrix.columns]

    if len(tumor_cols) < 2 or len(normal_cols) < 2:
        raise ValueError(
            f"Differential expression requires at least 2 Tumor and 2 Normal samples "
            f"(found Tumor={len(tumor_cols)}, Normal={len(normal_cols)})."
        )

    records = []
    for gene, row in matrix.iterrows():
        t_vals = row[tumor_cols].dropna().to_numpy(dtype=float)
        n_vals = row[normal_cols].dropna().to_numpy(dtype=float)

        if t_vals.size < 2 or n_vals.size < 2:
            records.append(
                {
                    "gene_symbol": gene,
                    "modality": modality,
                    "tumor_mean": np.nan,
                    "normal_mean": np.nan,
                    "log2fc": np.nan,
                    "stat": np.nan,
                    "p_value": np.nan,
                    "n_tumor": int(t_vals.size),
                    "n_normal": int(n_vals.size),
                }
            )
            continue

        t_mean = float(np.mean(t_vals))
        n_mean = float(np.mean(n_vals))
        log2fc = t_mean - n_mean

        if test == "mannwhitney":
            res = stats.mannwhitneyu(t_vals, n_vals, alternative="two-sided")
            stat_val, p_val = float(res.statistic), float(res.pvalue)
        else:
            res = stats.ttest_ind(t_vals, n_vals, equal_var=False, nan_policy="omit")
            stat_val, p_val = float(res.statistic), float(res.pvalue)

        records.append(
            {
                "gene_symbol": gene,
                "modality": modality,
                "tumor_mean": round(t_mean, 4),
                "normal_mean": round(n_mean, 4),
                "log2fc": round(log2fc, 4),
                "stat": round(stat_val, 4),
                "p_value": p_val,
                "n_tumor": int(t_vals.size),
                "n_normal": int(n_vals.size),
            }
        )

    de_df = pd.DataFrame(records)
    de_df["adj_p_value"] = benjamini_hochberg(de_df["p_value"].to_numpy())
    de_df["neg_log10_fdr"] = -np.log10(np.clip(de_df["adj_p_value"].fillna(1.0), 1e-300, 1.0))

    def _status(r: pd.Series) -> str:
        if pd.isna(r["adj_p_value"]) or pd.isna(r["log2fc"]):
            return "Insufficient Data"
        if r["adj_p_value"] <= fdr_threshold and r["log2fc"] >= log2fc_threshold:
            return "Up"
        if r["adj_p_value"] <= fdr_threshold and r["log2fc"] <= -log2fc_threshold:
            return "Down"
        return "Not Significant"

    de_df["de_status"] = de_df.apply(_status, axis=1)
    de_df = de_df.sort_values(["adj_p_value", "p_value"], ascending=[True, True]).reset_index(drop=True)
    return de_df
