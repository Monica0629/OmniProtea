"""Within-group RNA-protein integration to avoid group-difference correlation inflation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def _safe_corr(x: np.ndarray, y: np.ndarray, min_n: int) -> tuple[float, float, float, float, int]:
    valid = (~np.isnan(x)) & (~np.isnan(y))
    n = int(valid.sum())
    if n < min_n:
        return np.nan, np.nan, np.nan, np.nan, n
    xv, yv = x[valid], y[valid]
    if np.std(xv) == 0 or np.std(yv) == 0:
        return np.nan, np.nan, np.nan, np.nan, n
    pr, pp = stats.pearsonr(xv, yv)
    sr, sp = stats.spearmanr(xv, yv)
    return float(pr), float(pp), float(sr), float(sp), n


def integrate_rna_protein(
    rna: pd.DataFrame,
    protein: pd.DataFrame,
    clinical: pd.DataFrame,
    rna_de: pd.DataFrame,
    prot_de: pd.DataFrame,
    correlation_scope: str = "tumor_only",
    min_samples_for_corr: int = 5,
    concordance_corr_threshold: float = 0.30,
) -> pd.DataFrame:
    """Compute within-Tumor (and separately within-Normal) RNA-protein correlations and concordance labels."""
    common_genes = sorted(set(rna.index) & set(protein.index))
    tumor_ids = clinical.loc[clinical["sample_type"] == "Tumor", "sample_id"].tolist()
    normal_ids = clinical.loc[clinical["sample_type"] == "Normal", "sample_id"].tolist()

    if correlation_scope != "tumor_only":
        raise ValueError(
            "Only 'tumor_only' (within-group) correlation_scope is permitted to prevent group-shift inflation."
        )

    rows = []
    for g in common_genes:
        t_pr, t_pp, t_sr, t_sp, t_n = _safe_corr(
            rna.loc[g, tumor_ids].to_numpy(dtype=float),
            protein.loc[g, tumor_ids].to_numpy(dtype=float),
            min_samples_for_corr,
        )
        n_pr, _, n_sr, _, n_n = _safe_corr(
            rna.loc[g, normal_ids].to_numpy(dtype=float),
            protein.loc[g, normal_ids].to_numpy(dtype=float),
            min_samples_for_corr,
        )
        rows.append({
            "gene": g,
            "pearson_r_tumor": t_pr,
            "pearson_p_tumor": t_pp,
            "spearman_r_tumor": t_sr,
            "spearman_p_tumor": t_sp,
            "n_tumor_corr": t_n,
            "pearson_r_normal": n_pr,
            "spearman_r_normal": n_sr,
            "n_normal_corr": n_n,
        })

    corr_df = pd.DataFrame(rows)
    merged = (
        corr_df.merge(
            rna_de[["gene", "log2fc", "fdr", "direction"]].rename(
                columns={"log2fc": "rna_log2fc", "fdr": "rna_fdr", "direction": "rna_dir"}
            ),
            on="gene",
            how="left",
        )
        .merge(
            prot_de[["gene", "log2fc", "fdr", "direction"]].rename(
                columns={"log2fc": "prot_log2fc", "fdr": "prot_fdr", "direction": "prot_dir"}
            ),
            on="gene",
            how="left",
        )
    )

    def _classify(row: pd.Series) -> str:
        r_dir, p_dir = row["rna_dir"], row["prot_dir"]
        if r_dir == "Up" and p_dir == "Up":
            return "Concordant Up"
        if r_dir == "Down" and p_dir == "Down":
            return "Concordant Down"
        if r_dir in ("Up", "Down") and p_dir == "NS":
            return "Discordant (RNA-only)"
        if r_dir == "NS" and p_dir in ("Up", "Down"):
            return "Discordant (Protein-only)"
        if (r_dir == "Up" and p_dir == "Down") or (r_dir == "Down" and p_dir == "Up"):
            return "Discordant (Opposite)"
        if pd.notna(row["spearman_r_tumor"]) and row["spearman_r_tumor"] >= concordance_corr_threshold:
            return "Correlated (Non-DE)"
        return "Unchanged"

    merged["integration_class"] = merged.apply(_classify, axis=1)
    return merged
