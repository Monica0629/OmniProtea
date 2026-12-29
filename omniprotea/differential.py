"""Differential abundance/expression with patient-paired testing and BH-FDR."""
from __future__ import annotations

from typing import Tuple
import numpy as np
import pandas as pd
from scipy import stats


def benjamini_hochberg(pvalues: np.ndarray) -> np.ndarray:
    """Compute Benjamini-Hochberg adjusted p-values (FDR), preserving NaNs."""
    p = np.asarray(pvalues, dtype=float)
    fdr = np.full_like(p, np.nan)
    valid = ~np.isnan(p)
    pv = p[valid]
    m = len(pv)
    if m == 0:
        return fdr
    order = np.argsort(pv)
    ranked = pv[order]
    adj = ranked * m / (np.arange(1, m + 1))
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    out_valid = np.empty_like(pv)
    out_valid[order] = adj
    fdr[valid] = out_valid
    return fdr


def run_differential(
    matrix: pd.DataFrame,
    clinical: pd.DataFrame,
    fdr_threshold: float = 0.05,
    log2fc_threshold: float = 1.0,
    prefer_paired: bool = True,
    min_paired_patients: int = 5,
    nonparametric: bool = False,
) -> pd.DataFrame:
    """Run Tumor vs Normal differential testing, using paired tests on patient_id when available."""
    clin = clinical.copy()
    tumor_df = clin[clin["sample_type"] == "Tumor"]
    normal_df = clin[clin["sample_type"] == "Normal"]

    # Identify matched Tumor/Normal pairs sharing the same patient_id
    paired_patients = sorted(set(tumor_df["patient_id"]) & set(normal_df["patient_id"]))
    use_paired = prefer_paired and len(paired_patients) >= min_paired_patients

    if use_paired:
        t_map = tumor_df.drop_duplicates("patient_id").set_index("patient_id")["sample_id"]
        n_map = normal_df.drop_duplicates("patient_id").set_index("patient_id")["sample_id"]
        t_samples = [t_map[p] for p in paired_patients]
        n_samples = [n_map[p] for p in paired_patients]
        test_name = "wilcoxon_paired" if nonparametric else "ttest_rel_paired"
    else:
        t_samples = tumor_df["sample_id"].tolist()
        n_samples = normal_df["sample_id"].tolist()
        test_name = "mannwhitneyu_unpaired" if nonparametric else "ttest_ind_welch"

    rows = []
    for gene, vals in matrix.iterrows():
        t_vals = vals[t_samples].to_numpy(dtype=float)
        n_vals = vals[n_samples].to_numpy(dtype=float)

        if use_paired:
            valid = (~np.isnan(t_vals)) & (~np.isnan(n_vals))
            tv, nv = t_vals[valid], n_vals[valid]
            n_eff = int(valid.sum())
            if n_eff < 3:
                log2fc, pval = np.nan, np.nan
            else:
                diffs = tv - nv
                log2fc = float(np.mean(diffs))
                if np.allclose(diffs, 0.0):
                    pval = 1.0
                elif nonparametric:
                    _, pval = stats.wilcoxon(tv, nv)
                else:
                    _, pval = stats.ttest_rel(tv, nv)
        else:
            tv = t_vals[~np.isnan(t_vals)]
            nv = n_vals[~np.isnan(n_vals)]
            n_eff = min(len(tv), len(nv))
            if len(tv) < 2 or len(nv) < 2:
                log2fc, pval = np.nan, np.nan
            else:
                log2fc = float(np.mean(tv) - np.mean(nv))
                if nonparametric:
                    _, pval = stats.mannwhitneyu(tv, nv, alternative="two-sided")
                else:
                    _, pval = stats.ttest_ind(tv, nv, equal_var=False)

        rows.append({
            "gene": gene,
            "log2fc": log2fc,
            "pvalue": float(pval) if not np.isnan(pval) else np.nan,
            "n_effective": n_eff,
            "test_type": test_name,
            "n_paired_patients": len(paired_patients) if use_paired else 0,
        })

    res = pd.DataFrame(rows)
    res["fdr"] = benjamini_hochberg(res["pvalue"].to_numpy())
    res["significant"] = (res["fdr"] <= fdr_threshold) & (res["log2fc"].abs() >= log2fc_threshold)
    res["direction"] = np.where(
        ~res["significant"],
        "NS",
        np.where(res["log2fc"] > 0, "Up", "Down"),
    )
    return res
