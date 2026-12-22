"""Module 4: Matched-sample RNA-protein integration and concordance/discordance classification."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from omniprotea.differential import benjamini_hochberg


def integrate_rna_protein(
    rna: pd.DataFrame,
    protein: pd.DataFrame,
    rna_de: pd.DataFrame,
    protein_de: pd.DataFrame,
    min_matched_samples: int = 10,
    corr_threshold: float = 0.40,
    fdr_threshold: float = 0.05,
    log2fc_threshold: float = 1.0,
) -> pd.DataFrame:
    """Compute matched-sample Pearson & Spearman RNA-protein correlations and classify concordance."""
    common_samples = [s for s in rna.columns if s in protein.columns]
    shared_genes = sorted(set(rna.index).intersection(protein.index))

    rows = []
    for gene in shared_genes:
        r_vals = rna.loc[gene, common_samples].to_numpy(dtype=float)
        p_vals = protein.loc[gene, common_samples].to_numpy(dtype=float)
        valid = (~np.isnan(r_vals)) & (~np.isnan(p_vals))
        n_valid = int(valid.sum())

        if n_valid < min_matched_samples:
            rows.append(
                {
                    "gene_symbol": gene,
                    "n_matched": n_valid,
                    "pearson_r": np.nan,
                    "pearson_p": np.nan,
                    "spearman_rho": np.nan,
                    "spearman_p": np.nan,
                }
            )
            continue

        rv = r_vals[valid]
        pv = p_vals[valid]
        if np.std(rv) == 0 or np.std(pv) == 0:
            pr, pp, sr, sp = np.nan, np.nan, np.nan, np.nan
        else:
            pr, pp = stats.pearsonr(rv, pv)
            sr, sp = stats.spearmanr(rv, pv)

        rows.append(
            {
                "gene_symbol": gene,
                "n_matched": n_valid,
                "pearson_r": round(float(pr), 4) if not np.isnan(pr) else np.nan,
                "pearson_p": float(pp) if not np.isnan(pp) else np.nan,
                "spearman_rho": round(float(sr), 4) if not np.isnan(sr) else np.nan,
                "spearman_p": float(sp) if not np.isnan(sp) else np.nan,
            }
        )

    corr_df = pd.DataFrame(rows)
    corr_df["pearson_fdr"] = benjamini_hochberg(corr_df["pearson_p"].to_numpy())
    corr_df["spearman_fdr"] = benjamini_hochberg(corr_df["spearman_p"].to_numpy())

    # Merge RNA and protein differential expression summaries
    r_sub = rna_de[["gene_symbol", "log2fc", "adj_p_value", "de_status"]].rename(
        columns={
            "log2fc": "rna_log2fc",
            "adj_p_value": "rna_fdr",
            "de_status": "rna_status",
        }
    )
    p_sub = protein_de[["gene_symbol", "log2fc", "adj_p_value", "de_status"]].rename(
        columns={
            "log2fc": "protein_log2fc",
            "adj_p_value": "protein_fdr",
            "de_status": "protein_status",
        }
    )

    merged = corr_df.merge(r_sub, on="gene_symbol", how="left").merge(p_sub, on="gene_symbol", how="left")

    def _classify(row: pd.Series) -> str:
        r_fc = row["rna_log2fc"]
        p_fc = row["protein_log2fc"]
        r_fdr = row["rna_fdr"]
        p_fdr = row["protein_fdr"]
        rho = row["spearman_rho"]

        if pd.isna(r_fc) or pd.isna(p_fc):
            return "Insufficient Data"

        rna_sig = (not pd.isna(r_fdr)) and (r_fdr <= fdr_threshold) and (abs(r_fc) >= log2fc_threshold)
        prot_sig = (not pd.isna(p_fdr)) and (p_fdr <= fdr_threshold) and (abs(p_fc) >= log2fc_threshold)

        same_sign = (r_fc * p_fc) > 0
        opposite_sign = (r_fc * p_fc) < 0

        if rna_sig and prot_sig and same_sign and (pd.isna(rho) or rho >= corr_threshold):
            return "Concordant Up" if r_fc > 0 else "Concordant Down"
        if rna_sig and prot_sig and opposite_sign:
            return "Discordant (Opposite Direction)"
        if rna_sig and not prot_sig:
            return "Discordant (RNA-Only Shift)"
        if prot_sig and not rna_sig:
            return "Discordant (Protein-Only Shift)"
        if not pd.isna(rho) and rho >= corr_threshold:
            return "Correlated (Non-DE)"
        return "Unchanged / Weak"

    merged["concordance_class"] = merged.apply(_classify, axis=1)
    merged = merged.sort_values(
        by=["concordance_class", "spearman_rho"], ascending=[True, False]
    ).reset_index(drop=True)
    return merged
