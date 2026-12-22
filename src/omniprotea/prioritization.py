"""Module 7: Explainable evidence-based candidate prioritisation framework.

IMPORTANT SCIENTIFIC CAVEAT:
High priority scores reflect convergent computational evidence (expression change,
RNA-protein concordance, cross-cancer consistency, and optional ML/pathway support).
They must NOT be interpreted as proof of biological causality, cancer-driver status,
or therapeutic efficacy.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd


DEFAULT_WEIGHTS: Dict[str, float] = {
    "rna_de_score": 0.20,
    "protein_de_score": 0.25,
    "concordance_score": 0.25,
    "cross_cancer_score": 0.15,
    "ml_support_score": 0.15,
}


def _bounded_effect_score(log2fc: float, fdr: float, fc_cap: float = 3.0) -> float:
    """Convert |log2FC| and FDR into a transparent [0, 1] evidence sub-score."""
    if pd.isna(log2fc) or pd.isna(fdr):
        return 0.0
    fc_term = min(abs(float(log2fc)) / fc_cap, 1.0)
    sig_term = 1.0 if fdr <= 0.01 else (0.75 if fdr <= 0.05 else (0.35 if fdr <= 0.10 else 0.0))
    return round(0.6 * fc_term + 0.4 * sig_term, 4)


def prioritize_candidates(
    integration_df: pd.DataFrame,
    cross_cancer_summary: Optional[pd.DataFrame] = None,
    ml_feature_importance: Optional[pd.DataFrame] = None,
    weights: Optional[Dict[str, float]] = None,
) -> pd.DataFrame:
    """Score and rank candidate genes with a full transparent evidence breakdown."""
    w = weights or DEFAULT_WEIGHTS
    df = integration_df.copy()

    # Optional cross-cancer consistency lookup
    cc_map: Dict[str, dict] = {}
    if cross_cancer_summary is not None and not cross_cancer_summary.empty:
        for _, r in cross_cancer_summary.iterrows():
            cc_map[r["gene_symbol"]] = {
                "pan_cancer_category": r["pan_cancer_category"],
                "n_conc": int(r["n_concordant_up"]) + int(r["n_concordant_down"]),
            }

    # Optional ML feature importance lookup (max across RNA/PROT features for each gene)
    ml_map: Dict[str, float] = {}
    if ml_feature_importance is not None and not ml_feature_importance.empty:
        gene_imp = ml_feature_importance.groupby("gene_symbol")["importance"].max()
        max_imp = float(gene_imp.max()) if float(gene_imp.max()) > 0 else 1.0
        ml_map = {g: float(v) / max_imp for g, v in gene_imp.items()}

    rows = []
    for _, row in df.iterrows():
        gene = row["gene_symbol"]
        rna_score = _bounded_effect_score(row.get("rna_log2fc", np.nan), row.get("rna_fdr", np.nan))
        prot_score = _bounded_effect_score(row.get("protein_log2fc", np.nan), row.get("protein_fdr", np.nan))

        rho = row.get("spearman_rho", np.nan)
        conc_class = str(row.get("concordance_class", ""))
        if conc_class.startswith("Concordant") and not pd.isna(rho):
            conc_score = round(min(max(float(rho), 0.0), 1.0), 4)
        elif conc_class.startswith("Discordant"):
            # Discordant genes remain trackable but get lower concordance weight
            conc_score = 0.15
        else:
            conc_score = round(max(float(rho), 0.0) * 0.5, 4) if not pd.isna(rho) else 0.0

        cc_info = cc_map.get(gene, {"pan_cancer_category": "Single-Cohort", "n_conc": 1 if conc_class.startswith("Concordant") else 0})
        cc_score = round(min(cc_info["n_conc"] / 3.0, 1.0), 4)

        ml_score = round(ml_map.get(gene, 0.0), 4)

        composite = (
            w["rna_de_score"] * rna_score
            + w["protein_de_score"] * prot_score
            + w["concordance_score"] * conc_score
            + w["cross_cancer_score"] * cc_score
            + w["ml_support_score"] * ml_score
        )

        # Human-readable evidence rationale
        reasons = []
        if rna_score >= 0.6:
            reasons.append(f"RNA log2FC={row.get('rna_log2fc'):.2f}")
        if prot_score >= 0.6:
            reasons.append(f"Protein log2FC={row.get('protein_log2fc'):.2f}")
        if not pd.isna(rho):
            reasons.append(f"Spearman rho={rho:.2f}")
        if cc_info["pan_cancer_category"] != "Single-Cohort":
            reasons.append(cc_info["pan_cancer_category"])
        if ml_score >= 0.3:
            reasons.append(f"ML norm importance={ml_score:.2f}")

        rows.append(
            {
                "gene_symbol": gene,
                "priority_score": round(composite * 100.0, 2),
                "concordance_class": conc_class,
                "pan_cancer_category": cc_info["pan_cancer_category"],
                "rna_de_score": rna_score,
                "protein_de_score": prot_score,
                "concordance_score": conc_score,
                "cross_cancer_score": cc_score,
                "ml_support_score": ml_score,
                "rna_log2fc": row.get("rna_log2fc", np.nan),
                "protein_log2fc": row.get("protein_log2fc", np.nan),
                "spearman_rho": rho,
                "evidence_summary": "; ".join(reasons) if reasons else "Weak computational support",
                "caveat": "Computational candidate only — not validated causality or clinical efficacy.",
            }
        )

    ranked = (
        pd.DataFrame(rows)
        .sort_values("priority_score", ascending=False)
        .reset_index(drop=True)
    )
    ranked.insert(0, "rank", np.arange(1, len(ranked) + 1))
    return ranked
