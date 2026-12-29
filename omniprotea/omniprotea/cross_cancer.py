"""Dynamic, direction-aware cross-cancer aggregation (no hard-coded cohort counts)."""
from __future__ import annotations

from typing import Dict
import numpy as np
import pandas as pd

_EMPTY_COLUMNS = [
    "gene", "n_cohorts_present", "n_cohorts_concordant", "n_cohorts_concordant_up", "n_cohorts_concordant_down",
    "consensus_direction", "direction_conflict", "concordant_cohorts", "mean_rna_log2fc", "mean_prot_log2fc",
    "mean_spearman_tumor", "cross_cancer_score", "cross_cancer_label",
]


def aggregate_cross_cancer(cohort_integrations: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Aggregate concordant DE genes across any N cohorts, requiring agreement in DIRECTION.

    A gene that is concordant-Up in one cohort and concordant-Down in another is not shared biology,
    so support is counted per direction:

    * ``n_cohorts_concordant``  - cohorts concordant in the consensus (majority) direction
    * ``cross_cancer_score``    - (cohorts in majority direction - cohorts in opposite direction) / N, floored at 0
    * ``direction_conflict``    - True if the gene is concordant in opposite directions in different cohorts
    """
    n_cohorts = len(cohort_integrations)
    if n_cohorts == 0:
        raise ValueError("cohort_integrations cannot be empty.")

    records = []
    for cohort, df in cohort_integrations.items():
        sub = df[["gene", "integration_class", "rna_log2fc", "prot_log2fc", "spearman_r_tumor"]].copy()
        sub["cohort"] = cohort
        sub["is_up"] = sub["integration_class"] == "Concordant Up"
        sub["is_down"] = sub["integration_class"] == "Concordant Down"
        records.append(sub)
    all_df = pd.concat(records, ignore_index=True)

    rows = []
    for gene, g in all_df.groupby("gene", sort=True):
        n_up, n_down = int(g["is_up"].sum()), int(g["is_down"].sum())
        k = max(n_up, n_down)
        conflict = n_up > 0 and n_down > 0
        if n_up > n_down:
            direction, cohorts = "Up", g.loc[g["is_up"], "cohort"]
        elif n_down > n_up:
            direction, cohorts = "Down", g.loc[g["is_down"], "cohort"]
        elif k > 0:
            direction, cohorts = "Conflict", g.loc[g["is_up"] | g["is_down"], "cohort"]
        else:
            direction, cohorts = "None", g["cohort"].iloc[0:0]

        if k == 0:
            label = "Not Concordant DE"
        elif direction == "Conflict":
            label = "Direction-Conflict"
        elif k == n_cohorts and n_cohorts >= 2:
            label = "Shared Pan-Cancer"
        elif k >= 2:
            label = "Multi-Cancer"
        else:
            label = "Cancer-Specific"

        rows.append({
            "gene": gene,
            "n_cohorts_present": int(g["cohort"].nunique()),
            "n_cohorts_concordant": k,
            "n_cohorts_concordant_up": n_up,
            "n_cohorts_concordant_down": n_down,
            "consensus_direction": direction,
            "direction_conflict": conflict,
            "concordant_cohorts": ",".join(sorted(cohorts)),
            "mean_rna_log2fc": g["rna_log2fc"].mean(),
            "mean_prot_log2fc": g["prot_log2fc"].mean(),
            "mean_spearman_tumor": g["spearman_r_tumor"].mean(),
            "cross_cancer_score": max(0, abs(n_up - n_down)) / float(n_cohorts),
            "cross_cancer_label": label,
        })

    summary = pd.DataFrame(rows, columns=_EMPTY_COLUMNS)
    summary["_abs_prot"] = summary["mean_prot_log2fc"].abs().fillna(0.0)
    summary = summary.sort_values(
        ["cross_cancer_score", "_abs_prot", "gene"], ascending=[False, False, True], kind="mergesort"
    ).drop(columns="_abs_prot")
    return summary.reset_index(drop=True)


def leave_one_out_cross_cancer(cohort_integrations: Dict[str, pd.DataFrame], cohort: str) -> pd.DataFrame:
    """Cross-cancer evidence for `cohort` computed ONLY from the other cohorts.

    Used for per-cohort prioritization so a cohort's own concordance is not counted twice
    (once as `concordance_score`, again as `cross_cancer_score`). Returns an empty frame when there
    are no other cohorts.
    """
    others = {k: v for k, v in cohort_integrations.items() if k != cohort}
    if not others:
        return pd.DataFrame(columns=_EMPTY_COLUMNS)
    return aggregate_cross_cancer(others)
