"""Module 7b: Pathway enrichment (offline Fisher ORA + optional Enrichr/STRING helpers)."""

from __future__ import annotations

from typing import Dict, List, Set

import pandas as pd
from scipy.stats import fisher_exact

from omniprotea.differential import benjamini_hochberg


# Compact curated hallmark/Reactome-style gene sets for deterministic offline enrichment
CURATED_PATHWAYS: Dict[str, Set[str]] = {
    "Cell Cycle & Mitotic Progression": {
        "MKI67", "TOP2A", "CDK1", "AURKA", "BIRC5", "CCNB1", "PCNA", "MCM2", "UBE2C", "PLK1", "CCND1", "RB1"
    },
    "Lipid Metabolism & Adipogenesis": {
        "ADH1B", "CAV1", "FABP4", "LPL", "PPARG", "PDK4"
    },
    "Hormone Receptor & Luminal Breast Signaling": {
        "ERBB2", "ESR1", "GATA3", "FOXA1", "PGR", "KRT19"
    },
    "Intestinal Epithelial & Colorectal Differentiation": {
        "CDX2", "CEACAM5", "EPCAM", "REG4", "MUC2", "CLDN3", "APC", "CTNNB1"
    },
    "Mullerian & Ovarian Epithelial Markers": {
        "PAX8", "WT1", "MUC16", "WFDC2", "FOLR1", "CLDN4"
    },
    "Hypoxia, Angiogenesis & Post-Transcriptional Regulation": {
        "MYC", "HIF1A", "VEGFA", "MDM2", "BCL2", "STAT3", "AKT1"
    },
    "Glycolysis & Central Carbon Metabolism": {
        "GAPDH", "PGK1", "LDHA", "PKM", "ENO1", "ALDOA"
    },
    "DNA Repair & Tumor Suppressor Pathways": {
        "TP53", "PTEN", "RB1", "BRCA1", "BRCA2", "SMAD4"
    },
}


def run_offline_enrichment(
    candidate_genes: List[str],
    background_genes: List[str],
    pathways: Dict[str, Set[str]] | None = None,
) -> pd.DataFrame:
    """Run deterministic one-sided Fisher's exact over-representation analysis."""
    gene_sets = pathways or CURATED_PATHWAYS
    cand_set = {g.upper() for g in candidate_genes}
    bg_set = {g.upper() for g in background_genes} | cand_set

    records = []
    for pathway_name, p_genes in gene_sets.items():
        p_in_bg = p_genes & bg_set
        if not p_in_bg:
            continue
        overlap = cand_set & p_in_bg
        a = len(overlap)
        b = len(cand_set - p_in_bg)
        c = len(p_in_bg - cand_set)
        d = len(bg_set - (cand_set | p_in_bg))

        _, p_val = fisher_exact([[a, b], [c, d]], alternative="greater")
        records.append(
            {
                "pathway": pathway_name,
                "overlap_count": a,
                "pathway_size_in_bg": len(p_in_bg),
                "overlap_genes": ", ".join(sorted(overlap)),
                "p_value": float(p_val),
            }
        )

    if not records:
        return pd.DataFrame(columns=["pathway", "overlap_count", "pathway_size_in_bg", "overlap_genes", "p_value", "adj_p_value"])

    df = pd.DataFrame(records)
    df["adj_p_value"] = benjamini_hochberg(df["p_value"].to_numpy())
    return df.sort_values(["adj_p_value", "p_value"]).reset_index(drop=True)


def build_string_db_url(genes: List[str], species: int = 9606) -> str:
    """Build a direct STRING-DB interaction network URL for a candidate gene list."""
    cleaned = [g.strip().upper() for g in genes if g.strip()][:50]
    identifiers = "%0d".join(cleaned)
    return f"https://string-db.org/cgi/network?identifiers={identifiers}&species={species}"
