"""Module 2: Data preprocessing, QC, identifier standardisation, and matched-sample alignment."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from omniprotea.acquisition import CohortBundle


@dataclass
class PreprocessingReport:
    """Audit trail of cleaning, deduplication, and sample-matching decisions."""

    cohort: str
    raw_rna_genes: int
    raw_protein_genes: int
    cleaned_rna_genes: int
    cleaned_protein_genes: int
    shared_genes: int
    matched_samples: int
    tumor_samples: int
    normal_samples: int
    rna_missing_rate_before: float
    protein_missing_rate_before: float
    dropped_rna_high_missing: int
    dropped_protein_high_missing: int
    batch_note: str = ""
    warnings: List[str] = field(default_factory=list)


@dataclass
class AlignedCohort:
    """Cleaned and sample-matched RNA, protein, and clinical data for downstream analysis."""

    cohort: str
    rna: pd.DataFrame
    protein: pd.DataFrame
    clinical: pd.DataFrame
    report: PreprocessingReport


def standardize_gene_symbols(df: pd.DataFrame) -> pd.DataFrame:
    """Upper-case, trim whitespace, drop empty IDs, and collapse duplicate gene symbols by mean."""
    cleaned = df.copy()
    cleaned.index = (
        cleaned.index.astype(str)
        .str.strip()
        .str.upper()
        .str.split("|")
        .str[0]
        .str.split(".")
        .str[0]
    )
    cleaned = cleaned[cleaned.index != ""]
    cleaned = cleaned[~cleaned.index.isin(["NAN", "NONE", "NA"])]
    cleaned = cleaned.apply(pd.to_numeric, errors="coerce")
    if cleaned.index.duplicated().any():
        cleaned = cleaned.groupby(level=0).mean()
    return cleaned


def filter_missing_features(
    df: pd.DataFrame, max_missing_fraction: float = 0.30
) -> Tuple[pd.DataFrame, int]:
    """Drop features whose missing-value fraction exceeds max_missing_fraction."""
    missing_frac = df.isna().mean(axis=1)
    keep = missing_frac <= max_missing_fraction
    dropped = int((~keep).sum())
    return df.loc[keep].copy(), dropped


def median_center_samples(df: pd.DataFrame) -> pd.DataFrame:
    """Sample-wise median centering to reduce global loading/scaling shifts."""
    sample_medians = df.median(axis=0, skipna=True)
    global_median = float(sample_medians.median())
    shifts = sample_medians - global_median
    return df.sub(shifts, axis=1)


def preprocess_cohort(
    bundle: CohortBundle,
    max_missing_fraction: float = 0.30,
    apply_median_centering: bool = True,
) -> AlignedCohort:
    """Standardise IDs, filter high-missingness features, and align matched samples."""
    rna_raw = bundle.rna
    prot_raw = bundle.protein
    clinical = bundle.clinical.copy()

    rna_miss_before = float(rna_raw.isna().mean().mean())
    prot_miss_before = float(prot_raw.isna().mean().mean())

    rna = standardize_gene_symbols(rna_raw)
    protein = standardize_gene_symbols(prot_raw)

    # Standardise sample column names
    rna.columns = [str(c).strip() for c in rna.columns]
    protein.columns = [str(c).strip() for c in protein.columns]
    clinical["sample_id"] = clinical["sample_id"].astype(str).str.strip()
    clinical["sample_type"] = clinical["sample_type"].astype(str).str.strip().str.title()

    # Match exact sample IDs across RNA, protein, and clinical metadata
    common_samples = [
        s for s in clinical["sample_id"].tolist() if s in rna.columns and s in protein.columns
    ]
    if not common_samples:
        raise ValueError(
            f"No matched sample_ids found across RNA, protein, and clinical metadata for {bundle.cohort}."
        )

    rna = rna[common_samples]
    protein = protein[common_samples]
    clinical_matched = (
        clinical.drop_duplicates(subset=["sample_id"])
        .set_index("sample_id")
        .loc[common_samples]
        .reset_index()
    )

    rna, dropped_rna = filter_missing_features(rna, max_missing_fraction=max_missing_fraction)
    protein, dropped_prot = filter_missing_features(protein, max_missing_fraction=max_missing_fraction)

    if apply_median_centering:
        rna = median_center_samples(rna)
        protein = median_center_samples(protein)

    shared_genes = sorted(set(rna.index).intersection(protein.index))

    tumor_count = int((clinical_matched["sample_type"] == "Tumor").sum())
    normal_count = int((clinical_matched["sample_type"] == "Normal").sum())

    warnings: List[str] = []
    if normal_count < 3:
        warnings.append(
            f"Only {normal_count} Normal control samples matched; differential expression statistics may be underpowered."
        )
    if bundle.provenance.is_synthetic_demo:
        warnings.append("Synthetic demo dataset active — results are for workflow verification only.")

    batch_note = "No batch column provided."
    if "batch" in clinical_matched.columns:
        batch_counts = clinical_matched["batch"].value_counts().to_dict()
        batch_note = f"Batch distribution recorded (no aggressive batch removal applied by default): {batch_counts}"

    report = PreprocessingReport(
        cohort=bundle.cohort,
        raw_rna_genes=int(rna_raw.shape[0]),
        raw_protein_genes=int(prot_raw.shape[0]),
        cleaned_rna_genes=int(rna.shape[0]),
        cleaned_protein_genes=int(protein.shape[0]),
        shared_genes=len(shared_genes),
        matched_samples=len(common_samples),
        tumor_samples=tumor_count,
        normal_samples=normal_count,
        rna_missing_rate_before=round(rna_miss_before, 4),
        protein_missing_rate_before=round(prot_miss_before, 4),
        dropped_rna_high_missing=dropped_rna,
        dropped_protein_high_missing=dropped_prot,
        batch_note=batch_note,
        warnings=warnings,
    )

    return AlignedCohort(
        cohort=bundle.cohort,
        rna=rna,
        protein=protein,
        clinical=clinical_matched,
        report=report,
    )
