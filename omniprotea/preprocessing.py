"""Preprocessing: safe gene-symbol cleaning, missingness filtering, median centering, batch adjustment."""
from __future__ import annotations

import re
import warnings
import numpy as np
import pandas as pd

from omniprotea.acquisition import CohortData

# Only strip version suffix on Ensembl IDs (ENSG..., ENST..., ENSP...), NEVER on symbols like AC012345.1
_ENSEMBL_VERSION_RE = re.compile(r"^(ENS[A-Z]*[GTP]\d+)\.\d+$")


def clean_gene_symbol(symbol: str) -> str:
    """Clean whitespace and strip Ensembl version suffixes while preserving valid dotted symbols."""
    s = str(symbol).strip()
    m = _ENSEMBL_VERSION_RE.match(s)
    if m:
        return m.group(1)
    return s


def _clean_matrix(df: pd.DataFrame, max_missing_fraction: float) -> pd.DataFrame:
    cleaned = df.copy()
    cleaned.index = [clean_gene_symbol(g) for g in cleaned.index]
    cleaned.index.name = "gene"
    # Deduplicate by taking median across duplicate symbols if any
    if cleaned.index.duplicated().any():
        cleaned = cleaned.groupby(level=0).median()
    # Filter high-missingness genes
    miss_frac = cleaned.isna().mean(axis=1)
    cleaned = cleaned.loc[miss_frac <= max_missing_fraction].copy()
    return cleaned


def _median_center_samples(df: pd.DataFrame) -> pd.DataFrame:
    medians = df.median(axis=0, skipna=True)
    return df.sub(medians, axis=1)


def batch_confounded_with_sample_type(clinical: pd.DataFrame) -> bool:
    """True when some batch contains only one sample_type while several sample types exist overall."""
    if "batch" not in clinical.columns or "sample_type" not in clinical.columns:
        return False
    sub = clinical.dropna(subset=["batch", "sample_type"])
    if sub["sample_type"].nunique() < 2 or sub["batch"].nunique() < 2:
        return False
    return bool((sub.groupby("batch")["sample_type"].nunique() < 2).any())


def _correct_batch_effects(df: pd.DataFrame, clinical: pd.DataFrame) -> pd.DataFrame:
    """Remove per-batch, per-gene location shifts WITHOUT removing the tumour/normal difference.

    Each gene is first centred within its sample_type group; the per-batch median of those residuals
    is the batch effect, which is then subtracted. Estimating batch effects on group-centred data means
    biology is not mistaken for batch when batch and sample_type overlap. If a batch holds a single
    sample_type, its effect is not separable from biology and is (correctly) left uncorrected.
    """
    if "batch" not in clinical.columns:
        return df
    meta = clinical.set_index("sample_id").reindex(df.columns)
    batches = meta["batch"]
    if batches.nunique(dropna=True) < 2:
        return df

    if "sample_type" in meta.columns and meta["sample_type"].notna().any():
        group_labels = meta["sample_type"]
    else:
        group_labels = pd.Series("all", index=df.columns)

    residual = df.copy()
    for _, g_cols in group_labels.groupby(group_labels).groups.items():
        residual[list(g_cols)] = df[list(g_cols)].sub(df[list(g_cols)].median(axis=1, skipna=True), axis=0)

    corrected = df.copy()
    for _, b_cols in batches.groupby(batches).groups.items():
        b_cols = list(b_cols)
        if len(b_cols) < 2:
            continue
        shift = residual[b_cols].median(axis=1, skipna=True).fillna(0.0)
        corrected[b_cols] = df[b_cols].sub(shift, axis=0)
    return corrected


def preprocess_cohort(
    data: CohortData,
    max_missing_fraction: float = 0.30,
    median_center: bool = True,
    correct_batch: bool = True,
) -> CohortData:
    """Align samples, clean symbols safely, filter missing values, center, and batch-adjust."""
    common_samples = sorted(
        set(data.rna.columns)
        & set(data.protein.columns)
        & set(data.clinical["sample_id"].astype(str))
    )
    if not common_samples:
        raise ValueError(f"No overlapping samples across RNA, protein, and clinical for {data.cohort}")

    clin = data.clinical.copy()
    clin["sample_id"] = clin["sample_id"].astype(str)
    clin = clin[clin["sample_id"].isin(common_samples)].drop_duplicates(subset=["sample_id"])
    clin = clin.set_index("sample_id").loc[common_samples].reset_index()

    rna = _clean_matrix(data.rna[common_samples], max_missing_fraction)
    prot = _clean_matrix(data.protein[common_samples], max_missing_fraction)

    if median_center:
        rna = _median_center_samples(rna)
        prot = _median_center_samples(prot)

    confounded = batch_confounded_with_sample_type(clin)
    if correct_batch:
        if confounded:
            warnings.warn(
                f"[{data.cohort}] batch is confounded with sample_type (some batch contains only one sample type); "
                "batch effects cannot be separated from tumour/normal biology for those batches and are not removed there.",
                UserWarning,
                stacklevel=2,
            )
        rna = _correct_batch_effects(rna, clin)
        prot = _correct_batch_effects(prot, clin)

    prov = dict(data.provenance)
    prov.update({
        "n_aligned_samples": len(common_samples),
        "n_rna_genes_post_qc": int(rna.shape[0]),
        "n_protein_genes_post_qc": int(prot.shape[0]),
        "batch_corrected": bool(correct_batch and "batch" in clin.columns and clin["batch"].nunique() >= 2),
        "batch_confounded_with_sample_type": confounded,
    })

    return CohortData(
        cohort=data.cohort,
        rna=rna,
        protein=prot,
        clinical=clin,
        provenance=prov,
    )
