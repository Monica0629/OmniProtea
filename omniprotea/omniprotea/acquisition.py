"""Data acquisition, schema validation, provenance tracking, and paired demo generation."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List
import warnings
import numpy as np
import pandas as pd


REQUIRED_CLINICAL_COLS = {"sample_id", "patient_id", "sample_type"}
VALID_SAMPLE_TYPES = {"Tumor", "Normal"}

# Case-insensitive label map covering common CPTAC / PDC / TCGA-style spellings.
_SAMPLE_TYPE_ALIASES = {
    "tumor": "Tumor", "tumour": "Tumor", "primary tumor": "Tumor", "primary tumour": "Tumor",
    "cancer": "Tumor", "t": "Tumor",
    "normal": "Normal", "solid tissue normal": "Normal", "adjacent normal": "Normal",
    "normal adjacent": "Normal", "tumor adjacent normal": "Normal", "nat": "Normal",
    "control": "Normal", "n": "Normal",
}

# Matrices are expected on a log2-like scale; values this large suggest raw counts / intensities.
_UNLOGGED_PERCENTILE_LIMIT = 100.0


@dataclass
class CohortData:
    cohort: str
    rna: pd.DataFrame
    protein: pd.DataFrame
    clinical: pd.DataFrame
    provenance: Dict[str, Any]


def normalize_sample_types(values: pd.Series, source: str = "clinical metadata") -> pd.Series:
    """Map free-text sample labels onto {"Tumor", "Normal"}; raise on anything unrecognised or missing."""
    if values.isna().any():
        n_missing = int(values.isna().sum())
        raise ValueError(f"{n_missing} sample(s) have an empty sample_type in {source}; expected Tumor/Normal")
    mapped = values.astype(str).str.strip().str.lower().map(_SAMPLE_TYPE_ALIASES)
    bad = sorted(set(values.astype(str)[mapped.isna()]))
    if bad:
        raise ValueError(f"Invalid sample_type values {bad} in {source}; expected Tumor/Normal (or a known alias)")
    return mapped


def _validate_matrix(df: pd.DataFrame, name: str, path: Path) -> pd.DataFrame:
    if df.empty:
        raise ValueError(f"{name} matrix is empty: {path}")
    if df.index.name is None:
        df.index.name = "gene"
    try:
        df = df.astype(float)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{name} matrix contains non-numeric values: {path} ({exc})") from exc
    if df.columns.duplicated().any():
        dupes = sorted(set(df.columns[df.columns.duplicated()]))
        raise ValueError(f"{name} matrix has duplicated sample columns {dupes[:5]}: {path}")
    finite = df.to_numpy()[np.isfinite(df.to_numpy())]
    if finite.size and np.percentile(finite, 99) > _UNLOGGED_PERCENTILE_LIMIT:
        warnings.warn(
            f"{name} matrix {path} has very large values (99th percentile > {_UNLOGGED_PERCENTILE_LIMIT:g}); "
            "OmniProtea expects log2-transformed data, so log2FC values will be wrong on raw counts/intensities.",
            UserWarning,
            stacklevel=3,
        )
    return df


def load_cohort(cohort: str, data_dir: str | Path) -> CohortData:
    """Load RNA, protein, and clinical CSV files for a cohort with strict validation."""
    cohort_dir = Path(data_dir) / cohort
    if not cohort_dir.exists():
        raise FileNotFoundError(f"Cohort directory not found: {cohort_dir}")

    rna_path = cohort_dir / "rna_expression.csv"
    prot_path = cohort_dir / "protein_abundance.csv"
    clin_path = cohort_dir / "clinical_metadata.csv"

    for p in (rna_path, prot_path, clin_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing required input file: {p}")

    rna = _validate_matrix(pd.read_csv(rna_path, index_col=0), "RNA", rna_path)
    protein = _validate_matrix(pd.read_csv(prot_path, index_col=0), "Protein", prot_path)
    clinical = pd.read_csv(clin_path)

    missing_cols = REQUIRED_CLINICAL_COLS - set(clinical.columns)
    if missing_cols:
        raise ValueError(f"Clinical metadata missing required columns {missing_cols}: {clin_path}")

    clinical["sample_id"] = clinical["sample_id"].astype(str)
    clinical["patient_id"] = clinical["patient_id"].astype(str)
    clinical["sample_type"] = normalize_sample_types(clinical["sample_type"], source=str(clin_path))

    prov_path = cohort_dir / "provenance.json"
    if prov_path.exists():
        provenance = json.loads(prov_path.read_text(encoding="utf-8"))
    else:
        provenance = {
            "cohort": cohort,
            "source": "user_supplied_csv",
            "data_dir": str(cohort_dir.resolve()),
            "loaded_at_utc": datetime.now(timezone.utc).isoformat(),
        }

    return CohortData(
        cohort=cohort,
        rna=rna,
        protein=protein,
        clinical=clinical,
        provenance=provenance,
    )


_INPUT_FILES = ("rna_expression.csv", "protein_abundance.csv", "clinical_metadata.csv")


def _assert_safe_to_overwrite(cohort_dir: Path) -> None:
    """Allow overwriting only empty folders or folders whose provenance marks them as synthetic demo data."""
    if not any((cohort_dir / f).exists() for f in _INPUT_FILES):
        return
    prov_path = cohort_dir / "provenance.json"
    try:
        is_synthetic = bool(json.loads(prov_path.read_text(encoding="utf-8")).get("is_synthetic"))
    except (OSError, ValueError):
        is_synthetic = False
    if not is_synthetic:
        raise FileExistsError(
            f"Refusing to generate demo data into {cohort_dir}: it already contains input files that are not "
            "marked as synthetic in provenance.json. Use an empty --input-dir for --demo runs."
        )


def generate_synthetic_demo_data(
    output_dir: str | Path,
    cohorts: List[str] | None = None,
    n_patients: int = 24,
    n_background_genes: int = 220,
    seed: int = 42,
) -> Path:
    """Generate realistic patient-paired synthetic cohorts (for smoke/pipeline verification only).

    Refuses to write into a cohort folder that already holds data not marked as synthetic, so that
    ``--demo`` can never silently replace real input files.
    """
    out = Path(output_dir)
    cohorts = cohorts or ["BRCA", "COAD", "OV"]
    for cohort in cohorts:
        _assert_safe_to_overwrite(out / cohort)
    out.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)

    # Real oncology symbols + realistic background + edge-case symbols (e.g. AC012345.1, HLA-A)
    core_up = ["MKI67", "TOP2A", "CDK1", "CCNB1", "AURKA", "BIRC5", "CDC20", "UBE2C"]
    brca_up = ["ERBB2", "GRB7", "ESR1", "FOXA1", "GATA3"]
    core_down = ["ADIPOQ", "PLIN1", "FABP4", "CD36", "LPL", "PPARG"]
    discordant_genes = ["STAT1", "ISG15", "MX1", "HLA-A", "B2M", "AC012345.1"]
    bg_genes = [f"GENE{i:04d}" for i in range(1, n_background_genes + 1)]
    all_genes = list(dict.fromkeys(core_up + brca_up + core_down + discordant_genes + bg_genes))

    for c_idx, cohort in enumerate(cohorts):
        c_dir = out / cohort
        c_dir.mkdir(parents=True, exist_ok=True)
        c_rng = np.random.default_rng(seed + c_idx * 101)

        sample_ids: List[str] = []
        patient_ids: List[str] = []
        sample_types: List[str] = []
        batches: List[str] = []

        # Create one paired Tumor + Normal sample per patient
        for p in range(1, n_patients + 1):
            pid = f"{cohort}_P{p:03d}"
            batch = f"B{(p % 3) + 1}"
            for stype, suffix in (("Normal", "N"), ("Tumor", "T")):
                sample_ids.append(f"{pid}_{suffix}")
                patient_ids.append(pid)
                sample_types.append(stype)
                batches.append(batch)

        n_samples = len(sample_ids)
        n_genes = len(all_genes)

        # Patient baseline + batch offset + noise
        patient_effects = {f"{cohort}_P{p:03d}": c_rng.normal(0, 0.4, size=n_genes) for p in range(1, n_patients + 1)}
        batch_offsets = {"B1": 0.0, "B2": 0.35, "B3": -0.25}

        rna_mat = np.zeros((n_genes, n_samples), dtype=float)
        prot_mat = np.zeros((n_genes, n_samples), dtype=float)

        is_tumor = np.array([s == "Tumor" for s in sample_types])

        for j, (sid, pid, stype, batch) in enumerate(zip(sample_ids, patient_ids, sample_types, batches)):
            base = patient_effects[pid]
            b_off = batch_offsets[batch]
            shared_bio = c_rng.normal(0, 0.65, size=n_genes) if stype == "Tumor" else c_rng.normal(0, 0.35, size=n_genes)
            rna_mat[:, j] = 8.0 + base + b_off + shared_bio + c_rng.normal(0, 0.35, size=n_genes)
            prot_mat[:, j] = 0.0 + 0.5 * base + b_off + 0.6 * shared_bio + c_rng.normal(0, 0.45, size=n_genes)

        # Inject cohort-aware biological signals
        gene_to_idx = {g: i for i, g in enumerate(all_genes)}
        for g in core_up:
            idx = gene_to_idx[g]
            rna_mat[idx, is_tumor] += 2.2
            prot_mat[idx, is_tumor] += 1.9
        if cohort == "BRCA":
            for g in brca_up:
                idx = gene_to_idx[g]
                rna_mat[idx, is_tumor] += 2.4
                prot_mat[idx, is_tumor] += 2.1
        for g in core_down:
            idx = gene_to_idx[g]
            rna_mat[idx, is_tumor] -= 2.1
            prot_mat[idx, is_tumor] -= 1.8
        for g in discordant_genes:
            idx = gene_to_idx[g]
            rna_mat[idx, is_tumor] += 1.9
            # Protein does NOT follow RNA (post-transcriptional buffering)
            prot_mat[idx, is_tumor] += c_rng.normal(0, 0.15, size=int(is_tumor.sum()))

        # Inject ~3% random missingness in protein matrix
        miss_mask = c_rng.random(prot_mat.shape) < 0.03
        prot_mat[miss_mask] = np.nan

        rna_df = pd.DataFrame(rna_mat, index=all_genes, columns=sample_ids)
        rna_df.index.name = "gene"
        prot_df = pd.DataFrame(prot_mat, index=all_genes, columns=sample_ids)
        prot_df.index.name = "gene"
        clin_df = pd.DataFrame({
            "sample_id": sample_ids,
            "patient_id": patient_ids,
            "sample_type": sample_types,
            "batch": batches,
        })

        rna_df.to_csv(c_dir / "rna_expression.csv")
        prot_df.to_csv(c_dir / "protein_abundance.csv")
        clin_df.to_csv(c_dir / "clinical_metadata.csv", index=False)

        prov = {
            "cohort": cohort,
            "source": "synthetic_demo_paired",
            "is_synthetic": True,
            "n_patients": n_patients,
            "n_samples": n_samples,
            "n_genes": n_genes,
            "seed": seed + c_idx * 101,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "warning": "Synthetic demo data for pipeline verification only; not real patient biology.",
        }
        (c_dir / "provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")

    return out
