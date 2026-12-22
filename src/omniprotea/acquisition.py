"""Module 1: Data acquisition, provenance tracking, and deterministic demo data generation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from omniprotea.config import COHORT_LABELS


@dataclass
class DatasetProvenance:
    """Metadata describing dataset origin, platform, and citation."""

    cohort: str
    cancer_name: str
    source: str
    version: str
    rna_platform: str
    proteomics_platform: str
    citation: str
    is_synthetic_demo: bool = False
    loaded_at_utc: str = ""

    def to_dict(self) -> Dict[str, object]:
        data = asdict(self)
        if not data["loaded_at_utc"]:
            data["loaded_at_utc"] = datetime.now(timezone.utc).isoformat()
        return data


@dataclass
class CohortBundle:
    """Container holding raw RNA, protein, clinical metadata, and provenance."""

    cohort: str
    rna: pd.DataFrame
    protein: pd.DataFrame
    clinical: pd.DataFrame
    provenance: DatasetProvenance


def load_cohort(cohort: str, data_dir: Path | str) -> CohortBundle:
    """Load RNA-seq, proteomics, clinical metadata, and provenance for a cohort.

    Expected directory structure:
        <data_dir>/<cohort>/rna_expression.csv
        <data_dir>/<cohort>/protein_abundance.csv
        <data_dir>/<cohort>/clinical_metadata.csv
        <data_dir>/<cohort>/provenance.json (optional)
    """
    cohort_code = cohort.upper()
    cohort_dir = Path(data_dir) / cohort_code
    if not cohort_dir.exists():
        raise FileNotFoundError(
            f"Cohort directory not found: {cohort_dir}. "
            f"Run scripts/generate_demo_data.py or place real CPTAC/TCGA matrices in {cohort_dir}."
        )

    rna_path = cohort_dir / "rna_expression.csv"
    prot_path = cohort_dir / "protein_abundance.csv"
    clin_path = cohort_dir / "clinical_metadata.csv"

    for p in (rna_path, prot_path, clin_path):
        if not p.exists():
            raise FileNotFoundError(f"Required cohort file missing: {p}")

    rna = pd.read_csv(rna_path, index_col=0)
    protein = pd.read_csv(prot_path, index_col=0)
    clinical = pd.read_csv(clin_path)

    prov_path = cohort_dir / "provenance.json"
    if prov_path.exists():
        raw_prov = json.loads(prov_path.read_text(encoding="utf-8"))
        provenance = DatasetProvenance(
            cohort=cohort_code,
            cancer_name=raw_prov.get("cancer_name", COHORT_LABELS.get(cohort_code, cohort_code)),
            source=raw_prov.get("source", "User-provided"),
            version=raw_prov.get("version", "unspecified"),
            rna_platform=raw_prov.get("rna_platform", "RNA-seq"),
            proteomics_platform=raw_prov.get("proteomics_platform", "MS Proteomics"),
            citation=raw_prov.get("citation", "Not specified"),
            is_synthetic_demo=bool(raw_prov.get("is_synthetic_demo", False)),
            loaded_at_utc=datetime.now(timezone.utc).isoformat(),
        )
    else:
        provenance = DatasetProvenance(
            cohort=cohort_code,
            cancer_name=COHORT_LABELS.get(cohort_code, cohort_code),
            source="Local CSV",
            version="unspecified",
            rna_platform="RNA-seq",
            proteomics_platform="MS Proteomics",
            citation="User-supplied dataset",
            is_synthetic_demo=False,
            loaded_at_utc=datetime.now(timezone.utc).isoformat(),
        )

    return CohortBundle(
        cohort=cohort_code,
        rna=rna,
        protein=protein,
        clinical=clinical,
        provenance=provenance,
    )


def generate_synthetic_demo_cohorts(
    output_dir: Path | str,
    cohorts: Optional[List[str]] = None,
    n_tumor: int = 24,
    n_normal: int = 12,
    seed: int = 42,
) -> Dict[str, Path]:
    """Generate deterministic synthetic BRCA, COAD, and OV proteogenomics cohorts.

    These datasets are strictly synthetic test fixtures for verifying the pipeline
    and dashboard before loading real CPTAC/PDC/TCGA matrices.
    """
    cohorts = cohorts or ["BRCA", "COAD", "OV"]
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    # Curated cancer-relevant gene symbols (shared + cancer-specific + discordant + housekeeping)
    shared_concordant_up = [
        "MKI67", "TOP2A", "CDK1", "AURKA", "BIRC5", "CCNB1", "PCNA", "MCM2", "UBE2C", "PLK1"
    ]
    shared_concordant_down = [
        "ADH1B", "CAV1", "FABP4", "LPL", "PPARG", "PDK4"
    ]
    cancer_specific = {
        "BRCA": ["ERBB2", "ESR1", "GATA3", "FOXA1", "PGR", "KRT19"],
        "COAD": ["CDX2", "CEACAM5", "EPCAM", "REG4", "MUC2", "CLDN3"],
        "OV": ["PAX8", "WT1", "MUC16", "WFDC2", "FOLR1", "CLDN4"],
    }
    discordant_genes = [
        "MYC", "HIF1A", "VEGFA", "MDM2", "CCND1", "BCL2", "STAT3", "AKT1"
    ]
    background_genes = [
        "ACTB", "GAPDH", "TUBA1B", "HSP90AA1", "EEF1A1", "RPLP0", "RPS18", "B2M",
        "HPRT1", "PPIA", "GUSB", "TBP", "YWHAZ", "SDHA", "UBC", "PGK1",
        "LDHA", "PKM", "ENO1", "ALDOA", "VIM", "FN1", "COL1A1", "MMP9",
        "TP53", "PTEN", "RB1", "BRCA1", "BRCA2", "PIK3CA", "KRAS", "BRAF",
        "EGFR", "MET", "FGFR1", "JAK2", "NOTCH1", "CTNNB1", "APC", "SMAD4",
    ]

    all_genes = (
        shared_concordant_up
        + shared_concordant_down
        + sorted({g for gl in cancer_specific.values() for g in gl})
        + discordant_genes
        + background_genes
    )
    # Deduplicate preserving order
    seen = set()
    genes = [g for g in all_genes if not (g in seen or seen.add(g))]

    written: Dict[str, Path] = {}
    for idx, cohort in enumerate(cohorts):
        rng = np.random.default_rng(seed + idx * 101)
        cohort_dir = out_root / cohort
        cohort_dir.mkdir(parents=True, exist_ok=True)

        n_total = n_tumor + n_normal
        sample_ids = [f"{cohort}_T{i:02d}" for i in range(1, n_tumor + 1)] + [
            f"{cohort}_N{i:02d}" for i in range(1, n_normal + 1)
        ]
        patient_ids = [f"{cohort}_P{i:02d}" for i in range(1, n_tumor + 1)] + [
            f"{cohort}_P{i:02d}" for i in range(1, n_normal + 1)
        ]
        sample_types = ["Tumor"] * n_tumor + ["Normal"] * n_normal
        stages = list(rng.choice(["Stage I", "Stage II", "Stage III"], size=n_tumor)) + ["Normal"] * n_normal
        batches = list(rng.choice(["Batch_1", "Batch_2"], size=n_total))

        clinical = pd.DataFrame(
            {
                "sample_id": sample_ids,
                "patient_id": patient_ids,
                "sample_type": sample_types,
                "stage": stages,
                "batch": batches,
            }
        )

        is_tumor = np.array([1.0 if s == "Tumor" else 0.0 for s in sample_types])
        rna_mat = np.zeros((len(genes), n_total), dtype=float)
        prot_mat = np.zeros((len(genes), n_total), dtype=float)

        cohort_spec_set = set(cancer_specific.get(cohort, []))

        for g_i, gene in enumerate(genes):
            baseline_rna = rng.uniform(5.0, 9.0)
            baseline_prot = rng.uniform(-0.5, 0.5)
            latent = rng.normal(0.0, 0.65, size=n_total)

            if gene in shared_concordant_up:
                effect_rna = rng.uniform(1.6, 2.8)
                effect_prot = rng.uniform(1.4, 2.5)
                rna_vals = baseline_rna + effect_rna * is_tumor + latent + rng.normal(0, 0.35, n_total)
                prot_vals = baseline_prot + effect_prot * is_tumor + 0.85 * latent + rng.normal(0, 0.35, n_total)
            elif gene in shared_concordant_down:
                effect_rna = -rng.uniform(1.5, 2.4)
                effect_prot = -rng.uniform(1.3, 2.2)
                rna_vals = baseline_rna + effect_rna * is_tumor + latent + rng.normal(0, 0.35, n_total)
                prot_vals = baseline_prot + effect_prot * is_tumor + 0.85 * latent + rng.normal(0, 0.35, n_total)
            elif gene in cohort_spec_set:
                effect_rna = rng.uniform(1.8, 3.0)
                effect_prot = rng.uniform(1.6, 2.7)
                rna_vals = baseline_rna + effect_rna * is_tumor + latent + rng.normal(0, 0.35, n_total)
                prot_vals = baseline_prot + effect_prot * is_tumor + 0.85 * latent + rng.normal(0, 0.35, n_total)
            elif gene in discordant_genes:
                # RNA goes up strongly in tumor, while protein is flat or post-transcriptionally buffered/down
                effect_rna = rng.uniform(1.5, 2.3)
                effect_prot = -rng.uniform(0.6, 1.3)
                rna_vals = baseline_rna + effect_rna * is_tumor + latent + rng.normal(0, 0.35, n_total)
                prot_vals = baseline_prot + effect_prot * is_tumor - 0.55 * latent + rng.normal(0, 0.40, n_total)
            else:
                # Weak or modest background variation
                effect_rna = rng.normal(0.0, 0.35)
                effect_prot = rng.normal(0.0, 0.35)
                rna_vals = baseline_rna + effect_rna * is_tumor + 0.5 * latent + rng.normal(0, 0.55, n_total)
                prot_vals = baseline_prot + effect_prot * is_tumor + 0.3 * latent + rng.normal(0, 0.55, n_total)

            rna_mat[g_i] = rna_vals
            prot_mat[g_i] = prot_vals

        # Inject realistic low-level missingness in proteomics (~4%)
        miss_mask = rng.random(prot_mat.shape) < 0.04
        prot_mat[miss_mask] = np.nan

        rna_df = pd.DataFrame(np.round(rna_mat, 4), index=genes, columns=sample_ids)
        rna_df.index.name = "gene_symbol"
        prot_df = pd.DataFrame(np.round(prot_mat, 4), index=genes, columns=sample_ids)
        prot_df.index.name = "gene_symbol"

        rna_df.to_csv(cohort_dir / "rna_expression.csv")
        prot_df.to_csv(cohort_dir / "protein_abundance.csv")
        clinical.to_csv(cohort_dir / "clinical_metadata.csv", index=False)

        prov = {
            "cohort": cohort,
            "cancer_name": COHORT_LABELS.get(cohort, cohort),
            "source": "OmniProtea Synthetic Demo Generator (Non-Clinical)",
            "version": "demo-v0.1",
            "rna_platform": "Simulated log2 RNA-seq expression",
            "proteomics_platform": "Simulated log2 TMT-MS relative protein abundance",
            "citation": "Synthetic test data for software verification only.",
            "is_synthetic_demo": True,
        }
        (cohort_dir / "provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
        written[cohort] = cohort_dir

    return written
