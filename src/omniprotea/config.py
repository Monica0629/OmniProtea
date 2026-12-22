"""Configuration defaults and project path helpers for OmniProtea."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SAMPLE_DATA_DIR = DATA_DIR / "sample"
REPORTS_DIR = PROJECT_ROOT / "reports"
CONFIG_FILE = PROJECT_ROOT / "config" / "cancers.yaml"


@dataclass
class AnalysisConfig:
    """Deterministic statistical and workflow thresholds."""

    max_missing_fraction: float = 0.30
    fdr_threshold: float = 0.05
    log2fc_threshold: float = 1.0
    concordance_corr_threshold: float = 0.40
    min_matched_samples: int = 10
    min_samples_per_class_ml: int = 8
    random_state: int = 42
    default_cohorts: List[str] = field(default_factory=lambda: ["BRCA", "COAD", "OV"])


COHORT_LABELS: Dict[str, str] = {
    "BRCA": "Breast Invasive Carcinoma",
    "COAD": "Colon Adenocarcinoma",
    "OV": "Ovarian Serous Cystadenocarcinoma",
}
