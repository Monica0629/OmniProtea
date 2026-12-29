"""Configuration loader wired directly to config/cancers.yaml."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List
import yaml

from omniprotea import __version__

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PACKAGE_ROOT / "config" / "cancers.yaml"


_REQUIRED_SECTIONS = (
    "project", "paths", "cohorts", "preprocessing", "differential",
    "integration", "ml", "prioritization", "enrichment",
)


@dataclass
class PipelineConfig:
    project_name: str
    version: str
    random_seed: int
    input_dir: Path
    demo_input_dir: Path
    output_dir: Path
    model_dir: Path
    pathway_gmt: Path
    cohorts: Dict[str, Dict[str, Any]]
    preprocessing: Dict[str, Any]
    differential: Dict[str, Any]
    integration: Dict[str, Any]
    ml: Dict[str, Any]
    prioritization: Dict[str, Any]
    enrichment: Dict[str, Any]
    config_path: Path = field(default=DEFAULT_CONFIG_PATH)

    @property
    def default_cohort_list(self) -> List[str]:
        return list(self.cohorts.keys())


def load_config(
    config_path: str | Path | None = None,
    input_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    model_dir: str | Path | None = None,
    pathway_gmt: str | Path | None = None,
) -> PipelineConfig:
    """Load YAML config and apply optional CLI path overrides."""
    cfg_path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not cfg_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    missing = [k for k in _REQUIRED_SECTIONS if not isinstance(raw, dict) or k not in raw]
    if missing:
        raise ValueError(f"Configuration {cfg_path} is missing required section(s): {missing}")

    weights = raw["prioritization"]["weights"]
    weight_sum = sum(float(v) for v in weights.values())
    if abs(weight_sum - 1.0) > 1e-6:
        raise ValueError(f"Prioritization weights must sum to 1.0, got {weight_sum:.4f}")
    if "ml" in weights:
        raise ValueError(
            "ML weight is prohibited inside biological prioritization weights to prevent DE double-counting."
        )

    base = cfg_path.resolve().parent.parent
    paths = raw["paths"]

    def _resolve(override: str | Path | None, default_rel: str) -> Path:
        if override is not None:
            return Path(override).resolve()
        p = Path(default_rel)
        return p.resolve() if p.is_absolute() else (base / p).resolve()

    resolved_out = _resolve(output_dir, paths["output_dir"])
    if model_dir is not None:
        resolved_model = Path(model_dir).resolve()
    elif output_dir is not None:
        # A custom output directory carries its own models so runs stay self-contained.
        resolved_model = (resolved_out / "models").resolve()
    else:
        resolved_model = _resolve(None, paths.get("model_dir", "artifacts_prod/models"))

    return PipelineConfig(
        project_name=raw["project"]["name"],
        version=__version__,  # single source of truth: omniprotea/__init__.py
        random_seed=int(raw["project"]["random_seed"]),
        input_dir=_resolve(input_dir, paths["input_dir"]),
        demo_input_dir=_resolve(None, paths["demo_input_dir"]),
        output_dir=resolved_out,
        model_dir=resolved_model,
        pathway_gmt=_resolve(pathway_gmt, paths["pathway_gmt"]),
        cohorts=raw["cohorts"],
        preprocessing=raw["preprocessing"],
        differential=raw["differential"],
        integration=raw["integration"],
        ml=raw["ml"],
        prioritization=raw["prioritization"],
        enrichment=raw["enrichment"],
        config_path=cfg_path.resolve(),
    )
