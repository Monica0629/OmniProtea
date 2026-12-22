"""Shared pytest fixtures for OmniProtea."""

from pathlib import Path
import pytest

from omniprotea.acquisition import generate_synthetic_demo_cohorts, load_cohort


@pytest.fixture(scope="session")
def demo_data_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    data_dir = tmp_path_factory.mktemp("demo_cohorts")
    generate_synthetic_demo_cohorts(data_dir, cohorts=["BRCA", "COAD", "OV"], seed=42)
    return data_dir


@pytest.fixture(scope="session")
def brca_bundle(demo_data_dir: Path):
    return load_cohort("BRCA", demo_data_dir)
