"""Generate deterministic synthetic BRCA, COAD, and OV demo datasets in data/sample/."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from omniprotea.acquisition import generate_synthetic_demo_cohorts
from omniprotea.config import SAMPLE_DATA_DIR


if __name__ == "__main__":
    written = generate_synthetic_demo_cohorts(SAMPLE_DATA_DIR)
    for cohort, path in written.items():
        print(f"Generated synthetic demo cohort {cohort} -> {path}")
