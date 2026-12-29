#!/usr/bin/env python3
"""One-command master runner: runs tests, trains, predicts, retrains, and builds production artifacts."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import unittest

from omniprotea.pipeline import run_pipeline


def _run_tests(repo_root: Path) -> bool:
    """Run the test suite from the repo root. Returns True on success."""
    print("\n=== Running Full Verification & Null-Calibration Test Suite ===")
    try:
        import pytest  # noqa: F401
    except ImportError:
        loader = unittest.TestLoader()
        suite = loader.discover(str(repo_root / "tests"), pattern="test_*.py", top_level_dir=str(repo_root))
        return unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful()
    cmd = [sys.executable, "-m", "pytest", "-v", str(repo_root / "tests")]
    return subprocess.run(cmd, cwd=repo_root).returncode == 0


def main() -> int:
    parser = argparse.ArgumentParser(description="OmniProtea One-Script Production Runner")
    parser.add_argument("--input-dir", default=None, help="Input directory (e.g. data/raw or data/sample)")
    parser.add_argument("--output-dir", default="artifacts_prod", help="Production artifacts output directory")
    parser.add_argument("--model-dir", default=None, help="Directory for saved model weights (default: <output-dir>/models)")
    parser.add_argument("--cohorts", nargs="+", default=None, help="Cohorts to process (default: from config/cancers.yaml)")
    parser.add_argument("--config", default=None, help="Path to YAML config (default: config/cancers.yaml in the repository)")
    parser.add_argument("--demo", action="store_true", help="Generate paired synthetic demo data before running")
    parser.add_argument("--skip-tests", action="store_true", help="Skip running test suite")
    parser.add_argument("--run-retrain-cycle", action="store_true", help="Also run predict + retrain cycle to verify versioned weights")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent

    if not args.skip_tests:
        if not _run_tests(repo_root):
            print("\nTest suite FAILED - aborting before any production run (use --skip-tests to bypass).", file=sys.stderr)
            return 1

    print("\n=== Running Production Pipeline (mode=train) ===")
    train_res = run_pipeline(
        cohorts=args.cohorts,
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        model_dir=args.model_dir,
        config_path=args.config,
        mode="train",
        use_demo=args.demo,
    )
    print(f"Saved model weights to: {train_res['model_dir']}")

    if args.run_retrain_cycle:
        print("\n=== Running Inference From Saved Weights (mode=predict) ===")
        pred_res = run_pipeline(
            cohorts=args.cohorts,
            input_dir=train_res["input_dir"],
            output_dir=args.output_dir,
            model_dir=args.model_dir,
            config_path=args.config,
            mode="predict",
            use_demo=False,
        )
        print(f"Predictions written under: {pred_res['output_dir'] / 'predictions'}")

        print("\n=== Running Versioned Retrain Cycle (mode=retrain) ===")
        retrain_res = run_pipeline(
            cohorts=args.cohorts,
            input_dir=train_res["input_dir"],
            output_dir=args.output_dir,
            model_dir=args.model_dir,
            config_path=args.config,
            mode="retrain",
            use_demo=False,
        )
        print(f"Retrained models + manifest ready: {retrain_res['reports']['manifest']}")
    else:
        print("\n=== Done! Production manifest:", train_res["reports"]["manifest"], "===")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
