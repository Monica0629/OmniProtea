#!/usr/bin/env bash
set -euo pipefail
# One-command bash wrapper for OmniProtea (runs from any directory)
cd "$(dirname "$0")"
python3 run_all.py --demo --output-dir artifacts_prod --run-retrain-cycle "$@"
