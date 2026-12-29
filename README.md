# OmniProtea

*Connecting RNA and protein evidence to discover cancer-associated molecular signatures — with patient-paired statistics, leakage-free grouped CV, versioned model weights, and SHA-256 production manifests.*

## Key Features

1. **Patient-paired differential testing:** `differential.py` pairs Tumor and Normal samples by `patient_id` (paired t-test / Wilcoxon signed-rank) when matched pairs exist, falling back to unpaired Welch / Mann-Whitney otherwise. Benjamini-Hochberg FDR is applied per omics layer.
2. **Within-tumour RNA–protein correlation:** `integration.py` computes Pearson and Spearman correlations strictly inside Tumor samples, so a Tumor-vs-Normal mean shift cannot inflate agreement.
3. **No double-counting:** `prioritization.py` scores genes only on biological evidence (RNA DE 25%, Protein DE 30%, Within-Tumour Concordance 30%, Cross-Cancer 15%). ML importance is reported separately as `ml_classifier_support`. Cross-cancer evidence for a cohort is computed **leave-one-out** (from the *other* cohorts), so a cohort's own concordance is never counted twice. With a single cohort the remaining weights are renormalised.
4. **Direction-aware cross-cancer aggregation:** `cross_cancer.py` scales to any number of cohorts. A gene concordant-Up in one cohort and concordant-Down in another is flagged `Direction-Conflict`, never "Shared Pan-Cancer".
5. **Leakage-free ML:** `ml_analysis.py` uses `patient_id`-grouped cross-validation with a runtime zero-overlap assertion; missing values are imputed with **training-fold** medians only, and the same stored medians are applied at inference.
6. **Versioned, integrity-checked model weights:** models are saved as `models/<COHORT>/model_v<N>.joblib` (or `.pkl` without scikit-learn) with `model_v<N>.meta.json` and `latest.meta.json`. The weight file's SHA-256 is **verified before it is loaded**; a modified file is refused. Reusing a saved model on different samples/genes raises a warning (`loaded_existing_stale`).
7. **Batch correction that preserves biology:** per-batch shifts are estimated within each `sample_type`, so tumour/normal differences are not removed, and a warning is raised when a batch contains only one sample type.
8. **Pathway enrichment:** `enrichment.py` loads standard `.gmt` files and tests against the full measured gene background (Fisher's exact test + BH-FDR).
9. **Reproducible runs:** a Markdown report, an HTML report, and `run_manifest.json` (SHA-256 of every output, saved model file and input file) are written on every run.

## Quick Start

```bash
pip install -r requirements.txt && pip install -e ".[dev]"

# Full end-to-end run on synthetic demo data (tests + train + predict + retrain)
python run_all.py --demo --output-dir artifacts_prod --run-retrain-cycle

# Or on real CPTAC/PDC CSVs placed in data/raw/<COHORT>/
python run_all.py --input-dir data/raw --output-dir artifacts_prod --cohorts BRCA COAD OV
```

`run_all.py` can be launched from any directory. `--demo` only writes into an empty folder or one previously generated as synthetic; it refuses to touch folders holding real data.

## Individual CLI Modes

```bash
# Train and save v1 model weights + production artifacts
python -m omniprotea.pipeline --input-dir data/raw --output-dir artifacts_prod --mode train

# Score held-out samples using the saved model weights (never trains)
python -m omniprotea.pipeline --input-dir data/new_cohort --output-dir artifacts_prod --model-dir artifacts_prod/models --mode predict

# Force retrain and bump versioned weights (v1 -> v2)
python -m omniprotea.pipeline --input-dir data/raw --output-dir artifacts_prod --mode retrain

# Launch the Streamlit explorer (pip install -e ".[dashboard]")
streamlit run app/dashboard.py
```

## Input Format

Each cohort folder `data/raw/<COHORT>/` needs `rna_expression.csv` and `protein_abundance.csv` (genes × samples, **log2-scale**) and `clinical_metadata.csv` with `sample_id`, `patient_id`, `sample_type` (optional: `batch`). See `data/raw/README.md`. `sample_type` accepts `Tumor`/`Tumour`/`Primary Tumor` and `Normal`/`Solid Tissue Normal`/`Adjacent Normal` (case-insensitive). Non-numeric values are rejected, and a warning is raised if the data look un-logged.

## Production Artifact Layout

```text
artifacts_prod/
├── run_manifest.json             # Paths + SHA-256 of outputs, saved model files and inputs
├── models/<COHORT>/
│   ├── model_v1.joblib           # Saved model weights (or .pkl fallback)
│   ├── model_v1.meta.json        # CV AUC/F1, backend, SHA-256, data fingerprint, timestamp
│   ├── model_v1.importances.csv
│   └── latest.meta.json
├── tables/                       # Per-cohort DE, integration, enrichment, prioritized targets, cross-cancer
├── predictions/                  # Inference outputs from --mode predict
└── reports/
    ├── summary_report.md
    └── summary_report.html
```

## Notes & Limitations

- `config/pathways.gmt` is a small hand-curated demo set (15 genes per pathway), **not** the official MSigDB/Reactome collections. For real analyses point `paths.pathway_gmt` in `config/cancers.yaml` at a full `.gmt` file.
- `--mode predict` expects labelled samples (`sample_type` present) because the statistical stages also run. Predicting on the cohort a model was trained on is in-sample and is a smoke test, not a performance estimate; the grouped-CV AUC in the report is the honest estimate.
- `--mode train` reuses an existing saved model rather than refitting; use `--mode retrain` to refit.
- Default paths resolve relative to the repository (`config/`, `data/`), so install with `pip install -e .` (editable) rather than a regular `pip install .`.
- The bundled `data/sample/` cohorts are synthetic (see each `provenance.json`); results on them verify the pipeline, not biology.

## Development

```bash
pytest -v          # statistics/null-calibration, pipeline, ML/retrain and regression tests
```

The package version lives in one place: `omniprotea/__init__.py`.
