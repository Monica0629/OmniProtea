# OmniProtea

**An ML-Powered Pan-Cancer Proteogenomics Discovery Platform**  
*Connecting RNA and protein evidence to discover cancer-associated molecular signatures.*

Repository: `https://github.com/Monica0629/OmniProtea`

---

## Overview

OmniProtea is a modular, reproducible Python platform that integrates cancer transcriptomics (RNA-seq) and proteomics data across multiple cancer types. It is designed to help experimental and computational cancer biologists:

- Standardise gene and protein identifiers and align **matched patient-level** RNA and protein measurements.
- Run **differential expression** (Tumour vs Normal) with Benjamini–Hochberg FDR control.
- Quantify **RNA–protein correlations** (Pearson and Spearman) to separate **concordant** from **discordant** molecular signatures.
- Apply **machine learning** (PCA, hierarchical clustering, and cross-validated Random Forest with sample-size guardrails and optional SHAP interpretation).
- Perform **cross-cancer comparisons** (shared vs cancer-specific signatures).
- Rank candidates using a **transparent, explainable evidence-based scoring framework**.
- Explore results and download CSV tables and reports via an interactive **Streamlit dashboard**.

> **Scientific Note:** Included demo datasets in `data/sample/` are **synthetic** data generated strictly for software testing and demonstration. High candidate scores represent computational hypotheses—not proof of biological causality, cancer-driver status, or therapeutic efficacy.

---

## Project Structure

```text
OmniProtea/
├── app/
│   └── dashboard.py              # Module 8: Interactive Streamlit dashboard
├── config/
│   └── cancers.yaml              # Cohort registry & default statistical thresholds
├── data/
│   ├── raw/                      # Place downloaded CPTAC/PDC/TCGA matrices here
│   ├── processed/                # Pipeline outputs (CSV tables & JSON summaries)
│   └── sample/                   # Deterministic synthetic demo cohorts (BRCA, COAD, OV)
├── notebooks/
│   └── 01_quickstart_exploration.ipynb
├── scripts/
│   └── generate_demo_data.py     # Regenerate synthetic demo cohorts
├── src/omniprotea/
│   ├── config.py                 # Paths & default parameters
│   ├── acquisition.py            # Module 1: Data loading & provenance tracking
│   ├── preprocessing.py          # Module 2: QC, ID standardisation, matched-patient alignment
│   ├── differential.py           # Module 3: Tumour vs Normal DE + BH-FDR
│   ├── integration.py            # Module 4: Matched-sample RNA–protein correlation
│   ├── ml_analysis.py            # Module 5: PCA, clustering, CV Random Forest, SHAP
│   ├── cross_cancer.py           # Module 6: Shared vs cancer-specific comparisons
│   ├── prioritization.py         # Module 7: Explainable multi-evidence candidate ranking
│   ├── enrichment.py             # Pathway enrichment (Fisher/Enrichr) & STRING links
│   ├── reporting.py              # CSV & Markdown/HTML report export
│   └── pipeline.py               # End-to-end CLI pipeline runner
├── tests/                        # pytest unit & integration tests
├── pyproject.toml
└── requirements.txt
```

---

## Quickstart in VS Code

### 1. Clone or open your GitHub repository

```bash
git clone https://github.com/Monica0629/OmniProtea.git
cd OmniProtea
```

*(If you extracted this starter archive directly, move its contents into your cloned `OmniProtea` folder.)*

### 2. Create a virtual environment and install dependencies

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

### 3. Run the test suite

```bash
pytest
```

### 4. Run the end-to-end analysis pipeline on demo cohorts

```bash
python -m omniprotea.pipeline --cohorts BRCA COAD OV --data-dir data/sample --output-dir data/processed
```

### 5. Launch the interactive Streamlit dashboard

```bash
streamlit run app/dashboard.py
```

### 6. Push to GitHub

```bash
git add .
git commit -m "Initial OmniProtea proteogenomics platform setup"
git branch -M main
git push -u origin main
```

---

## Using Real CPTAC / PDC / TCGA Data

Place your cohort files in `data/raw/<COHORT>/` following `data/raw/README.md`, then run:

```bash
python -m omniprotea.pipeline --cohorts BRCA COAD OV --data-dir data/raw --output-dir data/processed
```

---

## License

MIT License — see `LICENSE`.
