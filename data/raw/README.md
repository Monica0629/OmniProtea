# Raw Datasets Directory

Place downloaded public cancer proteogenomics matrices here (this folder is gitignored to keep the repository lightweight).

## Expected File Layout per Cancer Cohort

Create one subfolder per cancer code (e.g., `data/raw/BRCA/`, `data/raw/COAD/`, `data/raw/OV/`) containing:

1. `rna_expression.csv` — Genes as rows (first column: `gene_symbol`), sample IDs as columns.
2. `protein_abundance.csv` — Proteins/genes as rows (first column: `gene_symbol`), sample IDs as columns.
3. `clinical_metadata.csv` — Columns: `sample_id`, `patient_id`, `sample_type` (`Tumor` or `Normal`), plus optional clinical columns (`stage`, `age`, `batch`).
4. `provenance.json` (optional) — Source repository (CPTAC / PDC / TCGA / LinkedOmics), version, technology, and citation.

## Recommended Public Sources

- **CPTAC / Proteomic Data Commons (PDC):** https://pdc.cancer.gov/
- **TCGA / GDC Data Portal:** https://portal.gdc.cancer.gov/
- **LinkedOmics:** https://www.linkedomics.org/
