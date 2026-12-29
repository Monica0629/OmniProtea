# Real Cohort Input Format (`data/raw/<COHORT>/`)

Place three CSV files inside each cohort folder (e.g., `data/raw/BRCA/`):

1. `rna_expression.csv`: rows = genes (index column `gene`), columns = `sample_id` (log2-transformed TPM/FPKM or normalized counts).
2. `protein_abundance.csv`: rows = genes (index column `gene`), columns = `sample_id` (log2 TMT ratio or LFQ intensity from CPTAC/PDC or LinkedOmics).
3. `clinical_metadata.csv`: required columns `sample_id`, `patient_id`, `sample_type` (`Tumor` or `Normal`); optional columns `batch`, `stage`, `subtype`.

Run on real data:
```bash
python run_all.py --input-dir data/raw --output-dir artifacts_prod --cohorts BRCA COAD OV
```
