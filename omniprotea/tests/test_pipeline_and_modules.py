import json
import tempfile
from pathlib import Path
import unittest
import pandas as pd

from omniprotea.acquisition import load_cohort
from omniprotea.config import load_config
from omniprotea.cross_cancer import aggregate_cross_cancer
from omniprotea.enrichment import load_gmt, run_ora
from omniprotea.pipeline import run_pipeline
from omniprotea.preprocessing import clean_gene_symbol


class TestPipelineAndModules(unittest.TestCase):
    def test_symbol_cleaning_preserves_dotted_hgnc_symbols(self):
        self.assertEqual(clean_gene_symbol("AC012345.1"), "AC012345.1")
        self.assertEqual(clean_gene_symbol("HLA-A"), "HLA-A")
        self.assertEqual(clean_gene_symbol("ENSG00000141736.14"), "ENSG00000141736")

    def test_loader_error_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                load_cohort("MISSING", tmp)

    def test_cross_cancer_uses_dynamic_cohort_count(self):
        df = pd.DataFrame({
            "gene": ["G1", "G2"],
            "integration_class": ["Concordant Up", "Unchanged"],
            "rna_log2fc": [2.0, 0.1],
            "prot_log2fc": [1.8, 0.0],
            "spearman_r_tumor": [0.6, 0.05],
        })
        res = aggregate_cross_cancer({"C1": df, "C2": df, "C3": df, "C4": df})
        g1_score = float(res.loc[res["gene"] == "G1", "cross_cancer_score"].iloc[0])
        self.assertAlmostEqual(g1_score, 1.0)
        self.assertEqual(res.loc[res["gene"] == "G1", "cross_cancer_label"].iloc[0], "Shared Pan-Cancer")

    def test_enrichment_uses_gmt_and_full_background(self):
        cfg = load_config()
        gs = load_gmt(cfg.pathway_gmt)
        self.assertGreaterEqual(len(gs), 5)
        bg = {f"BG{i}" for i in range(500)} | gs["HALLMARK_G2M_CHECKPOINT"]
        ora = run_ora(query_genes=set(list(gs["HALLMARK_G2M_CHECKPOINT"])[:6]), background_genes=bg, gene_sets=gs)
        self.assertEqual(ora.iloc[0]["pathway"], "HALLMARK_G2M_CHECKPOINT")
        self.assertEqual(int(ora.iloc[0]["background_size"]), len(bg))

    def test_end_to_end_train_predict_retrain_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "prod_out"
            in_dir = Path(tmp) / "demo_in"
            r1 = run_pipeline(cohorts=["BRCA", "COAD"], input_dir=in_dir, output_dir=out_dir, mode="train", use_demo=True)
            self.assertTrue((out_dir / "run_manifest.json").exists())
            self.assertTrue((out_dir / "reports" / "summary_report.html").exists())
            manifest = json.loads((out_dir / "run_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["cohorts"], ["BRCA", "COAD"])
            self.assertGreater(len(manifest["artifacts"]), 5)

            r2 = run_pipeline(cohorts=["BRCA", "COAD"], input_dir=in_dir, output_dir=out_dir, mode="predict", use_demo=False)
            self.assertTrue((out_dir / "predictions" / "BRCA_predictions.csv").exists())

            r3 = run_pipeline(cohorts=["BRCA", "COAD"], input_dir=in_dir, output_dir=out_dir, mode="retrain", use_demo=False)
            self.assertEqual(r3["cohort_summaries"]["BRCA"]["model_version"], 2)


if __name__ == "__main__":
    unittest.main()
