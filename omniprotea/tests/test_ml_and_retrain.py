import tempfile
from pathlib import Path
import unittest
import numpy as np

from omniprotea.acquisition import generate_synthetic_demo_data, load_cohort
from omniprotea.ml_analysis import make_patient_grouped_splits, predict_with_saved_model, train_and_save_model
from omniprotea.preprocessing import preprocess_cohort


class TestMLGroupedCVAndRetrain(unittest.TestCase):
    def test_patient_grouped_splits_have_zero_leakage(self):
        y = np.array([0, 1] * 20)
        groups = np.repeat([f"P{i}" for i in range(20)], 2)
        splits = make_patient_grouped_splits(y, groups, n_splits=5, seed=42)
        self.assertEqual(len(splits), 5)
        for tr, te in splits:
            self.assertEqual(len(set(groups[tr]) & set(groups[te])), 0)

    def test_save_load_predict_and_versioned_retrain(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            demo_dir = generate_synthetic_demo_data(tmp_path / "data", cohorts=["BRCA"], n_patients=16, n_background_genes=40, seed=42)
            clean = preprocess_cohort(load_cohort("BRCA", demo_dir))
            model_dir = tmp_path / "models"

            # 1. Initial train -> v1
            r1 = train_and_save_model("BRCA", clean.rna, clean.protein, clean.clinical, model_dir, retrain=False)
            self.assertEqual(r1["status"], "trained")
            self.assertEqual(r1["metadata"]["model_version"], 1)
            self.assertTrue((model_dir / "BRCA" / r1["metadata"]["weight_file"]).exists())

            # 2. Second call without retrain -> loads v1
            r2 = train_and_save_model("BRCA", clean.rna, clean.protein, clean.clinical, model_dir, retrain=False)
            self.assertEqual(r2["status"], "loaded_existing")
            self.assertEqual(r2["metadata"]["model_version"], 1)

            # 3. Predict from saved weights
            preds = predict_with_saved_model("BRCA", clean.rna, clean.protein, clean.clinical, model_dir)
            self.assertEqual(len(preds), len(clean.clinical))
            self.assertIn("pred_tumor_prob", preds.columns)

            # 4. Explicit retrain -> bumps to v2
            r3 = train_and_save_model("BRCA", clean.rna, clean.protein, clean.clinical, model_dir, retrain=True)
            self.assertEqual(r3["status"], "retrained")
            self.assertEqual(r3["metadata"]["model_version"], 2)
            self.assertEqual(r3["metadata"]["retrained_from_version"], 1)


if __name__ == "__main__":
    unittest.main()
