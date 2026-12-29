"""Regression tests for defects found while auditing the pipeline."""
import json
import subprocess
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

import omniprotea
import omniprotea.ml_analysis as ml
from omniprotea.acquisition import generate_synthetic_demo_data, load_cohort, normalize_sample_types
from omniprotea.config import load_config
from omniprotea.cross_cancer import aggregate_cross_cancer, leave_one_out_cross_cancer
from omniprotea.differential import run_differential
from omniprotea.enrichment import build_string_url
from omniprotea.pipeline import run_pipeline
from omniprotea.preprocessing import _correct_batch_effects, batch_confounded_with_sample_type, preprocess_cohort
from omniprotea.prioritization import prioritize_targets

REPO_ROOT = Path(__file__).resolve().parent.parent


def _integration(gene_classes):
    """Minimal integration frame: {gene: class} -> rows with plausible fold-changes."""
    rows = []
    for gene, cls in gene_classes.items():
        sign = {"Concordant Up": 1, "Concordant Down": -1}.get(cls, 0)
        rows.append({
            "gene": gene, "integration_class": cls,
            "rna_log2fc": 2.0 * sign, "prot_log2fc": 1.8 * sign, "spearman_r_tumor": 0.6,
        })
    return pd.DataFrame(rows)


class TestCrossCancerDirection(unittest.TestCase):
    def test_opposite_directions_are_not_shared(self):
        res = aggregate_cross_cancer({
            "A": _integration({"G": "Concordant Up"}),
            "B": _integration({"G": "Concordant Down"}),
        }).set_index("gene").loc["G"]
        self.assertEqual(res["cross_cancer_label"], "Direction-Conflict")
        self.assertEqual(res["cross_cancer_score"], 0.0)
        self.assertTrue(res["direction_conflict"])

    def test_majority_direction_with_one_dissenter(self):
        res = aggregate_cross_cancer({
            "A": _integration({"G": "Concordant Up"}),
            "B": _integration({"G": "Concordant Up"}),
            "C": _integration({"G": "Concordant Down"}),
        }).set_index("gene").loc["G"]
        self.assertEqual(res["n_cohorts_concordant"], 2)
        self.assertAlmostEqual(res["cross_cancer_score"], 1 / 3)
        self.assertEqual(res["consensus_direction"], "Up")
        self.assertEqual(res["concordant_cohorts"], "A,B")
        self.assertTrue(res["direction_conflict"])

    def test_consistent_down_is_pan_cancer(self):
        res = aggregate_cross_cancer({c: _integration({"G": "Concordant Down"}) for c in "ABC"}).iloc[0]
        self.assertEqual(res["cross_cancer_label"], "Shared Pan-Cancer")
        self.assertEqual(res["consensus_direction"], "Down")
        self.assertEqual(res["cross_cancer_score"], 1.0)


class TestPrioritizationNoDoubleCounting(unittest.TestCase):
    def _star_gene(self):
        df = _integration({"G": "Concordant Up"})
        df["rna_fdr"] = 1e-12
        df["prot_fdr"] = 1e-12
        df["rna_log2fc"] = 3.0
        df["prot_log2fc"] = 3.0
        df["spearman_r_tumor"] = 1.0
        return df

    WEIGHTS = {"rna_de": 0.25, "protein_de": 0.30, "concordance": 0.30, "cross_cancer": 0.15}

    def test_leave_one_out_excludes_own_cohort(self):
        integrations = {"A": _integration({"G": "Concordant Up"}), "B": _integration({"G": "Unchanged"})}
        loo_a = leave_one_out_cross_cancer(integrations, "A").set_index("gene").loc["G"]
        self.assertEqual(loo_a["cross_cancer_score"], 0.0)  # only B counts, and B is not concordant
        self.assertTrue(leave_one_out_cross_cancer({"A": integrations["A"]}, "A").empty)

    def test_single_cohort_weights_are_renormalised(self):
        imp = pd.DataFrame({"gene": ["G"], "ml_classifier_support": [0.0]})
        res = prioritize_targets(self._star_gene(), pd.DataFrame(), imp, self.WEIGHTS)
        self.assertAlmostEqual(res["biological_priority_score"].iloc[0], 1.0)

    def test_ml_support_never_changes_score(self):
        cc = pd.DataFrame({"gene": ["G"], "cross_cancer_score": [1.0], "cross_cancer_label": ["Shared Pan-Cancer"],
                           "n_cohorts_concordant": [2]})
        lo = prioritize_targets(self._star_gene(), cc, pd.DataFrame({"gene": ["G"], "ml_classifier_support": [0.0]}), self.WEIGHTS)
        hi = prioritize_targets(self._star_gene(), cc, pd.DataFrame({"gene": ["G"], "ml_classifier_support": [1.0]}), self.WEIGHTS)
        self.assertEqual(lo["biological_priority_score"].iloc[0], hi["biological_priority_score"].iloc[0])


class TestStringUrl(unittest.TestCase):
    def test_identifiers_use_single_encoded_separator(self):
        url = build_string_url(["TOP2A", "MKI67", "HLA-A"])
        self.assertIn("identifiers=TOP2A%0dMKI67%0dHLA-A", url)
        self.assertNotIn("%25", url)


class TestAcquisition(unittest.TestCase):
    def test_sample_type_aliases(self):
        out = normalize_sample_types(pd.Series(["Primary Tumor", "Solid Tissue Normal", "tumour", " NORMAL ", "Tumor"]))
        self.assertEqual(out.tolist(), ["Tumor", "Normal", "Tumor", "Normal", "Tumor"])

    def test_sample_type_errors(self):
        with self.assertRaises(ValueError):
            normalize_sample_types(pd.Series(["Tumor", "Metastasis"]))
        with self.assertRaises(ValueError):
            normalize_sample_types(pd.Series(["Tumor", None]))

    def test_loader_accepts_cptac_style_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = generate_synthetic_demo_data(tmp, cohorts=["X"], n_patients=6, n_background_genes=10)
            clin_path = d / "X" / "clinical_metadata.csv"
            clin = pd.read_csv(clin_path)
            clin["sample_type"] = clin["sample_type"].replace({"Tumor": "Primary Tumor", "Normal": "Solid Tissue Normal"})
            clin.to_csv(clin_path, index=False)
            loaded = load_cohort("X", d)
            self.assertEqual(set(loaded.clinical["sample_type"]), {"Tumor", "Normal"})

    def test_non_numeric_matrix_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = generate_synthetic_demo_data(tmp, cohorts=["X"], n_patients=6, n_background_genes=10)
            path = d / "X" / "rna_expression.csv"
            text = path.read_text().splitlines()
            fields = text[1].split(",")
            fields[2] = "not_a_number"
            text[1] = ",".join(fields)
            path.write_text("\n".join(text) + "\n")
            with self.assertRaisesRegex(ValueError, "non-numeric"):
                load_cohort("X", d)

    def test_raw_scale_data_triggers_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = generate_synthetic_demo_data(tmp, cohorts=["X"], n_patients=6, n_background_genes=10)
            path = d / "X" / "rna_expression.csv"
            (pd.read_csv(path, index_col=0) * 1000).to_csv(path)
            with self.assertWarnsRegex(UserWarning, "log2"):
                load_cohort("X", d)

    def test_demo_never_overwrites_real_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = generate_synthetic_demo_data(tmp, cohorts=["X"], n_patients=6, n_background_genes=10)
            (d / "X" / "provenance.json").unlink()  # now it looks like user-supplied data
            rna = d / "X" / "rna_expression.csv"
            (pd.read_csv(rna, index_col=0) + 1000).to_csv(rna)
            before = rna.read_bytes()
            with self.assertRaises(FileExistsError):
                generate_synthetic_demo_data(tmp, cohorts=["X"], n_patients=6, n_background_genes=10)
            self.assertEqual(rna.read_bytes(), before)

    def test_demo_may_regenerate_synthetic_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            generate_synthetic_demo_data(tmp, cohorts=["X"], n_patients=6, n_background_genes=10)
            generate_synthetic_demo_data(tmp, cohorts=["X"], n_patients=6, n_background_genes=10)  # no error


class TestBatchCorrection(unittest.TestCase):
    @staticmethod
    def _design(batch_fn):
        n = 20
        samples = [f"P{i}_{s}" for i in range(n) for s in "NT"]
        stypes = ["Normal", "Tumor"] * n
        clin = pd.DataFrame({
            "sample_id": samples,
            "patient_id": [f"P{i}" for i in range(n) for _ in "NT"],
            "sample_type": stypes,
            "batch": batch_fn(n, stypes),
        })
        return samples, stypes, clin

    def test_confounded_batch_does_not_erase_biology(self):
        samples, stypes, clin = self._design(lambda n, st: ["B1" if s == "Normal" else "B2" for s in st])
        rng = np.random.default_rng(1)
        truth = np.array([0.0 if s == "Normal" else 2.0 for s in stypes])
        mat = pd.DataFrame([truth + rng.normal(0, 0.3, len(truth))], index=["G"], columns=samples)
        self.assertTrue(batch_confounded_with_sample_type(clin))
        fc = run_differential(_correct_batch_effects(mat, clin), clin)["log2fc"].iloc[0]
        self.assertGreater(fc, 1.8)  # the old implementation collapsed this to ~0

    def test_balanced_batch_shift_is_removed(self):
        samples, stypes, clin = self._design(lambda n, st: [f"B{(i // 2) % 2 + 1}" for i in range(2 * n)])
        shift = np.array([1.5 if b == "B2" else 0.0 for b in clin["batch"]])
        rng = np.random.default_rng(2)
        truth = np.array([0.0 if s == "Normal" else 2.0 for s in stypes])
        mat = pd.DataFrame([truth + shift + rng.normal(0, 0.3, len(truth))], index=["G"], columns=samples)
        self.assertFalse(batch_confounded_with_sample_type(clin))
        out = _correct_batch_effects(mat, clin)
        gap = out.loc["G", clin.sample_id[clin.batch == "B2"]].mean() - out.loc["G", clin.sample_id[clin.batch == "B1"]].mean()
        self.assertLess(abs(gap), 0.3)
        self.assertAlmostEqual(run_differential(out, clin)["log2fc"].iloc[0], 2.0, delta=0.3)


class TestModelIntegrityAndImputation(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        demo = generate_synthetic_demo_data(self.tmp / "data", cohorts=["BRCA"], n_patients=16, n_background_genes=40)
        self.clean = preprocess_cohort(load_cohort("BRCA", demo))
        self.model_dir = self.tmp / "models"

    def tearDown(self):
        self._tmp.cleanup()

    def _train(self, **kw):
        c = self.clean
        return ml.train_and_save_model("BRCA", c.rna, c.protein, c.clinical, self.model_dir, **kw)

    def test_tampered_weights_are_refused(self):
        res = self._train()
        weight = self.model_dir / "BRCA" / res["metadata"]["weight_file"]
        weight.write_bytes(weight.read_bytes() + b"tamper")
        with self.assertRaisesRegex(ValueError, "Integrity check failed"):
            ml.predict_with_saved_model("BRCA", self.clean.rna, self.clean.protein, self.clean.clinical, self.model_dir)

    def test_predict_uses_training_medians_not_batch_medians(self):
        self._train()
        c = self.clean
        has_nan = c.protein.columns[c.protein.isna().any(axis=0)]
        self.assertGreater(len(has_nan), 0, "demo data should contain missing protein values")
        sid = has_nan[0]
        full = ml.predict_with_saved_model("BRCA", c.rna, c.protein, c.clinical, self.model_dir).set_index("sample_id")
        one_clin = c.clinical[c.clinical["sample_id"] == sid]
        single = ml.predict_with_saved_model("BRCA", c.rna[[sid]], c.protein[[sid]], one_clin, self.model_dir).set_index("sample_id")
        self.assertEqual(single.loc[sid, "pred_tumor_prob"], full.loc[sid, "pred_tumor_prob"])

    def test_imputation_helpers_use_only_supplied_medians(self):
        X = np.array([[1.0, np.nan], [3.0, 10.0], [np.nan, 20.0]])
        med = ml._column_medians(X[:2])  # "training fold" = first two rows
        self.assertEqual(med.tolist(), [2.0, 10.0])
        self.assertEqual(ml._impute(X, med)[2].tolist(), [2.0, 20.0])
        self.assertTrue(np.isnan(ml._column_medians(np.full((2, 1), np.nan))).sum() == 0)

    def test_stale_model_is_flagged(self):
        self._train()
        c = self.clean
        keep = c.clinical.iloc[:-4]
        with self.assertWarnsRegex(UserWarning, "retrain"):
            res = ml.train_and_save_model("BRCA", c.rna, c.protein, keep, self.model_dir)
        self.assertEqual(res["status"], "loaded_existing_stale")

    def test_numpy_fallback_backend_round_trip(self):
        with mock.patch.object(ml, "HAS_SKLEARN", False):
            r1 = self._train()
            self.assertEqual(r1["metadata"]["backend"], "numpy_l2_logreg_fallback")
            self.assertTrue(r1["metadata"]["weight_file"].endswith(".pkl"))
            c = self.clean
            preds = ml.predict_with_saved_model("BRCA", c.rna, c.protein, c.clinical, self.model_dir)
            self.assertEqual(len(preds), len(c.clinical))
            self.assertGreater(r1["metadata"]["cv_mean_auc"], 0.9)
            r2 = self._train(retrain=True)
            self.assertEqual(r2["metadata"]["model_version"], 2)

    def test_numpy_auc_handles_ties(self):
        y = np.array([0, 0, 1, 1])
        self.assertAlmostEqual(ml._compute_auc_numpy(y, np.array([0.5, 0.5, 0.5, 0.5])), 0.5)
        self.assertAlmostEqual(ml._compute_auc_numpy(y, np.array([0.1, 0.2, 0.8, 0.9])), 1.0)


class TestPipelineBehaviour(unittest.TestCase):
    def test_predict_never_trains(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            generate_synthetic_demo_data(tmp / "in", cohorts=["BRCA"], n_patients=10, n_background_genes=20)
            with self.assertRaises(FileNotFoundError):
                run_pipeline(cohorts=["BRCA"], input_dir=tmp / "in", output_dir=tmp / "out", mode="predict")
            self.assertEqual(list((tmp / "out" / "models").rglob("model_v*")), [])

    def test_manifest_covers_models_and_inputs_even_with_external_model_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            run_pipeline(cohorts=["BRCA"], input_dir=tmp / "in", output_dir=tmp / "out",
                         model_dir=tmp / "models_elsewhere", mode="train", use_demo=True)
            manifest = json.loads((tmp / "out" / "run_manifest.json").read_text())
            self.assertEqual(manifest["version"], omniprotea.__version__)
            self.assertTrue(any(f["relative_path"].endswith(".joblib") for f in manifest["model_files"]))
            self.assertTrue(all(len(f["sha256"]) == 64 for f in manifest["model_files"] + manifest["input_files"]))
            self.assertEqual(len(manifest["input_files"]), 4)  # 3 CSVs + provenance.json

    def test_small_cohort_report_has_no_none_placeholders(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            generate_synthetic_demo_data(tmp / "in", cohorts=["BRCA"], n_patients=5, n_background_genes=30)
            run_pipeline(cohorts=["BRCA"], input_dir=tmp / "in", output_dir=tmp / "out", mode="train")
            md = (tmp / "out" / "reports" / "summary_report.md").read_text()
            html_report = (tmp / "out" / "reports" / "summary_report.html").read_text()
            for text in (md, html_report):
                self.assertNotIn("vNone", text)
                self.assertIn("skipped_small_sample", text)
            self.assertIn("| BRCA | 10 | ttest_rel_paired |", md)
            self.assertNotIn("%250d", md)

    def test_prioritized_cross_cancer_is_leave_one_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            run_pipeline(cohorts=["BRCA", "COAD", "OV"], input_dir=tmp / "in", output_dir=tmp / "out", mode="train", use_demo=True)
            prio = pd.read_csv(tmp / "out" / "tables" / "BRCA_prioritized_targets.csv").set_index("gene")
            # ERBB2 is injected as BRCA-only: no OTHER cohort replicates it, so its cross-cancer support must be 0.
            self.assertEqual(prio.loc["ERBB2", "cross_cancer_score"], 0.0)
            # A truly shared gene is replicated in both other cohorts -> full score (denominator = 2 other cohorts).
            self.assertEqual(prio.loc["TOP2A", "cross_cancer_score"], 1.0)

    def test_config_version_matches_package(self):
        self.assertEqual(load_config().version, omniprotea.__version__)

    def test_run_all_works_from_any_working_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            proc = subprocess.run(
                [sys.executable, str(REPO_ROOT / "run_all.py"), "--skip-tests", "--demo", "--cohorts", "BRCA",
                 "--input-dir", str(tmp / "in"), "--output-dir", str(tmp / "out")],
                cwd=tmp, capture_output=True, text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
            self.assertTrue((tmp / "out" / "run_manifest.json").exists())


if __name__ == "__main__":
    unittest.main()
