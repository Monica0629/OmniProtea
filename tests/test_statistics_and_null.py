import unittest
import numpy as np
import pandas as pd

from omniprotea.differential import run_differential
from omniprotea.integration import integrate_rna_protein


class TestStatisticsAndNullCalibration(unittest.TestCase):
    def test_null_dataset_controls_false_positives(self):
        """Random labels with zero true signal must keep FDR discoveries near 0 and nominal p<=0.05 ~5%."""
        rng = np.random.default_rng(123)
        n_genes = 400
        n_patients = 20
        samples, pids, stypes = [], [], []
        for p in range(n_patients):
            for st, suf in (("Normal", "N"), ("Tumor", "T")):
                samples.append(f"P{p}_{suf}")
                pids.append(f"P{p}")
                stypes.append(st)
        mat = pd.DataFrame(rng.normal(0, 1, size=(n_genes, len(samples))),
                           index=[f"G{i}" for i in range(n_genes)], columns=samples)
        clin = pd.DataFrame({"sample_id": samples, "patient_id": pids, "sample_type": stypes})

        res = run_differential(mat, clin, fdr_threshold=0.05, log2fc_threshold=0.0, prefer_paired=True)
        nominal_fp_rate = float((res["pvalue"] <= 0.05).mean())
        fdr_fp_rate = float((res["fdr"] <= 0.05).mean())
        self.assertLess(nominal_fp_rate, 0.10, f"Nominal FP rate inflated: {nominal_fp_rate}")
        self.assertLessEqual(fdr_fp_rate, 0.05, f"BH-FDR FP rate exceeded 5%: {fdr_fp_rate}")
        self.assertEqual(res["test_type"].iloc[0], "ttest_rel_paired")

    def test_paired_de_detects_shift_masked_by_patient_variance(self):
        """Paired DE must detect consistent Tumor-Normal delta even with large inter-patient baseline variance."""
        rng = np.random.default_rng(7)
        n_patients = 15
        samples, pids, stypes = [], [], []
        vals = []
        for p in range(n_patients):
            patient_base = rng.normal(0, 8.0)  # huge patient baseline variance
            samples.extend([f"P{p}_N", f"P{p}_T"])
            pids.extend([f"P{p}", f"P{p}"])
            stypes.extend(["Normal", "Tumor"])
            vals.extend([patient_base + rng.normal(0, 0.2), patient_base + 1.5 + rng.normal(0, 0.2)])

        mat = pd.DataFrame([vals], index=["TARGET1"], columns=samples)
        clin = pd.DataFrame({"sample_id": samples, "patient_id": pids, "sample_type": stypes})

        paired_res = run_differential(mat, clin, prefer_paired=True)
        unpaired_res = run_differential(mat, clin, prefer_paired=False)
        self.assertLess(paired_res["pvalue"].iloc[0], 1e-6)
        self.assertGreater(unpaired_res["pvalue"].iloc[0], 0.1)

    def test_within_tumor_correlation_eliminates_group_shift_inflation(self):
        """Uncorrelated noise within Tumor and Normal must NOT produce high correlation just from a Tumor mean shift."""
        rng = np.random.default_rng(99)
        n = 30
        samples = [f"N{i}" for i in range(n)] + [f"T{i}" for i in range(n)]
        clin = pd.DataFrame({
            "sample_id": samples,
            "patient_id": [f"P{i}" for i in range(n)] * 2,
            "sample_type": ["Normal"] * n + ["Tumor"] * n,
        })
        # Independent noise in RNA & Protein, but both shifted by +10 in Tumor
        rna_v = np.concatenate([rng.normal(0, 1, n), rng.normal(10, 1, n)])
        prot_v = np.concatenate([rng.normal(0, 1, n), rng.normal(10, 1, n)])
        rna = pd.DataFrame([rna_v], index=["SHIFT_ONLY"], columns=samples)
        prot = pd.DataFrame([prot_v], index=["SHIFT_ONLY"], columns=samples)
        rna_de = run_differential(rna, clin)
        prot_de = run_differential(prot, clin)

        integ = integrate_rna_protein(rna, prot, clin, rna_de, prot_de, correlation_scope="tumor_only")
        # Pooled correlation would be >0.95; within-tumor correlation must stay near 0
        self.assertLess(abs(integ["pearson_r_tumor"].iloc[0]), 0.45)


if __name__ == "__main__":
    unittest.main()
