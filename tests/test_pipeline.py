"""End-to-end integration test for the OmniProtea pipeline."""

from pathlib import Path
from omniprotea.pipeline import run_pan_cancer_pipeline


def test_end_to_end_pan_cancer_pipeline(demo_data_dir: Path, tmp_path: Path):
    out_dir = tmp_path / "processed"
    result = run_pan_cancer_pipeline(
        cohorts=["BRCA", "COAD", "OV"],
        data_dir=demo_data_dir,
        output_dir=out_dir,
        auto_generate_demo=False,
    )
    assert set(result["cohorts"].keys()) == {"BRCA", "COAD", "OV"}
    assert (out_dir / "cross_cancer" / "signature_summary.csv").exists()
    assert (out_dir / "BRCA" / "prioritized_candidates.csv").exists()
    assert (out_dir / "BRCA" / "BRCA_analysis_report.md").exists()

    summary = result["cross_cancer"].signature_summary
    cats = dict(zip(summary["gene_symbol"], summary["pan_cancer_category"]))
    assert cats["MKI67"] == "Shared Pan-Cancer Up"
    assert cats["ERBB2"] == "Cancer-Specific (BRCA)"
    assert cats["CDX2"] == "Cancer-Specific (COAD)"
    assert cats["PAX8"] == "Cancer-Specific (OV)"
