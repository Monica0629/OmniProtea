"""End-to-end deterministic OmniProtea analysis pipeline (CLI & Python API)."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import Dict, List

from omniprotea.acquisition import generate_synthetic_demo_cohorts, load_cohort
from omniprotea.config import AnalysisConfig, PROCESSED_DATA_DIR, SAMPLE_DATA_DIR
from omniprotea.cross_cancer import CrossCancerSummary, compare_across_cancers
from omniprotea.differential import run_differential_expression
from omniprotea.enrichment import run_offline_enrichment
from omniprotea.integration import integrate_rna_protein
from omniprotea.ml_analysis import run_ml_analysis
from omniprotea.preprocessing import preprocess_cohort
from omniprotea.prioritization import prioritize_candidates
from omniprotea.reporting import generate_markdown_report


def run_pan_cancer_pipeline(
    cohorts: List[str],
    data_dir: Path | str = SAMPLE_DATA_DIR,
    output_dir: Path | str = PROCESSED_DATA_DIR,
    config: AnalysisConfig | None = None,
    auto_generate_demo: bool = True,
) -> Dict[str, object]:
    """Run all OmniProtea analytical modules across selected cancer cohorts."""
    cfg = config or AnalysisConfig()
    data_path = Path(data_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Auto-generate deterministic demo data if using sample directory and files don't exist yet
    if auto_generate_demo and not (data_path / cohorts[0].upper()).exists():
        generate_synthetic_demo_cohorts(data_path, cohorts=[c.upper() for c in cohorts], seed=cfg.random_state)

    cohort_artifacts: Dict[str, dict] = {}
    integration_tables: Dict[str, object] = {}

    # Pass 1: Per-cohort acquisition, preprocessing, DE, integration, and ML
    for cohort in cohorts:
        code = cohort.upper()
        bundle = load_cohort(code, data_path)
        aligned = preprocess_cohort(bundle, max_missing_fraction=cfg.max_missing_fraction)

        rna_de = run_differential_expression(
            aligned.rna,
            aligned.clinical,
            modality="RNA",
            fdr_threshold=cfg.fdr_threshold,
            log2fc_threshold=cfg.log2fc_threshold,
        )
        prot_de = run_differential_expression(
            aligned.protein,
            aligned.clinical,
            modality="Protein",
            fdr_threshold=cfg.fdr_threshold,
            log2fc_threshold=cfg.log2fc_threshold,
        )
        integrated = integrate_rna_protein(
            aligned.rna,
            aligned.protein,
            rna_de,
            prot_de,
            min_matched_samples=cfg.min_matched_samples,
            corr_threshold=cfg.concordance_corr_threshold,
            fdr_threshold=cfg.fdr_threshold,
            log2fc_threshold=cfg.log2fc_threshold,
        )
        ml_res = run_ml_analysis(
            cohort=code,
            rna=aligned.rna,
            protein=aligned.protein,
            clinical=aligned.clinical,
            min_samples_per_class=cfg.min_samples_per_class_ml,
            random_state=cfg.random_state,
        )

        cohort_artifacts[code] = {
            "bundle": bundle,
            "aligned": aligned,
            "rna_de": rna_de,
            "protein_de": prot_de,
            "integrated": integrated,
            "ml": ml_res,
        }
        integration_tables[code] = integrated

    # Pass 2: Cross-cancer comparison
    cross_cancer: CrossCancerSummary = compare_across_cancers(integration_tables)

    cc_dir = out_path / "cross_cancer"
    cc_dir.mkdir(parents=True, exist_ok=True)
    cross_cancer.rna_log2fc_matrix.to_csv(cc_dir / "rna_log2fc_matrix.csv")
    cross_cancer.protein_log2fc_matrix.to_csv(cc_dir / "protein_log2fc_matrix.csv")
    cross_cancer.spearman_rho_matrix.to_csv(cc_dir / "spearman_rho_matrix.csv")
    cross_cancer.concordance_matrix.to_csv(cc_dir / "concordance_matrix.csv")
    cross_cancer.signature_summary.to_csv(cc_dir / "signature_summary.csv", index=False)

    # Pass 3: Candidate prioritisation, pathway enrichment, and report export per cohort
    for code, art in cohort_artifacts.items():
        c_dir = out_path / code
        c_dir.mkdir(parents=True, exist_ok=True)

        ml_res = art["ml"]
        prioritized = prioritize_candidates(
            art["integrated"],
            cross_cancer_summary=cross_cancer.signature_summary,
            ml_feature_importance=ml_res.feature_importance if ml_res.rf_performed else None,
        )

        concordant_genes = art["integrated"].loc[
            art["integrated"]["concordance_class"].str.startswith("Concordant"), "gene_symbol"
        ].tolist()
        enrichment = run_offline_enrichment(
            candidate_genes=concordant_genes,
            background_genes=art["integrated"]["gene_symbol"].tolist(),
        )

        # Save all tabular artifacts
        art["rna_de"].to_csv(c_dir / "rna_de.csv", index=False)
        art["protein_de"].to_csv(c_dir / "protein_de.csv", index=False)
        art["integrated"].to_csv(c_dir / "rna_protein_integration.csv", index=False)
        prioritized.to_csv(c_dir / "prioritized_candidates.csv", index=False)
        enrichment.to_csv(c_dir / "pathway_enrichment.csv", index=False)
        ml_res.pca_coords.to_csv(c_dir / "pca_coords.csv", index=False)
        ml_res.cluster_assignments.to_csv(c_dir / "clusters.csv", index=False)
        if ml_res.rf_performed and not ml_res.feature_importance.empty:
            ml_res.feature_importance.to_csv(c_dir / "rf_feature_importance.csv", index=False)

        qc_dict = asdict(art["aligned"].report)
        prov_dict = art["bundle"].provenance.to_dict()
        ml_summary = {
            "explained_variance_ratio": ml_res.explained_variance_ratio,
            "rf_performed": ml_res.rf_performed,
            "rf_reason": ml_res.rf_reason,
            "metrics": ml_res.rf_metrics,
        }
        (c_dir / "summary.json").write_text(
            json.dumps({"provenance": prov_dict, "qc": qc_dict, "ml": ml_summary}, indent=2),
            encoding="utf-8",
        )

        generate_markdown_report(
            cohort=code,
            provenance=prov_dict,
            qc_report=qc_dict,
            integration_df=art["integrated"],
            prioritized_df=prioritized,
            enrichment_df=enrichment,
            ml_metrics=ml_summary,
            output_path=c_dir / f"{code}_analysis_report.md",
        )

        art["prioritized"] = prioritized
        art["enrichment"] = enrichment

    return {
        "cohorts": cohort_artifacts,
        "cross_cancer": cross_cancer,
        "output_dir": str(out_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the OmniProtea pan-cancer proteogenomics pipeline.")
    parser.add_argument(
        "--cohorts",
        nargs="+",
        default=["BRCA", "COAD", "OV"],
        help="Cancer cohort codes to analyse (default: BRCA COAD OV).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=SAMPLE_DATA_DIR,
        help="Input cohort directory (default: data/sample).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROCESSED_DATA_DIR,
        help="Directory for processed tables and reports (default: data/processed).",
    )
    args = parser.parse_args()

    result = run_pan_cancer_pipeline(
        cohorts=args.cohorts,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
    )
    print(f"OmniProtea pipeline completed successfully for {', '.join(args.cohorts)}.")
    print(f"Outputs written to: {result['output_dir']}")


if __name__ == "__main__":
    main()
