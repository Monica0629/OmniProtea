"""Main OmniProtea pipeline orchestrator with train, predict, and retrain modes."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List
import pandas as pd

from omniprotea.acquisition import generate_synthetic_demo_data, load_cohort
from omniprotea.config import load_config
from omniprotea.cross_cancer import aggregate_cross_cancer, leave_one_out_cross_cancer
from omniprotea.differential import run_differential
from omniprotea.enrichment import load_gmt, run_ora
from omniprotea.integration import integrate_rna_protein
from omniprotea.ml_analysis import load_latest_model_info, predict_with_saved_model, train_and_save_model
from omniprotea.preprocessing import preprocess_cohort
from omniprotea.prioritization import prioritize_targets
from omniprotea.reporting import write_reports_and_manifest


def run_pipeline(
    cohorts: List[str] | None = None,
    input_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    model_dir: str | Path | None = None,
    config_path: str | Path | None = None,
    mode: str = "train",
    use_demo: bool = False,
) -> Dict[str, Any]:
    """Execute the full OmniProtea workflow and write production artifacts."""
    if mode not in {"train", "retrain", "predict"}:
        raise ValueError(f"Unsupported mode '{mode}'. Choose from: train, retrain, predict.")

    cfg = load_config(
        config_path=config_path,
        input_dir=input_dir,
        output_dir=output_dir,
        model_dir=model_dir,
    )
    target_cohorts = cohorts or cfg.default_cohort_list

    if use_demo:
        # Demo data goes to --input-dir if given, else the dedicated demo folder (never the real-data folder).
        active_input_dir = cfg.input_dir if input_dir is not None else cfg.demo_input_dir
        generate_synthetic_demo_data(active_input_dir, cohorts=target_cohorts, seed=cfg.random_seed)
    else:
        active_input_dir = cfg.input_dir

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    cfg.model_dir.mkdir(parents=True, exist_ok=True)
    tables_dir = cfg.output_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    preds_dir = cfg.output_dir / "predictions"
    preds_dir.mkdir(parents=True, exist_ok=True)

    gene_sets = load_gmt(cfg.pathway_gmt)
    cohort_integrations: Dict[str, pd.DataFrame] = {}
    cohort_ml_imp: Dict[str, pd.DataFrame] = {}
    cohort_summaries: Dict[str, Dict[str, Any]] = {}
    artifact_paths: List[Path] = []

    for cohort in target_cohorts:
        raw_data = load_cohort(cohort, active_input_dir)
        clean = preprocess_cohort(
            raw_data,
            max_missing_fraction=cfg.preprocessing["max_missing_fraction"],
            median_center=cfg.preprocessing["median_center_samples"],
            correct_batch=cfg.preprocessing["correct_batch_effects"],
        )

        rna_de = run_differential(
            clean.rna,
            clean.clinical,
            fdr_threshold=cfg.differential["fdr_threshold"],
            log2fc_threshold=cfg.differential["log2fc_threshold"],
            prefer_paired=cfg.differential["prefer_paired"],
            min_paired_patients=cfg.differential["min_paired_patients"],
            nonparametric=cfg.differential["nonparametric"],
        )
        prot_de = run_differential(
            clean.protein,
            clean.clinical,
            fdr_threshold=cfg.differential["fdr_threshold"],
            log2fc_threshold=cfg.differential["log2fc_threshold"],
            prefer_paired=cfg.differential["prefer_paired"],
            min_paired_patients=cfg.differential["min_paired_patients"],
            nonparametric=cfg.differential["nonparametric"],
        )

        integ = integrate_rna_protein(
            clean.rna,
            clean.protein,
            clean.clinical,
            rna_de,
            prot_de,
            correlation_scope=cfg.integration["correlation_scope"],
            min_samples_for_corr=cfg.integration["min_samples_for_corr"],
            concordance_corr_threshold=cfg.integration["concordance_corr_threshold"],
        )
        cohort_integrations[cohort] = integ

        if mode == "predict":
            # Inference only: never trains. Raises if there is no saved model for this cohort.
            pred_df = predict_with_saved_model(cohort, clean.rna, clean.protein, clean.clinical, cfg.model_dir)
            pred_path = preds_dir / f"{cohort}_predictions.csv"
            pred_df.to_csv(pred_path, index=False)
            artifact_paths.append(pred_path)
            saved_meta, saved_imp = load_latest_model_info(cohort, cfg.model_dir)
            ml_res = {"metadata": saved_meta, "importances": saved_imp}
            ml_status = "predicted_from_saved"
        else:
            ml_res = train_and_save_model(
                cohort, clean.rna, clean.protein, clean.clinical, cfg.model_dir,
                min_samples_per_class=cfg.ml["min_samples_per_class"],
                n_cv_splits=cfg.ml["n_cv_splits"],
                n_estimators=cfg.ml["n_estimators"],
                max_depth=cfg.ml["max_depth"],
                seed=cfg.random_seed,
                retrain=(mode == "retrain"),
            )
            ml_status = ml_res["status"]

        cohort_ml_imp[cohort] = ml_res["importances"]

        # Pathway enrichment against full measured background
        concordant_genes = set(integ.loc[integ["integration_class"].isin(["Concordant Up", "Concordant Down"]), "gene"])
        ora_df = run_ora(
            query_genes=concordant_genes,
            background_genes=set(integ["gene"]),
            gene_sets=gene_sets,
            min_gene_set_size=cfg.enrichment["min_gene_set_size"],
            fdr_threshold=cfg.enrichment["fdr_threshold"],
        )

        # Save per-cohort artifacts
        for fname, df in (
            (f"{cohort}_rna_de.csv", rna_de),
            (f"{cohort}_protein_de.csv", prot_de),
            (f"{cohort}_integration.csv", integ),
            (f"{cohort}_enrichment.csv", ora_df),
        ):
            p = tables_dir / fname
            df.to_csv(p, index=False)
            artifact_paths.append(p)

        meta = ml_res.get("metadata", {})
        cohort_summaries[cohort] = {
            "n_samples": int(clean.clinical.shape[0]),
            "de_test": str(prot_de["test_type"].iloc[0]) if not prot_de.empty else "none",
            "n_concordant_de": len(concordant_genes),
            "ml_status": ml_status,
            "model_version": meta.get("model_version"),
            "cv_mean_auc": meta.get("cv_mean_auc"),
            "weight_file": meta.get("weight_file"),
        }

    cross_df = aggregate_cross_cancer(cohort_integrations)
    cross_path = tables_dir / "cross_cancer_summary.csv"
    cross_df.to_csv(cross_path, index=False)
    artifact_paths.append(cross_path)

    for cohort in target_cohorts:
        # Leave-one-out: replication evidence comes from the OTHER cohorts only.
        prio_df = prioritize_targets(
            cohort_integrations[cohort],
            leave_one_out_cross_cancer(cohort_integrations, cohort),
            cohort_ml_imp[cohort],
            cfg.prioritization["weights"],
        )
        prio_path = tables_dir / f"{cohort}_prioritized_targets.csv"
        prio_df.to_csv(prio_path, index=False)
        artifact_paths.append(prio_path)

    report_outputs = write_reports_and_manifest(
        output_dir=cfg.output_dir,
        input_dir=active_input_dir,
        model_dir=cfg.model_dir,
        mode=mode,
        cohorts=target_cohorts,
        cohort_summaries=cohort_summaries,
        cross_cancer_df=cross_df,
        artifact_paths=artifact_paths,
    )

    return {
        "mode": mode,
        "cohorts": target_cohorts,
        "cohort_summaries": cohort_summaries,
        "reports": report_outputs,
        "input_dir": active_input_dir,
        "output_dir": cfg.output_dir,
        "model_dir": cfg.model_dir,
    }


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OmniProtea Production Proteogenomics Pipeline")
    parser.add_argument("--cohorts", nargs="+", default=None, help="Cohorts to run (default: from cancers.yaml)")
    parser.add_argument("--input-dir", default=None, help="Input directory containing <COHORT>/ CSVs")
    parser.add_argument("--output-dir", default=None, help="Production output directory for artifacts & reports")
    parser.add_argument("--model-dir", default=None, help="Directory for saved versioned model weights")
    parser.add_argument("--config", default=None, help="Path to cancers.yaml")
    parser.add_argument("--mode", choices=["train", "predict", "retrain"], default="train", help="Execution mode")
    parser.add_argument("--demo", action="store_true", help="Generate and run on paired synthetic demo data (written to --input-dir, or data/sample by default)")
    args = parser.parse_args(argv)

    res = run_pipeline(
        cohorts=args.cohorts,
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        model_dir=args.model_dir,
        config_path=args.config,
        mode=args.mode,
        use_demo=args.demo,
    )
    print(f"[OmniProtea] Completed mode={res['mode']} | output={res['output_dir']} | manifest={res['reports']['manifest']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
