"""Module 8b: Exportable Markdown and HTML analysis reports."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Dict

import pandas as pd


def generate_markdown_report(
    cohort: str,
    provenance: Dict[str, object],
    qc_report: Dict[str, object],
    integration_df: pd.DataFrame,
    prioritized_df: pd.DataFrame,
    enrichment_df: pd.DataFrame,
    ml_metrics: Dict[str, object],
    output_path: Path | str | None = None,
) -> str:
    """Create a reproducible Markdown summary report for a cohort analysis."""
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    class_counts = integration_df["concordance_class"].value_counts().to_dict()
    top10 = prioritized_df.head(10)[
        [
            "rank",
            "gene_symbol",
            "priority_score",
            "concordance_class",
            "rna_log2fc",
            "protein_log2fc",
            "spearman_rho",
        ]
    ]

    lines = [
        f"# OmniProtea Analysis Report — {cohort}",
        "",
        f"**Generated:** {now}  ",
        f"**Dataset Source:** {provenance.get('source', 'Unspecified')} ({provenance.get('version', 'n/a')})  ",
        f"**RNA Platform:** {provenance.get('rna_platform', 'n/a')}  ",
        f"**Proteomics Platform:** {provenance.get('proteomics_platform', 'n/a')}  ",
        "",
        "> **Scientific Disclaimer:** Ranked candidates reflect statistical and computational evidence only. "
        "High scores do not establish biological causality, cancer-driver status, or therapeutic efficacy.",
        "",
        "## 1. Cohort & QC Summary",
        f"- Matched samples: **{qc_report.get('matched_samples')}** (Tumor: {qc_report.get('tumor_samples')}, Normal: {qc_report.get('normal_samples')})",
        f"- Shared RNA–protein genes analysed: **{qc_report.get('shared_genes')}**",
        f"- Raw missingness (RNA / Protein): {qc_report.get('rna_missing_rate_before')} / {qc_report.get('protein_missing_rate_before')}",
        f"- Batch note: {qc_report.get('batch_note')}",
        "",
        "## 2. RNA–Protein Concordance Summary",
    ]
    for label, count in class_counts.items():
        lines.append(f"- **{label}:** {count}")

    lines.extend(
        [
            "",
            "## 3. Machine Learning Summary",
            f"- Random Forest executed: **{ml_metrics.get('rf_performed', False)}**",
            f"- Note: {ml_metrics.get('rf_reason', 'N/A')}",
        ]
    )
    if ml_metrics.get("metrics"):
        for k, v in ml_metrics["metrics"].items():
            lines.append(f"- `{k}`: {v}")

    lines.extend(
        [
            "",
            "## 4. Top 10 Prioritised Candidates",
            "",
            "| Rank | Gene | Priority Score | Class | RNA log2FC | Protein log2FC | Spearman rho |",
            "|---:|---|---:|---|---:|---:|---:|",
        ]
    )
    for _, r in top10.iterrows():
        lines.append(
            f"| {int(r['rank'])} | {r['gene_symbol']} | {r['priority_score']:.2f} | "
            f"{r['concordance_class']} | {r['rna_log2fc']:.2f} | {r['protein_log2fc']:.2f} | {r['spearman_rho']:.2f} |"
        )

    lines.extend(["", "## 5. Pathway Over-Representation (Top 5)", ""])
    if enrichment_df is not None and not enrichment_df.empty:
        lines.append("| Pathway | Overlap | Adj. p-value | Genes |")
        lines.append("|---|---:|---:|---|")
        for _, r in enrichment_df.head(5).iterrows():
            lines.append(
                f"| {r['pathway']} | {int(r['overlap_count'])}/{int(r['pathway_size_in_bg'])} | "
                f"{r['adj_p_value']:.4g} | {r['overlap_genes']} |"
            )
    else:
        lines.append("No enriched pathways found for the current candidate threshold.")

    md = "\n".join(lines) + "\n"
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(md, encoding="utf-8")
    return md
