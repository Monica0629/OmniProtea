"""Markdown + HTML reporting and SHA-256 verified production run manifests."""
from __future__ import annotations

from datetime import datetime, timezone
import html
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import pandas as pd

from omniprotea import __version__
from omniprotea.enrichment import build_string_url
from omniprotea.utils import sha256_file

__all__ = ["sha256_file", "write_reports_and_manifest"]

_INPUT_FILE_NAMES = ("rna_expression.csv", "protein_abundance.csv", "clinical_metadata.csv", "provenance.json")

_SAFEGUARDS = [
    "Differential testing uses patient-paired tests (`patient_id`) whenever sufficient matched Tumor/Normal pairs exist.",
    "RNA–protein correlations are computed strictly within Tumor samples (`tumor_only`) to prevent group-shift inflation.",
    "ML cross-validation is strictly grouped by `patient_id` with zero train/test patient overlap; imputation uses training folds only.",
    "Biological priority scores exclude ML weights, and cross-cancer evidence is leave-one-out, so nothing is counted twice.",
    "Cross-cancer support requires agreement in direction (Up in one cohort and Down in another is not shared).",
]


def _fmt_version(v: Any) -> str:
    return f"v{v}" if v is not None else "-"


def _fmt_auc(v: Any) -> str:
    return f"{float(v):.3f}" if isinstance(v, (int, float)) and v == v else "N/A"


def _describe_file(path: Path, root: Path, root_label: str) -> Dict[str, Any]:
    resolved = path.resolve()
    try:
        rel = str(resolved.relative_to(root.resolve()))
    except ValueError:
        rel = resolved.name
    return {
        "path": str(resolved),
        "root": root_label,
        "relative_path": rel,
        "size_bytes": resolved.stat().st_size,
        "sha256": sha256_file(resolved),
    }


def write_reports_and_manifest(
    output_dir: Path,
    input_dir: Path,
    model_dir: Path,
    mode: str,
    cohorts: List[str],
    cohort_summaries: Dict[str, Dict[str, Any]],
    cross_cancer_df: pd.DataFrame,
    artifact_paths: List[Path],
) -> Dict[str, Path]:
    """Write Markdown report, HTML report, and production run_manifest.json."""
    reports_dir = output_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    top_pan = cross_cancer_df[cross_cancer_df["cross_cancer_score"] > 0].head(15)
    string_url: Optional[str] = build_string_url(top_pan["gene"].tolist()) if not top_pan.empty else None

    md_lines = [
        "# OmniProtea Production Report",
        "",
        f"- **Generated (UTC):** {datetime.now(timezone.utc).isoformat()}",
        f"- **Pipeline Version:** {__version__}",
        f"- **Run Mode:** `{mode}`",
        f"- **Input Path:** `{input_dir}`",
        f"- **Output Path:** `{output_dir}`",
        f"- **Model Weights Path:** `{model_dir}`",
        f"- **Cohorts Analyzed:** {', '.join(cohorts)}",
        "",
        "## Per-Cohort Statistical & Model Summary",
        "",
        "| Cohort | Aligned Samples | DE Test | Concordant DE Genes | Model Status | Model Version | Grouped-CV AUC |",
        "| :--- | ---: | :--- | ---: | :--- | ---: | ---: |",
    ]
    for c in cohorts:
        s = cohort_summaries[c]
        md_lines.append(
            f"| {c} | {s['n_samples']} | {s['de_test']} | {s['n_concordant_de']} | "
            f"{s['ml_status']} | {_fmt_version(s.get('model_version'))} | {_fmt_auc(s.get('cv_mean_auc'))} |"
        )

    md_lines.extend(["", "## Top Cross-Cancer Candidates", ""])
    if top_pan.empty:
        md_lines.append("No gene was concordant (RNA and protein, same direction) in any cohort.")
    else:
        md_lines.extend([
            "| Gene | Label | Direction | Concordant Cohorts | Cross-Cancer Score | Mean Protein log2FC | Mean Tumor Spearman r |",
            "| :--- | :--- | :--- | :--- | ---: | ---: | ---: |",
        ])
        for _, r in top_pan.iterrows():
            sp = f"{r['mean_spearman_tumor']:.3f}" if pd.notna(r["mean_spearman_tumor"]) else "NA"
            md_lines.append(
                f"| {r['gene']} | {r['cross_cancer_label']} | {r['consensus_direction']} | {r['concordant_cohorts'] or '-'} | "
                f"{r['cross_cancer_score']:.3f} | {r['mean_prot_log2fc']:.3f} | {sp} |"
            )
        md_lines.extend(["", f"STRING Network Link (top candidates): {string_url}"])

    md_lines.extend(["", "## Methodological Safeguards Active in This Run"])
    md_lines.extend(f"- {line}" for line in _SAFEGUARDS)

    md_path = reports_dir / "summary_report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # ---- Self-contained HTML report (same content as the Markdown report)
    e = html.escape
    table_rows = "".join(
        f"<tr><td>{e(c)}</td><td>{cohort_summaries[c]['n_samples']}</td>"
        f"<td>{e(str(cohort_summaries[c]['de_test']))}</td>"
        f"<td>{cohort_summaries[c]['n_concordant_de']}</td>"
        f"<td>{e(str(cohort_summaries[c]['ml_status']))}</td>"
        f"<td>{_fmt_version(cohort_summaries[c].get('model_version'))}</td>"
        f"<td>{_fmt_auc(cohort_summaries[c].get('cv_mean_auc'))}</td></tr>"
        for c in cohorts
    )
    if top_pan.empty:
        cross_html = "<p>No gene was concordant (RNA and protein, same direction) in any cohort.</p>"
    else:
        cross_rows = "".join(
            f"<tr><td>{e(str(r['gene']))}</td><td>{e(str(r['cross_cancer_label']))}</td>"
            f"<td>{e(str(r['consensus_direction']))}</td><td>{e(str(r['concordant_cohorts'] or '-'))}</td>"
            f"<td>{r['cross_cancer_score']:.3f}</td><td>{r['mean_prot_log2fc']:.3f}</td></tr>"
            for _, r in top_pan.iterrows()
        )
        cross_html = (
            "<table><thead><tr><th>Gene</th><th>Label</th><th>Direction</th><th>Concordant Cohorts</th>"
            "<th>Score</th><th>Mean Protein log2FC</th></tr></thead>"
            f"<tbody>{cross_rows}</tbody></table>"
            f'<p><a href="{e(string_url or "")}">Open Top Candidates in STRING</a></p>'
        )
    safeguards_html = "".join(f"<li>{e(line).replace('`', '')}</li>" for line in _SAFEGUARDS)
    html_doc = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>OmniProtea Production Report</title>
<style>
body{{font-family:-apple-system,Segoe UI,sans-serif;max-width:980px;margin:2rem auto;padding:0 1rem;color:#1f2937}}
h1,h2{{color:#0f172a}} table{{border-collapse:collapse;width:100%;margin:1rem 0}}
th,td{{border:1px solid #d1d5db;padding:8px 10px;text-align:left}} th{{background:#f3f4f6}}
code{{background:#f3f4f6;padding:2px 5px;border-radius:4px}}
</style></head><body>
<h1>OmniProtea Production Report</h1>
<p><strong>Version:</strong> {e(__version__)} | <strong>Mode:</strong> <code>{e(mode)}</code> | <strong>Input:</strong> <code>{e(str(input_dir))}</code> | <strong>Output:</strong> <code>{e(str(output_dir))}</code></p>
<h2>Per-Cohort Summary</h2>
<table><thead><tr><th>Cohort</th><th>Samples</th><th>DE Test</th><th>Concordant DE</th><th>Model Status</th><th>Version</th><th>Grouped-CV AUC</th></tr></thead>
<tbody>{table_rows}</tbody></table>
<h2>Top Cross-Cancer Candidates</h2>
{cross_html}
<h2>Methodological Safeguards Active in This Run</h2>
<ul>{safeguards_html}</ul>
</body></html>'''
    html_path = reports_dir / "summary_report.html"
    html_path.write_text(html_doc, encoding="utf-8")

    # ---- Manifest: outputs, saved model files, and the exact inputs consumed (all SHA-256 verified)
    all_artifacts = [p for p in list(artifact_paths) + [md_path, html_path] if p.exists()]
    model_files = sorted(
        f for c in cohorts if (model_dir / c).is_dir() for f in (model_dir / c).iterdir() if f.is_file()
    )
    input_files = sorted(
        f for c in cohorts for name in _INPUT_FILE_NAMES if (f := input_dir / c / name).exists()
    )
    manifest = {
        "pipeline": "OmniProtea",
        "version": __version__,
        "mode": mode,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "paths": {
            "input_dir": str(input_dir.resolve()),
            "output_dir": str(output_dir.resolve()),
            "model_dir": str(model_dir.resolve()),
        },
        "cohorts": cohorts,
        "cohort_summaries": cohort_summaries,
        "artifacts": [_describe_file(p, output_dir, "output_dir") for p in all_artifacts],
        "model_files": [_describe_file(p, model_dir, "model_dir") for p in model_files],
        "input_files": [_describe_file(p, input_dir, "input_dir") for p in input_files],
    }
    manifest_path = output_dir / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return {"markdown": md_path, "html": html_path, "manifest": manifest_path}
