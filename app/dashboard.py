"""Module 8: Interactive Streamlit dashboard for OmniProtea."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import sys

import pandas as pd
import plotly.express as px
import streamlit as st

# Ensure src/ is importable even if package is not installed in editable mode
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from omniprotea.config import AnalysisConfig, PROCESSED_DATA_DIR, RAW_DATA_DIR, SAMPLE_DATA_DIR
from omniprotea.enrichment import build_string_db_url
from omniprotea.pipeline import run_pan_cancer_pipeline
from omniprotea.reporting import generate_markdown_report


st.set_page_config(
    page_title="OmniProtea — Pan-Cancer Proteogenomics",
    page_icon="🧬",
    layout="wide",
)

st.title("🧬 OmniProtea: Pan-Cancer Proteogenomics Discovery Platform")
st.caption("Connecting RNA and protein evidence to discover cancer-associated molecular signatures.")


@st.cache_data(show_spinner="Running OmniProtea proteogenomics pipeline...")
def _run_cached_pipeline(
    cohorts_tuple: tuple[str, ...],
    data_dir_str: str,
    fdr_threshold: float,
    log2fc_threshold: float,
    corr_threshold: float,
):
    cfg = AnalysisConfig(
        fdr_threshold=fdr_threshold,
        log2fc_threshold=log2fc_threshold,
        concordance_corr_threshold=corr_threshold,
    )
    return run_pan_cancer_pipeline(
        cohorts=list(cohorts_tuple),
        data_dir=Path(data_dir_str),
        output_dir=PROCESSED_DATA_DIR,
        config=cfg,
        auto_generate_demo=(Path(data_dir_str) == SAMPLE_DATA_DIR),
    )


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("Analysis Controls")
    dataset_mode = st.radio(
        "Dataset Source",
        options=["Demo Cohorts (Synthetic)", "Local Raw Cohorts (data/raw)"],
        index=0,
    )
    active_data_dir = SAMPLE_DATA_DIR if dataset_mode.startswith("Demo") else RAW_DATA_DIR

    selected_cohorts = st.multiselect(
        "Cancer Cohorts",
        options=["BRCA", "COAD", "OV"],
        default=["BRCA", "COAD", "OV"],
    )

    st.subheader("Statistical Thresholds")
    fdr_thresh = st.slider("BH-FDR Threshold", 0.001, 0.20, 0.05, step=0.005)
    fc_thresh = st.slider("|log2FC| Threshold", 0.25, 3.0, 1.0, step=0.25)
    corr_thresh = st.slider("Concordance Spearman rho", 0.10, 0.85, 0.40, step=0.05)

    st.divider()
    st.info(
        "High candidate priority scores reflect statistical & multi-omics convergence — "
        "not proof of biological causality or therapeutic efficacy."
    )

if not selected_cohorts:
    st.warning("Select at least one cancer cohort in the sidebar to run the analysis.")
    st.stop()

try:
    results = _run_cached_pipeline(
        tuple(selected_cohorts),
        str(active_data_dir),
        fdr_thresh,
        fc_thresh,
        corr_thresh,
    )
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

active_cohort = st.selectbox("Inspect Cohort", options=selected_cohorts, index=0)
art = results["cohorts"][active_cohort]
cross_cancer = results["cross_cancer"]

prov = art["bundle"].provenance
qc = art["aligned"].report
rna_de = art["rna_de"]
prot_de = art["protein_de"]
integrated = art["integrated"]
prioritized = art["prioritized"]
enrichment = art["enrichment"]
ml_res = art["ml"]

if prov.is_synthetic_demo:
    st.warning(
        f"**Synthetic Demo Mode ({active_cohort}):** Displaying deterministic synthetic data for workflow verification. "
        "Place CPTAC/PDC/TCGA matrices in `data/raw/` and switch Dataset Source to analyse real cohorts."
    )

tabs = st.tabs(
    [
        "1. Overview & QC",
        "2. Differential Expression",
        "3. RNA–Protein Integration",
        "4. Machine Learning",
        "5. Cross-Cancer Comparison",
        "6. Candidate Prioritisation",
        "7. Downloads & Reports",
    ]
)

# ---------------------------------------------------------------------------
# Tab 1: Overview & QC
# ---------------------------------------------------------------------------
with tabs[0]:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Matched Samples", qc.matched_samples)
    c2.metric("Tumor / Normal", f"{qc.tumor_samples} / {qc.normal_samples}")
    c3.metric("Shared RNA–Protein Genes", qc.shared_genes)
    n_conc = int(integrated["concordance_class"].str.startswith("Concordant").sum())
    c4.metric("Concordant Signatures", n_conc)

    col_left, col_right = st.columns([1.2, 1.0])
    with col_left:
        st.subheader("Concordance & Discordance Breakdown")
        counts = integrated["concordance_class"].value_counts().reset_index()
        counts.columns = ["Class", "Genes"]
        fig_bar = px.bar(counts, x="Class", y="Genes", color="Class", text="Genes")
        fig_bar.update_layout(showlegend=False, xaxis_tickangle=-20)
        st.plotly_chart(fig_bar, width='stretch')

    with col_right:
        st.subheader("Provenance & Preprocessing Audit")
        st.json({"provenance": prov.to_dict(), "qc": asdict(qc)})

# ---------------------------------------------------------------------------
# Tab 2: Differential Expression
# ---------------------------------------------------------------------------
with tabs[1]:
    st.subheader(f"{active_cohort} Differential Expression (Tumor vs Normal)")
    col_r, col_p = st.columns(2)

    with col_r:
        fig_rna = px.scatter(
            rna_de,
            x="log2fc",
            y="neg_log10_fdr",
            color="de_status",
            hover_name="gene_symbol",
            title="RNA-seq Volcano Plot",
            labels={"log2fc": "RNA log2 Fold Change", "neg_log10_fdr": "-log10(BH-FDR)"},
        )
        st.plotly_chart(fig_rna, width='stretch')
        st.dataframe(rna_de.head(20), width='stretch')

    with col_p:
        fig_prot = px.scatter(
            prot_de,
            x="log2fc",
            y="neg_log10_fdr",
            color="de_status",
            hover_name="gene_symbol",
            title="Proteomics Volcano Plot",
            labels={"log2fc": "Protein log2 Fold Change", "neg_log10_fdr": "-log10(BH-FDR)"},
        )
        st.plotly_chart(fig_prot, width='stretch')
        st.dataframe(prot_de.head(20), width='stretch')

# ---------------------------------------------------------------------------
# Tab 3: RNA-Protein Integration
# ---------------------------------------------------------------------------
with tabs[2]:
    st.subheader(f"{active_cohort} Matched-Sample RNA–Protein Integration")
    fig_quad = px.scatter(
        integrated,
        x="rna_log2fc",
        y="protein_log2fc",
        color="concordance_class",
        hover_name="gene_symbol",
        hover_data=["spearman_rho", "pearson_r", "n_matched"],
        title="RNA log2FC vs Protein log2FC (Concordance Quadrant Plot)",
        labels={"rna_log2fc": "RNA log2FC", "protein_log2fc": "Protein log2FC"},
    )
    fig_quad.add_hline(y=0, line_dash="dash", line_color="gray")
    fig_quad.add_vline(x=0, line_dash="dash", line_color="gray")
    st.plotly_chart(fig_quad, width='stretch')

    st.subheader("Inspect Single Gene (Matched Patient Samples)")
    gene_choice = st.selectbox("Select Gene Symbol", options=integrated["gene_symbol"].tolist())
    aligned = art["aligned"]
    if gene_choice in aligned.rna.index and gene_choice in aligned.protein.index:
        gene_df = pd.DataFrame(
            {
                "sample_id": aligned.clinical["sample_id"],
                "sample_type": aligned.clinical["sample_type"],
                "RNA": aligned.rna.loc[gene_choice, aligned.clinical["sample_id"]].values,
                "Protein": aligned.protein.loc[gene_choice, aligned.clinical["sample_id"]].values,
            }
        ).dropna()
        fig_gene = px.scatter(
            gene_df,
            x="RNA",
            y="Protein",
            color="sample_type",
            hover_name="sample_id",
            title=f"{gene_choice}: Matched RNA vs Protein Expression ({active_cohort})",
        )
        st.plotly_chart(fig_gene, width='stretch')

    st.dataframe(integrated, width='stretch')

# ---------------------------------------------------------------------------
# Tab 4: Machine Learning
# ---------------------------------------------------------------------------
with tabs[3]:
    st.subheader(f"{active_cohort} Unsupervised & Supervised ML Analysis")
    col_pca, col_rf = st.columns([1.2, 1.0])

    with col_pca:
        var_pct = [round(v * 100, 1) for v in ml_res.explained_variance_ratio]
        x_label = f"PC1 ({var_pct[0]}%)" if len(var_pct) > 0 else "PC1"
        y_label = f"PC2 ({var_pct[1]}%)" if len(var_pct) > 1 else "PC2"
        fig_pca = px.scatter(
            ml_res.pca_coords,
            x="PC1",
            y="PC2",
            color="sample_type",
            hover_name="sample_id",
            title="Multi-Omics PCA (Matched RNA + Protein)",
            labels={"PC1": x_label, "PC2": y_label},
        )
        st.plotly_chart(fig_pca, width='stretch')

    with col_rf:
        st.markdown("**Random Forest Classification (Stratified CV)**")
        st.caption(ml_res.rf_reason)
        if ml_res.rf_performed:
            m1, m2, m3 = st.columns(3)
            m1.metric("CV Accuracy", f"{ml_res.rf_metrics['cv_accuracy_mean']:.3f}")
            m2.metric("CV ROC-AUC", f"{ml_res.rf_metrics['cv_roc_auc_mean']:.3f}")
            m3.metric("CV F1", f"{ml_res.rf_metrics['cv_f1_mean']:.3f}")

            top_imp = ml_res.feature_importance.head(15)
            fig_imp = px.bar(
                top_imp[::-1],
                x="importance",
                y="feature",
                color="modality",
                orientation="h",
                title="Top 15 Predictive Features",
            )
            st.plotly_chart(fig_imp, width='stretch')
        else:
            st.info("Random Forest metrics unavailable for this cohort/environment.")

# ---------------------------------------------------------------------------
# Tab 5: Cross-Cancer Comparison
# ---------------------------------------------------------------------------
with tabs[4]:
    st.subheader("Pan-Cancer Shared vs Cancer-Specific Signatures")
    top_genes = cross_cancer.signature_summary.head(25)["gene_symbol"].tolist()
    heat_df = cross_cancer.protein_log2fc_matrix.loc[top_genes]
    fig_heat = px.imshow(
        heat_df,
        color_continuous_scale="RdBu_r",
        color_continuous_midpoint=0,
        aspect="auto",
        title="Cross-Cancer Protein log2FC Heatmap (Top 25 Pan-Cancer Genes)",
    )
    st.plotly_chart(fig_heat, width='stretch')
    st.dataframe(cross_cancer.signature_summary, width='stretch')

# ---------------------------------------------------------------------------
# Tab 6: Candidate Prioritisation & Pathway Enrichment
# ---------------------------------------------------------------------------
with tabs[5]:
    st.subheader(f"{active_cohort} Explainable Candidate Prioritisation")
    top_n = st.slider("Number of Top Candidates to Plot", 5, 25, 12)
    top_cand = prioritized.head(top_n)

    fig_score = px.bar(
        top_cand[::-1],
        x="priority_score",
        y="gene_symbol",
        color="concordance_class",
        orientation="h",
        hover_data=["evidence_summary"],
        title=f"Top {top_n} Prioritised Candidates (0–100 Composite Evidence Score)",
    )
    st.plotly_chart(fig_score, width='stretch')
    st.dataframe(prioritized, width='stretch')

    st.subheader("Pathway Over-Representation & STRING PPI")
    st.dataframe(enrichment, width='stretch')
    string_url = build_string_db_url(top_cand["gene_symbol"].tolist())
    st.markdown(f"[Open Top {top_n} Candidates in STRING-DB Protein Interaction Network]({string_url})")

# ---------------------------------------------------------------------------
# Tab 7: Downloads & Reports
# ---------------------------------------------------------------------------
with tabs[6]:
    st.subheader("Export Processed Results & Analysis Report")
    md_report = generate_markdown_report(
        cohort=active_cohort,
        provenance=prov.to_dict(),
        qc_report=asdict(qc),
        integration_df=integrated,
        prioritized_df=prioritized,
        enrichment_df=enrichment,
        ml_metrics={
            "rf_performed": ml_res.rf_performed,
            "rf_reason": ml_res.rf_reason,
            "metrics": ml_res.rf_metrics,
        },
    )

    d1, d2, d3 = st.columns(3)
    d1.download_button(
        "Download Integration CSV",
        data=integrated.to_csv(index=False).encode("utf-8"),
        file_name=f"{active_cohort}_rna_protein_integration.csv",
        mime="text/csv",
    )
    d2.download_button(
        "Download Prioritised Candidates CSV",
        data=prioritized.to_csv(index=False).encode("utf-8"),
        file_name=f"{active_cohort}_prioritized_candidates.csv",
        mime="text/csv",
    )
    d3.download_button(
        "Download Analysis Report (.md)",
        data=md_report.encode("utf-8"),
        file_name=f"{active_cohort}_analysis_report.md",
        mime="text/markdown",
    )

    with st.expander("Preview Markdown Report"):
        st.markdown(md_report)
