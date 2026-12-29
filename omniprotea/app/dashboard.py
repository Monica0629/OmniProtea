"""Streamlit dashboard for exploring OmniProtea production artifacts and saved models."""
from __future__ import annotations

import json
from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(page_title="OmniProtea Dashboard", layout="wide")
st.title("OmniProtea — Cancer Proteogenomics Production Explorer")

out_dir = Path(st.sidebar.text_input("Production Artifacts Path", value="artifacts_prod"))
manifest_path = out_dir / "run_manifest.json"

if not manifest_path.exists():
    st.warning(f"No run_manifest.json found in {out_dir}. Run `python run_all.py --demo --output-dir {out_dir}` first.")
    st.stop()

manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
st.sidebar.success(f"Loaded manifest ({manifest['mode']}) — {len(manifest['cohorts'])} cohorts")

cohort = st.sidebar.selectbox("Select Cohort", manifest["cohorts"])
prio_path = out_dir / "tables" / f"{cohort}_prioritized_targets.csv"
cross_path = out_dir / "tables" / "cross_cancer_summary.csv"
ora_path = out_dir / "tables" / f"{cohort}_enrichment.csv"

col1, col2 = st.columns(2)
with col1:
    st.subheader(f"{cohort} Prioritized Targets (ML Support Separated)")
    if prio_path.exists():
        st.dataframe(pd.read_csv(prio_path).head(25), width="stretch")
with col2:
    st.subheader("Saved Model Metadata & Cohort Summary")
    st.json(manifest["cohort_summaries"][cohort])
    if ora_path.exists():
        st.subheader(f"{cohort} Pathway Enrichment (GMT / Full Background)")
        st.dataframe(pd.read_csv(ora_path).head(10), width="stretch")

if cross_path.exists():
    st.subheader("Cross-Cancer Summary")
    st.dataframe(pd.read_csv(cross_path).head(30), width="stretch")
