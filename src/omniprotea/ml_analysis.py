"""Module 5: Machine-learning analysis (PCA, hierarchical clustering, CV Random Forest, SHAP)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage


@dataclass
class MLResults:
    """Container for unsupervised and supervised ML outputs with evaluation metadata."""

    cohort: str
    pca_coords: pd.DataFrame
    explained_variance_ratio: List[float]
    cluster_assignments: pd.DataFrame
    rf_performed: bool
    rf_reason: str
    rf_metrics: Dict[str, float] = field(default_factory=dict)
    feature_importance: pd.DataFrame = field(default_factory=pd.DataFrame)
    shap_summary: Optional[pd.DataFrame] = None


def _build_joint_feature_matrix(
    rna: pd.DataFrame, protein: pd.DataFrame, clinical: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.Series]:
    """Assemble sample-by-feature matrix combining matched RNA and protein profiles.

    Missing values are median-imputed per feature solely for PCA/ML modeling
    (never altering raw differential expression or correlation tables).
    """
    samples = [s for s in clinical["sample_id"] if s in rna.columns and s in protein.columns]
    shared_genes = sorted(set(rna.index).intersection(protein.index))

    r_sub = rna.loc[shared_genes, samples].copy()
    r_sub.index = [f"{g}_RNA" for g in shared_genes]
    p_sub = protein.loc[shared_genes, samples].copy()
    p_sub.index = [f"{g}_PROT" for g in shared_genes]

    combined = pd.concat([r_sub, p_sub], axis=0).T  # samples x features
    # Median imputation per feature for ML
    medians = combined.median(axis=0, skipna=True).fillna(0.0)
    combined = combined.fillna(medians)

    # Drop zero-variance features
    std = combined.std(axis=0)
    combined = combined.loc[:, std > 1e-8]

    labels = clinical.set_index("sample_id").loc[samples, "sample_type"]
    return combined, labels


def _standardize_matrix(X: pd.DataFrame) -> np.ndarray:
    vals = X.to_numpy(dtype=float)
    mean = vals.mean(axis=0)
    std = vals.std(axis=0)
    std[std == 0] = 1.0
    return (vals - mean) / std


def run_pca(X: pd.DataFrame, clinical: pd.DataFrame, n_components: int = 3) -> Tuple[pd.DataFrame, List[float]]:
    """Run deterministic PCA (via scikit-learn if available, else SVD fallback)."""
    X_scaled = _standardize_matrix(X)
    n_comp = min(n_components, X_scaled.shape[0], X_scaled.shape[1])

    try:
        from sklearn.decomposition import PCA

        pca = PCA(n_components=n_comp, random_state=42)
        coords = pca.fit_transform(X_scaled)
        var_ratio = [round(float(v), 4) for v in pca.explained_variance_ratio_]
    except ImportError:
        u, s, _ = np.linalg.svd(X_scaled, full_matrices=False)
        coords = u[:, :n_comp] * s[:n_comp]
        total_var = np.sum(s**2)
        var_ratio = [round(float((s[i] ** 2) / total_var), 4) for i in range(n_comp)]

    cols = [f"PC{i + 1}" for i in range(n_comp)]
    pca_df = pd.DataFrame(coords, index=X.index, columns=cols).reset_index().rename(columns={"index": "sample_id"})
    pca_df = pca_df.merge(clinical[["sample_id", "sample_type"]], on="sample_id", how="left")
    return pca_df, var_ratio


def run_hierarchical_clustering(
    X: pd.DataFrame, clinical: pd.DataFrame, n_clusters: int = 2
) -> pd.DataFrame:
    """Cluster samples using Ward hierarchical clustering on standardized multi-omics profiles."""
    X_scaled = _standardize_matrix(X)
    if X_scaled.shape[0] < 3:
        out = pd.DataFrame({"sample_id": X.index, "cluster": 1})
        return out.merge(clinical[["sample_id", "sample_type"]], on="sample_id", how="left")

    Z = linkage(X_scaled, method="ward")
    clusters = fcluster(Z, t=n_clusters, criterion="maxclust")
    out = pd.DataFrame({"sample_id": X.index, "cluster": clusters})
    return out.merge(clinical[["sample_id", "sample_type"]], on="sample_id", how="left")


def run_ml_analysis(
    cohort: str,
    rna: pd.DataFrame,
    protein: pd.DataFrame,
    clinical: pd.DataFrame,
    min_samples_per_class: int = 8,
    random_state: int = 42,
    compute_shap: bool = False,
) -> MLResults:
    """Execute PCA, hierarchical clustering, and guarded stratified-CV Random Forest."""
    X, y_series = _build_joint_feature_matrix(rna, protein, clinical)
    pca_df, var_ratio = run_pca(X, clinical, n_components=3)
    cluster_df = run_hierarchical_clustering(X, clinical, n_clusters=2)

    class_counts = y_series.value_counts().to_dict()
    tumor_n = int(class_counts.get("Tumor", 0))
    normal_n = int(class_counts.get("Normal", 0))

    if tumor_n < min_samples_per_class or normal_n < min_samples_per_class:
        return MLResults(
            cohort=cohort,
            pca_coords=pca_df,
            explained_variance_ratio=var_ratio,
            cluster_assignments=cluster_df,
            rf_performed=False,
            rf_reason=(
                f"Random Forest skipped: requires >= {min_samples_per_class} samples per class "
                f"(found Tumor={tumor_n}, Normal={normal_n})."
            ),
        )

    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import StratifiedKFold, cross_validate
    except ImportError:
        return MLResults(
            cohort=cohort,
            pca_coords=pca_df,
            explained_variance_ratio=var_ratio,
            cluster_assignments=cluster_df,
            rf_performed=False,
            rf_reason="scikit-learn is not installed in this environment; install requirements.txt to enable Random Forest.",
        )

    y = (y_series == "Tumor").astype(int).to_numpy()
    n_splits = min(5, tumor_n, normal_n)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=6,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    scores = cross_validate(
        clf,
        X,
        y,
        cv=cv,
        scoring=["accuracy", "roc_auc", "f1"],
        return_train_score=False,
    )

    clf.fit(X, y)
    feat_imp = (
        pd.DataFrame(
            {
                "feature": X.columns,
                "gene_symbol": [c.rsplit("_", 1)[0] for c in X.columns],
                "modality": [c.rsplit("_", 1)[1] for c in X.columns],
                "importance": clf.feature_importances_,
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    shap_df = None
    if compute_shap:
        try:
            import shap

            explainer = shap.TreeExplainer(clf)
            shap_vals = explainer.shap_values(X)
            # Handle binary classification output shapes across SHAP versions
            if isinstance(shap_vals, list):
                sv = np.abs(shap_vals[1]).mean(axis=0)
            elif shap_vals.ndim == 3:
                sv = np.abs(shap_vals[:, :, 1]).mean(axis=0)
            else:
                sv = np.abs(shap_vals).mean(axis=0)
            shap_df = (
                pd.DataFrame({"feature": X.columns, "mean_abs_shap": sv})
                .sort_values("mean_abs_shap", ascending=False)
                .reset_index(drop=True)
            )
        except Exception:
            shap_df = None

    metrics = {
        "cv_folds": int(n_splits),
        "cv_accuracy_mean": round(float(np.mean(scores["test_accuracy"])), 4),
        "cv_roc_auc_mean": round(float(np.mean(scores["test_roc_auc"])), 4),
        "cv_f1_mean": round(float(np.mean(scores["test_f1"])), 4),
    }

    return MLResults(
        cohort=cohort,
        pca_coords=pca_df,
        explained_variance_ratio=var_ratio,
        cluster_assignments=cluster_df,
        rf_performed=True,
        rf_reason=f"Evaluated via {n_splits}-fold stratified cross-validation (Tumor={tumor_n}, Normal={normal_n}).",
        rf_metrics=metrics,
        feature_importance=feat_imp,
        shap_summary=shap_df,
    )
