"""Patient-grouped CV ML analysis, saved model weights, inference, and versioned retraining."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import pickle
from typing import Any, Dict, Iterable, List, Tuple
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import rankdata

from omniprotea.utils import sha256_file

try:
    import joblib
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import roc_auc_score, f1_score
    from sklearn.model_selection import StratifiedGroupKFold, GroupKFold
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


class _NumpyL2LogReg:
    """Lightweight L2-regularized logistic regression fallback when scikit-learn is unavailable."""

    def __init__(self, l2: float = 1.0):
        self.l2 = l2
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        z = np.clip(z, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-z))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_NumpyL2LogReg":
        self.mean_ = X.mean(axis=0)
        self.std_ = np.where(X.std(axis=0) > 1e-8, X.std(axis=0), 1.0)
        Xs = (X - self.mean_) / self.std_
        n, d = Xs.shape

        def loss_and_grad(params: np.ndarray):
            w = params[:-1]
            b = params[-1]
            p = self._sigmoid(Xs @ w + b)
            eps = 1e-12
            loss = -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)) + 0.5 * self.l2 * np.sum(w * w) / n
            diff = (p - y) / n
            gw = Xs.T @ diff + (self.l2 / n) * w
            gb = np.sum(diff)
            return loss, np.append(gw, gb)

        res = minimize(loss_and_grad, np.zeros(d + 1), jac=True, method="L-BFGS-B", options={"maxiter": 200})
        self.coef_ = res.x[:-1]
        self.intercept_ = float(res.x[-1])
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xs = (X - self.mean_) / self.std_
        p1 = self._sigmoid(Xs @ self.coef_ + self.intercept_)
        return np.column_stack([1.0 - p1, p1])

    @property
    def feature_importances_(self) -> np.ndarray:
        w = np.abs(self.coef_)
        total = float(w.sum())
        return w / total if total > 0 else np.zeros_like(w)


def _compute_auc_numpy(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Mann-Whitney AUC with average ranks for ties."""
    pos = y_true == 1
    neg = y_true == 0
    if pos.sum() == 0 or neg.sum() == 0:
        return float("nan")
    ranks = rankdata(y_score)
    u = ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2.0
    return float(u / (pos.sum() * neg.sum()))


def make_patient_grouped_splits(
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Generate deterministic patient-grouped CV splits with ZERO patient_id leakage."""
    unique_groups = np.unique(groups)
    k = min(n_splits, len(unique_groups))
    if k < 2:
        raise ValueError("Need at least 2 unique patients for patient-grouped CV.")

    if HAS_SKLEARN:
        try:
            splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
            return list(splitter.split(np.zeros(len(y)), y, groups))
        except ValueError:
            splitter = GroupKFold(n_splits=k)
            return list(splitter.split(np.zeros(len(y)), y, groups))

    rng = np.random.default_rng(seed)
    shuffled_groups = rng.permutation(unique_groups)
    folds = np.array_split(shuffled_groups, k)
    splits = []
    for f_groups in folds:
        test_mask = np.isin(groups, f_groups)
        train_idx = np.where(~test_mask)[0]
        test_idx = np.where(test_mask)[0]
        splits.append((train_idx, test_idx))
    return splits


def _build_feature_matrix(
    rna: pd.DataFrame,
    protein: pd.DataFrame,
    clinical: pd.DataFrame,
    feature_genes: List[str] | None = None,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, List[str]]:
    """Build the sample x (RNA_*, PROT_*) feature table. Missing values are left as NaN here and
    imputed later with TRAINING-set medians only (never with medians that include held-out samples)."""
    common_genes = sorted(set(rna.index) & set(protein.index)) if feature_genes is None else list(feature_genes)
    samples = clinical["sample_id"].tolist()

    r_sub = rna.reindex(common_genes)[samples].T.add_prefix("RNA_")
    p_sub = protein.reindex(common_genes)[samples].T.add_prefix("PROT_")
    X = pd.concat([r_sub, p_sub], axis=1)

    y = (clinical["sample_type"].to_numpy() == "Tumor").astype(int)
    groups = clinical["patient_id"].astype(str).to_numpy()
    return X, y, groups, common_genes


def _column_medians(X: np.ndarray) -> np.ndarray:
    """Per-feature medians ignoring NaN (all-NaN columns become 0)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(X, axis=0)
    return np.where(np.isnan(med), 0.0, med)


def _impute(X: np.ndarray, medians: np.ndarray) -> np.ndarray:
    """Fill NaNs with the supplied per-feature medians."""
    out = np.array(X, dtype=float, copy=True)
    rows, cols = np.where(np.isnan(out))
    out[rows, cols] = np.asarray(medians, dtype=float)[cols]
    return out


def _data_fingerprint(sample_ids: Iterable[str], genes: Iterable[str]) -> str:
    """Order-independent hash of the sample set and feature-gene set a model was trained on."""
    payload = "\n".join(sorted(map(str, sample_ids))) + "\x00" + "\n".join(sorted(map(str, genes)))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _next_model_version(cohort_model_dir: Path) -> int:
    existing = sorted(cohort_model_dir.glob("model_v*.meta.json"))
    if not existing:
        return 1
    nums = []
    for p in existing:
        stem = p.name.replace("model_v", "").replace(".meta.json", "")
        if stem.isdigit():
            nums.append(int(stem))
    return max(nums, default=0) + 1


def _save_artifact(model_obj: Any, path: Path) -> str:
    if HAS_SKLEARN:
        joblib.dump(model_obj, path)
        return "joblib"
    with path.open("wb") as fh:
        pickle.dump(model_obj, fh)
    return "pickle"


def _load_artifact(path: Path, serializer: str) -> Any:
    if serializer == "joblib":
        if not HAS_SKLEARN:
            raise RuntimeError(f"{path.name} was saved with joblib/scikit-learn, which is not installed here.")
        return joblib.load(path)
    with path.open("rb") as fh:
        return pickle.load(fh)


def load_latest_model_info(cohort: str, model_dir: str | Path) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Return (metadata, gene-level importances) of the latest saved model for a cohort, without training."""
    cohort_model_dir = Path(model_dir) / cohort
    latest_meta_path = cohort_model_dir / "latest.meta.json"
    if not latest_meta_path.exists():
        raise FileNotFoundError(f"No saved model found for {cohort} in {cohort_model_dir}")
    meta = json.loads(latest_meta_path.read_text(encoding="utf-8"))
    imp_path = cohort_model_dir / f"model_v{meta['model_version']}.importances.csv"
    imp_df = pd.read_csv(imp_path) if imp_path.exists() else pd.DataFrame(columns=["gene", "ml_classifier_support"])
    return meta, imp_df


def train_and_save_model(
    cohort: str,
    rna: pd.DataFrame,
    protein: pd.DataFrame,
    clinical: pd.DataFrame,
    model_dir: str | Path,
    min_samples_per_class: int = 8,
    n_cv_splits: int = 5,
    n_estimators: int = 200,
    max_depth: int = 6,
    seed: int = 42,
    retrain: bool = False,
) -> Dict[str, Any]:
    """Train with patient-grouped CV, save versioned weights + metadata, and return gene support scores."""
    cohort_model_dir = Path(model_dir) / cohort
    cohort_model_dir.mkdir(parents=True, exist_ok=True)
    latest_meta_path = cohort_model_dir / "latest.meta.json"

    current_fp = _data_fingerprint(
        clinical["sample_id"], set(rna.index) & set(protein.index)
    )

    # If not retraining and a saved model already exists, reuse it, but say so loudly if the data changed.
    if not retrain and latest_meta_path.exists():
        meta, imp_df = load_latest_model_info(cohort, model_dir)
        status = "loaded_existing"
        saved_fp = meta.get("data_fingerprint")
        if saved_fp and saved_fp != current_fp:
            status = "loaded_existing_stale"
            warnings.warn(
                f"[{cohort}] reusing saved model v{meta['model_version']}, but the samples/genes in the current data "
                "differ from those it was trained on. Run with --mode retrain to refit it.",
                UserWarning,
                stacklevel=2,
            )
        return {"status": status, "metadata": meta, "importances": imp_df}

    X_df, y, groups, common_genes = _build_feature_matrix(rna, protein, clinical)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())

    if n_pos < min_samples_per_class or n_neg < min_samples_per_class:
        return {
            "status": "skipped_small_sample",
            "reason": f"Class counts (Tumor={n_pos}, Normal={n_neg}) below min_samples_per_class={min_samples_per_class}",
            "metadata": {"cohort": cohort, "status": "skipped"},
            "importances": pd.DataFrame({"gene": common_genes, "ml_classifier_support": 0.0}),
        }

    X_raw = X_df.to_numpy(dtype=float)  # still contains NaN; imputed per fold below
    splits = make_patient_grouped_splits(y, groups, n_splits=n_cv_splits, seed=seed)

    fold_aucs: List[float] = []
    fold_f1s: List[float] = []
    for train_idx, test_idx in splits:
        # Strict runtime anti-leakage assertion
        overlap = set(groups[train_idx]) & set(groups[test_idx])
        if overlap:
            raise RuntimeError(f"Patient leakage detected across CV folds: {overlap}")

        if HAS_SKLEARN:
            clf = RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                random_state=seed,
                n_jobs=1,
            )
        else:
            clf = _NumpyL2LogReg(l2=1.0)

        # Impute with medians of the TRAINING fold only, so no held-out information leaks into the model.
        fold_medians = _column_medians(X_raw[train_idx])
        clf.fit(_impute(X_raw[train_idx], fold_medians), y[train_idx])
        probs = clf.predict_proba(_impute(X_raw[test_idx], fold_medians))[:, 1]
        preds = (probs >= 0.5).astype(int)

        if HAS_SKLEARN:
            auc = float(roc_auc_score(y[test_idx], probs)) if len(np.unique(y[test_idx])) == 2 else float("nan")
            f1 = float(f1_score(y[test_idx], preds, zero_division=0))
        else:
            auc = _compute_auc_numpy(y[test_idx], probs)
            tp = int(((preds == 1) & (y[test_idx] == 1)).sum())
            fp = int(((preds == 1) & (y[test_idx] == 0)).sum())
            fn = int(((preds == 0) & (y[test_idx] == 1)).sum())
            f1 = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0

        fold_aucs.append(auc)
        fold_f1s.append(f1)

    # Fit final production model on full cohort
    if HAS_SKLEARN:
        final_model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=seed,
            n_jobs=1,
        )
        backend = "sklearn_random_forest"
        ext = "joblib"
    else:
        final_model = _NumpyL2LogReg(l2=1.0)
        backend = "numpy_l2_logreg_fallback"
        ext = "pkl"

    final_medians = _column_medians(X_raw)
    X = _impute(X_raw, final_medians)
    final_model.fit(X, y)

    # Aggregate RNA + PROT feature importance back to gene level (0..1 normalized)
    raw_imp = pd.Series(final_model.feature_importances_, index=X_df.columns)
    gene_scores = {}
    for g in common_genes:
        gene_scores[g] = float(raw_imp.get(f"RNA_{g}", 0.0) + raw_imp.get(f"PROT_{g}", 0.0))
    imp_df = pd.DataFrame({"gene": list(gene_scores.keys()), "raw_importance": list(gene_scores.values())})
    max_imp = imp_df["raw_importance"].max()
    imp_df["ml_classifier_support"] = imp_df["raw_importance"] / max_imp if max_imp > 0 else 0.0

    # Save versioned weights + metadata
    version = _next_model_version(cohort_model_dir)
    prev_meta = json.loads(latest_meta_path.read_text(encoding="utf-8")) if latest_meta_path.exists() else None

    weight_path = cohort_model_dir / f"model_v{version}.{ext}"
    serializer = _save_artifact(
        {
            "model": final_model,
            "feature_genes": common_genes,
            "feature_columns": X_df.columns.tolist(),
            "impute_medians": final_medians.tolist(),
        },
        weight_path,
    )
    weight_sha256 = sha256_file(weight_path)

    imp_path = cohort_model_dir / f"model_v{version}.importances.csv"
    imp_df.to_csv(imp_path, index=False)

    mean_auc = float(np.nanmean(fold_aucs)) if fold_aucs else float("nan")
    mean_f1 = float(np.nanmean(fold_f1s)) if fold_f1s else float("nan")

    meta = {
        "cohort": cohort,
        "model_version": version,
        "retrained_from_version": prev_meta["model_version"] if prev_meta else None,
        "backend": backend,
        "serializer": serializer,
        "weight_file": weight_path.name,
        "weight_sha256": weight_sha256,
        "data_fingerprint": current_fp,
        "imputation": "training_median",
        "n_samples": int(len(y)),
        "n_patients": int(len(np.unique(groups))),
        "n_features": int(X.shape[1]),
        "cv_strategy": "patient_grouped_cv",
        "cv_splits": len(splits),
        "cv_mean_auc": round(mean_auc, 4) if not np.isnan(mean_auc) else None,
        "cv_mean_f1": round(mean_f1, 4) if not np.isnan(mean_f1) else None,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    (cohort_model_dir / f"model_v{version}.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    latest_meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return {
        "status": "retrained" if retrain and prev_meta else "trained",
        "metadata": meta,
        "importances": imp_df[["gene", "ml_classifier_support"]],
    }


def predict_with_saved_model(
    cohort: str,
    rna: pd.DataFrame,
    protein: pd.DataFrame,
    clinical: pd.DataFrame,
    model_dir: str | Path,
) -> pd.DataFrame:
    """Load latest saved model weights for a cohort and run inference on new/held-out samples.

    The weight file's SHA-256 is verified against the saved metadata BEFORE it is deserialised
    (joblib/pickle can execute code), and missing values are imputed with the medians stored at training time.
    """
    meta, _ = load_latest_model_info(cohort, model_dir)
    cohort_model_dir = Path(model_dir) / cohort
    weight_path = cohort_model_dir / Path(meta["weight_file"]).name  # never follow paths out of the model folder
    if not weight_path.exists():
        raise FileNotFoundError(f"Model weight file listed in latest.meta.json is missing: {weight_path}")
    expected_sha = meta.get("weight_sha256")
    if expected_sha:
        actual_sha = sha256_file(weight_path)
        if actual_sha != expected_sha:
            raise ValueError(
                f"Integrity check failed for {weight_path.name}: SHA-256 {actual_sha} does not match the recorded "
                f"{expected_sha}. Refusing to load a modified model file."
            )
    bundle = _load_artifact(weight_path, meta["serializer"])

    X_df, _, _, _ = _build_feature_matrix(rna, protein, clinical, feature_genes=bundle["feature_genes"])
    X_df = X_df.reindex(columns=bundle["feature_columns"])  # absent features become NaN, then are imputed
    X_raw = X_df.to_numpy(dtype=float)
    medians = bundle.get("impute_medians")
    medians = np.asarray(medians, dtype=float) if medians is not None else _column_medians(X_raw)
    probs = bundle["model"].predict_proba(_impute(X_raw, medians))[:, 1]

    return pd.DataFrame({
        "sample_id": clinical["sample_id"].tolist(),
        "patient_id": clinical["patient_id"].tolist(),
        "true_sample_type": clinical["sample_type"].tolist(),
        "pred_tumor_prob": np.round(probs, 4),
        "pred_label": np.where(probs >= 0.5, "Tumor", "Normal"),
        "model_version": meta["model_version"],
    })
