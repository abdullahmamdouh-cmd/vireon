"""
Vireon Model Training, Anti-Leakage & Evaluation Module for Hyundai Verna 2007 (12V).
Implements Milestone 4 (Model Retraining & Anti-Leakage Validation, R4).

Provides:
- train_verna_models: 5-fold Stratified GroupKFold training for fault classifier and RUL regressor.
- evaluate_verna_models: Standalone model evaluation suite.
- predict_verna_diagnostics: Inference pipeline generating fault probabilities and RUL predictions.
- load_verna_models: Deserialization utility.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import f1_score, mean_absolute_error
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

# Ensure loky does not fail on Windows WMIC deprecation
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

from src.features import FEATURE_NAMES, extract_causal_features
from src.labeling import apply_physics_labeling

FAULT_CLASSES: List[str] = [
    "healthy",
    "high_contact_resistance",
    "overload",
    "partial_short",
    "intermittent_open",
]

PROGRESSIVE_FAULTS: List[str] = [
    "high_contact_resistance",
    "overload",
    "partial_short",
]

FORBIDDEN_GROUND_TRUTH_COLUMNS: Set[str] = {
    "timestamp_s",
    "timestamp",
    "time",
    "severity",
    "rul_s",
    "rul_applicable",
    "failed",
    "disturbance_active",
    "fault_type",
    "fault_code",
    "health_index",
    "is_progressive",
}

WINDOW_METADATA_COLUMNS: Set[str] = {
    "id",
    "run_id",
    "window_idx",
    "t_start_s",
    "t_end_s",
}

ALL_EXCLUDED_COLUMNS: Set[str] = FORBIDDEN_GROUND_TRUTH_COLUMNS | WINDOW_METADATA_COLUMNS

TARGET_MACRO_F1: float = 0.85
TARGET_OVERLOAD_F1: float = 0.70
TARGET_RUN_ACCURACY: float = 0.90
TARGET_RUL_MAE_PCT: float = 15.0

DEFAULT_HGB_PARAMS: Dict[str, Any] = {
    "max_iter": 100,
    "learning_rate": 0.1,
    "max_leaf_nodes": 31,
    "min_samples_leaf": 15,
    "l2_regularization": 1.0,
    "early_stopping": False,
    "random_state": 42,
}


def _resolve_feature_columns(
    df: pd.DataFrame, feature_names: Optional[List[str]] = None
) -> List[str]:
    """Identify and validate feature columns, strictly asserting zero leakage."""
    if feature_names is not None:
        leakage = set(feature_names).intersection(FORBIDDEN_GROUND_TRUTH_COLUMNS)
        assert not leakage, f"Target leakage detected in feature_names: {leakage}"
        meta = set(feature_names).intersection(WINDOW_METADATA_COLUMNS)
        assert not meta, f"Metadata non-causal columns detected in feature_names: {meta}"
        return list(feature_names)

    # Use canonical FEATURE_NAMES if all present in df
    if all(fn in df.columns for fn in FEATURE_NAMES):
        return list(FEATURE_NAMES)

    candidates = [
        c
        for c in df.columns
        if c not in ALL_EXCLUDED_COLUMNS and np.issubdtype(df[c].dtype, np.number)
    ]
    assert len(candidates) > 0, "No valid feature columns found in DataFrame!"
    return candidates


def _aggregate_run_verdict(labels_in_run: np.ndarray) -> str:
    """
    Aggregate window-level fault classes into a run-level diagnostic verdict.
    If all windows in a run share the same class, return that class; otherwise return
    the dominant non-healthy fault class if at least max(2, 15%) of windows indicate a fault,
    or the overall majority class.
    """
    if len(labels_in_run) == 0:
        return "healthy"
    unique_vals = np.unique(labels_in_run)
    if len(unique_vals) == 1:
        return str(unique_vals[0])
    fault_vals = [str(p) for p in labels_in_run if str(p) != "healthy"]
    if len(fault_vals) >= max(2, int(0.15 * len(labels_in_run))):
        return Counter(fault_vals).most_common(1)[0][0]
    return Counter(str(p) for p in labels_in_run).most_common(1)[0][0]


def _align_features_and_labels(
    telemetry_or_features: pd.DataFrame,
    labels_df: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """
    Align input data to window feature matrix and label targets.
    Supports either pre-extracted features or raw/synthetic telemetry.
    """
    # Check if input is already windowed features
    is_feature_df = (
        ("r_circuit_mean" in telemetry_or_features.columns)
        or ("r_mean" in telemetry_or_features.columns)
        or ("window_idx" in telemetry_or_features.columns)
    )

    if not is_feature_df:
        # Input is raw or pre-aggregated telemetry dataset
        raw_df = telemetry_or_features.copy()
        if labels_df is None:
            if "rul_s" not in raw_df.columns or "fault_type" not in raw_df.columns:
                labeled_raw = apply_physics_labeling(raw_df)
            else:
                labeled_raw = raw_df
        else:
            labeled_raw = raw_df.copy()
            for col in ["fault_type", "rul_s", "health_index", "severity", "is_progressive"]:
                if col in labels_df.columns and col not in labeled_raw.columns:
                    labeled_raw[col] = labels_df[col].values
            if "rul_s" not in labeled_raw.columns or "fault_type" not in labeled_raw.columns:
                labeled_raw = apply_physics_labeling(labeled_raw)

        feat_df, feat_names = extract_causal_features(labeled_raw, window_s=10.0, step_s=2.0)

        # Direct 1-to-1 alignment when input rows are pre-aggregated windows
        if len(feat_df) == len(labeled_raw):
            target_cols = [
                c
                for c in ["fault_type", "rul_s", "health_index", "severity", "is_progressive"]
                if c in labeled_raw.columns
            ]
            targets = labeled_raw[target_cols].reset_index(drop=True).copy()
            targets["id"] = feat_df["id"].values
            return feat_df.reset_index(drop=True), targets, feat_names

        # Causal backward alignment at window close time (t_end_s)
        time_col = "timestamp_s" if "timestamp_s" in labeled_raw.columns else "timestamp"
        keep_cols = ["id", time_col, "fault_type"]
        for opt_c in ["rul_s", "health_index", "severity", "is_progressive"]:
            if opt_c in labeled_raw.columns:
                keep_cols.append(opt_c)

        feat_sorted = feat_df.sort_values("t_end_s").reset_index(drop=True)
        lab_sorted = labeled_raw[keep_cols].sort_values(time_col).reset_index(drop=True)

        merged = pd.merge_asof(
            feat_sorted,
            lab_sorted,
            left_on="t_end_s",
            right_on=time_col,
            by="id",
            direction="backward",
        )
        if "window_idx" in merged.columns and "id" in merged.columns:
            merged = merged.sort_values(["id", "window_idx"]).reset_index(drop=True)

        feat_aligned = merged[feat_sorted.columns].copy()
        target_cols = [c for c in keep_cols if c != time_col and c in merged.columns]
        targets = merged[target_cols].copy()
        targets["id"] = merged["id"].values
        return feat_aligned, targets, feat_names

    # Input is already window feature matrix
    feat_df = telemetry_or_features.copy()
    feature_names = _resolve_feature_columns(feat_df)

    if labels_df is None:
        assert "fault_type" in feat_df.columns, (
            "If labels_df is not provided, features_df must contain 'fault_type'."
        )
        target_cols = [
            c
            for c in [
                "fault_type",
                "rul_s",
                "health_index",
                "severity",
                "is_progressive",
            ]
            if c in feat_df.columns
        ]
        targets = feat_df[target_cols].copy()
        if "id" in feat_df.columns:
            targets["id"] = feat_df["id"].values
        return feat_df, targets, feature_names

    if len(labels_df) == len(feat_df):
        targets = labels_df.copy()
        if "id" not in targets.columns and "id" in feat_df.columns:
            targets["id"] = feat_df["id"].values
        return feat_df, targets, feature_names

    # Sample-level labels_df aligned to window feature matrix
    assert "t_end_s" in feat_df.columns and "id" in feat_df.columns, (
        "Sample-level alignment requires 't_end_s' and 'id' in features_df."
    )
    time_col = "timestamp_s" if "timestamp_s" in labels_df.columns else "timestamp"
    assert time_col in labels_df.columns and "id" in labels_df.columns, (
        f"labels_df requires '{time_col}' and 'id'."
    )

    feat_sorted = feat_df.sort_values("t_end_s").reset_index(drop=True)
    lab_sorted = labels_df.sort_values(time_col).reset_index(drop=True)

    keep_cols = ["id", time_col, "fault_type"]
    for opt_c in ["rul_s", "health_index", "severity", "is_progressive"]:
        if opt_c in lab_sorted.columns:
            keep_cols.append(opt_c)

    merged = pd.merge_asof(
        feat_sorted,
        lab_sorted[keep_cols],
        left_on="t_end_s",
        right_on=time_col,
        by="id",
        direction="backward",
    )
    if "window_idx" in merged.columns and "id" in merged.columns:
        merged = merged.sort_values(["id", "window_idx"]).reset_index(drop=True)

    feat_aligned = merged[feat_sorted.columns].copy()
    targets = merged[[c for c in keep_cols if c != time_col and c in merged.columns]].copy()
    targets["id"] = merged["id"].values
    return feat_aligned, targets, feature_names


def train_verna_models(
    telemetry_or_features: Optional[pd.DataFrame] = None,
    labels_df: Optional[pd.DataFrame] = None,
    output_dir: Optional[Union[str, Path]] = None,
    n_splits: int = 5,
    random_state: int = 42,
    hgb_params: Optional[Dict[str, Any]] = None,
    degradation_span_s: float = 120.0,
    serialize: bool = True,
    *,
    features_df: Optional[pd.DataFrame] = None,
    **kwargs,
) -> Dict[str, Any]:
    """
    Train and cross-validate HistGradientBoostingClassifier and HistGradientBoostingRegressor
    on Verna 2007 (12V) wiring harness features with strict anti-leakage guarantees.

    Supports either raw/synthetic telemetry or precomputed window features.
    Enforces Stratified GroupKFold cross-validation grouped strictly by run `id`
    with zero run overlap between train and validation folds.

    Parameters
    ----------
    telemetry_or_features : pd.DataFrame
        Input DataFrame (either windowed features or raw telemetry stream).
    labels_df : pd.DataFrame, optional
        Target labels DataFrame containing 'fault_type' and optionally 'rul_s'.
    output_dir : str or Path, optional
        Directory where trained models and metadata are saved (default artifacts/v0_1).
    n_splits : int, default=5
        Number of cross-validation folds.
    random_state : int, default=42
        Random seed for model training and CV partitioning.
    hgb_params : dict, optional
        Hyperparameter overrides for HistGradientBoosting models.
    degradation_span_s : float, default=120.0
        Total degradation time span in seconds for RUL percentage calculations.
    serialize : bool, default=True
        Whether to serialize models and metadata via joblib.

    Returns
    -------
    Dict[str, Any]
        Dictionary containing trained models, cross-validation metrics, feature names,
        and serialization artifact paths.
    """
    # Accept features_df alias for compatibility
    if telemetry_or_features is None and features_df is not None:
        telemetry_or_features = features_df
    assert telemetry_or_features is not None, "telemetry_or_features must be provided."

    params = dict(DEFAULT_HGB_PARAMS)
    if hgb_params:
        params.update(hgb_params)
    params["random_state"] = random_state

    # 1. Feature & Target Alignment
    feat_df, target_df, feature_names = _align_features_and_labels(
        telemetry_or_features, labels_df
    )
    feature_names = _resolve_feature_columns(feat_df, feature_names)

    # 2. Extract arrays
    X = feat_df[feature_names].to_numpy(dtype=np.float32)
    y_cls = target_df["fault_type"].astype(str).to_numpy()
    run_ids = (
        feat_df["id"].astype(str).to_numpy()
        if "id" in feat_df.columns
        else target_df["id"].astype(str).to_numpy()
    )

    has_rul = "rul_s" in target_df.columns
    y_rul = (
        target_df["rul_s"].to_numpy(dtype=np.float32)
        if has_rul
        else np.full(len(X), np.nan, dtype=np.float32)
    )
    # Regressor trains only on progressive degradation runs with non-NaN RUL targets
    rul_train_mask = (~np.isnan(y_rul)) & (y_rul >= 0.0)

    # 3. Disjoint Cross-Validation Setup
    unique_runs = np.unique(run_ids)
    total_runs = len(unique_runs)
    min_class_windows = int(pd.Series(y_cls).value_counts().min())

    if total_runs >= n_splits and len(np.unique(y_cls)) >= 2 and min_class_windows >= n_splits:
        cv = StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=random_state
        )
        splits = list(cv.split(X, y_cls, groups=run_ids))
    else:
        actual_splits = max(2, min(n_splits, total_runs))
        cv = GroupKFold(n_splits=actual_splits)
        splits = list(cv.split(X, y_cls, groups=run_ids))

    fold_results: List[Dict[str, Any]] = []
    for fold, (tr_idx, val_idx) in enumerate(splits):
        # Strict Anti-Leakage Assertion: Zero run overlap across folds
        tr_runs = set(run_ids[tr_idx])
        val_runs = set(run_ids[val_idx])
        overlap = tr_runs.intersection(val_runs)
        assert len(overlap) == 0, f"Fold {fold} has run leakage! Overlap: {overlap}"

        # Train Fold Classifier
        clf = HistGradientBoostingClassifier(
            **params, class_weight="balanced"
        ).fit(X[tr_idx], y_cls[tr_idx])
        pred_cls = clf.predict(X[val_idx])

        # Train Fold Regressor
        tr_rul_idx = tr_idx[rul_train_mask[tr_idx]]
        val_rul_idx = val_idx[rul_train_mask[val_idx]]
        if len(tr_rul_idx) > 0 and len(val_rul_idx) > 0:
            reg = HistGradientBoostingRegressor(
                **params, loss="absolute_error"
            ).fit(X[tr_rul_idx], y_rul[tr_rul_idx])
            pred_rul = np.maximum(0.0, reg.predict(X[val_rul_idx]))
            rul_mae = float(mean_absolute_error(y_rul[val_rul_idx], pred_rul))
            rul_mae_pct = float((rul_mae / degradation_span_s) * 100.0)
            failed_mask = y_rul[val_rul_idx] <= 1e-3
            post_fail_mae = (
                float(np.mean(np.abs(pred_rul[failed_mask])))
                if failed_mask.sum() > 0
                else 0.0
            )
        else:
            rul_mae, rul_mae_pct, post_fail_mae = 0.0, 0.0, 0.0

        # Classification Metrics
        macro_f1 = float(
            f1_score(y_cls[val_idx], pred_cls, average="macro", zero_division=0)
        )
        overload_f1 = float(
            f1_score(
                y_cls[val_idx] == "overload",
                pred_cls == "overload",
                zero_division=0,
            )
        )

        # Run-level diagnosis aggregation via consistent run verdict
        val_run_ids = run_ids[val_idx]
        run_acc_list = []
        for rid in np.unique(val_run_ids):
            mask = val_run_ids == rid
            true_run_c = _aggregate_run_verdict(y_cls[val_idx][mask])
            run_pred_c = _aggregate_run_verdict(pred_cls[mask])
            run_acc_list.append(true_run_c == run_pred_c)
        run_acc = float(np.mean(run_acc_list)) if run_acc_list else 1.0

        fold_results.append({
            "fold": fold,
            "macro_f1": macro_f1,
            "overload_f1": overload_f1,
            "run_accuracy": run_acc,
            "rul_mae": rul_mae,
            "rul_mae_s": rul_mae,
            "rul_mae_pct": rul_mae_pct,
            "post_failure_mae": post_fail_mae,
        })

    # 4. Final Models Trained on All Available Data
    final_clf = HistGradientBoostingClassifier(
        **params, class_weight="balanced"
    ).fit(X, y_cls)

    final_reg = None
    if rul_train_mask.sum() > 0:
        final_reg = HistGradientBoostingRegressor(
            **params, loss="absolute_error"
        ).fit(X[rul_train_mask], y_rul[rul_train_mask])

    cv_summary = {
        "macro_f1_mean": float(np.mean([f["macro_f1"] for f in fold_results])),
        "macro_f1_std": float(np.std([f["macro_f1"] for f in fold_results])),
        "overload_f1_mean": float(np.mean([f["overload_f1"] for f in fold_results])),
        "run_accuracy_mean": float(np.mean([f["run_accuracy"] for f in fold_results])),
        "rul_mae_mean": float(np.mean([f["rul_mae"] for f in fold_results])),
        "rul_mae_pct_mean": float(np.mean([f["rul_mae_pct"] for f in fold_results])),
        "post_failure_mae_mean": float(np.mean([f["post_failure_mae"] for f in fold_results])),
    }

    # 5. Serialization and Roundtrip Verification
    artifact_paths: Dict[str, Optional[str]] = {
        "classifier": None,
        "regressor": None,
        "metadata": None,
        "feature_names": None,
    }

    if serialize:
        out_path = Path(output_dir) if output_dir else Path("artifacts") / "v0_1"
        out_path.mkdir(parents=True, exist_ok=True)

        clf_file = out_path / "verna_classifier.joblib"
        clf_alias = out_path / "verna_fault_classifier.joblib"
        joblib.dump(final_clf, clf_file)
        joblib.dump(final_clf, clf_alias)
        artifact_paths["classifier"] = str(clf_file)

        # Integrity roundtrip check
        loaded_clf = joblib.load(clf_file)
        np.testing.assert_array_equal(
            final_clf.predict(X[:min(50, len(X))]),
            loaded_clf.predict(X[:min(50, len(X))]),
        )

        if final_reg is not None:
            reg_file = out_path / "verna_regressor.joblib"
            reg_alias = out_path / "verna_rul_regressor.joblib"
            joblib.dump(final_reg, reg_file)
            joblib.dump(final_reg, reg_alias)
            artifact_paths["regressor"] = str(reg_file)
            loaded_reg = joblib.load(reg_file)
            np.testing.assert_allclose(
                final_reg.predict(X[:min(50, len(X))]),
                loaded_reg.predict(X[:min(50, len(X))]),
                rtol=1e-5,
            )

        fn_file = out_path / "feature_names.joblib"
        joblib.dump(feature_names, fn_file)
        artifact_paths["feature_names"] = str(fn_file)

        meta_file = out_path / "model_metadata.json"
        metadata = {
            "feature_names": feature_names,
            "classes": list(final_clf.classes_),
            "cv_metrics": cv_summary,
            "degradation_span_s": degradation_span_s,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "sklearn_version": sklearn.__version__,
        }
        with open(meta_file, "w") as f:
            json.dump(metadata, f, indent=2)
        artifact_paths["metadata"] = str(meta_file)

    return {
        "classifier": final_clf,
        "regressor": final_reg,
        "cv_metrics": cv_summary,
        "fold_results": fold_results,
        "fold_metrics": fold_results,
        "feature_names": feature_names,
        "classes": list(final_clf.classes_),
        "n_runs": total_runs,
        "n_windows": len(X),
        "macro_f1": cv_summary["macro_f1_mean"],
        "overload_f1": cv_summary["overload_f1_mean"],
        "run_accuracy": cv_summary["run_accuracy_mean"],
        "rul_mae_s": cv_summary["rul_mae_mean"],
        "rul_mae_pct": cv_summary["rul_mae_pct_mean"],
        "artifact_paths": artifact_paths,
    }


def evaluate_verna_models(
    classifier: HistGradientBoostingClassifier,
    regressor: Optional[HistGradientBoostingRegressor],
    features_df: pd.DataFrame,
    labels_df: Optional[pd.DataFrame] = None,
    feature_names: Optional[List[str]] = None,
    degradation_span_s: float = 120.0,
) -> Dict[str, Any]:
    """
    Evaluate trained models on an independent feature dataset.
    """
    feat_df, target_df, resolved_names = _align_features_and_labels(features_df, labels_df)
    names = feature_names or resolved_names or _resolve_feature_columns(feat_df)
    X = feat_df[names].to_numpy(dtype=np.float32)
    y_cls = target_df["fault_type"].astype(str).to_numpy()

    preds_cls = classifier.predict(X)
    macro_f1 = float(f1_score(y_cls, preds_cls, average="macro", zero_division=0))
    overload_f1 = float(
        f1_score(y_cls == "overload", preds_cls == "overload", zero_division=0)
    )

    # Run verdict accuracy
    run_ids = feat_df["id"].astype(str).to_numpy() if "id" in feat_df.columns else target_df["id"].astype(str).to_numpy()
    run_acc_list = []
    for rid in np.unique(run_ids):
        mask = run_ids == rid
        true_run_c = _aggregate_run_verdict(y_cls[mask])
        run_pred_c = _aggregate_run_verdict(preds_cls[mask])
        run_acc_list.append(true_run_c == run_pred_c)
    run_acc = float(np.mean(run_acc_list)) if run_acc_list else 1.0

    rul_mae, rul_mae_pct = 0.0, 0.0
    if regressor is not None and "rul_s" in target_df.columns:
        y_rul = target_df["rul_s"].to_numpy(dtype=np.float32)
        valid_mask = (~np.isnan(y_rul)) & (y_rul >= 0.0)
        if valid_mask.sum() > 0:
            pred_rul = np.maximum(0.0, regressor.predict(X[valid_mask]))
            rul_mae = float(mean_absolute_error(y_rul[valid_mask], pred_rul))
            rul_mae_pct = float((rul_mae / degradation_span_s) * 100.0)

    return {
        "macro_f1": macro_f1,
        "overload_f1": overload_f1,
        "run_accuracy": run_acc,
        "rul_mae_s": rul_mae,
        "rul_mae_pct": rul_mae_pct,
        "n_samples": len(X),
    }


def predict_verna_diagnostics(
    classifier: HistGradientBoostingClassifier,
    regressor: Optional[HistGradientBoostingRegressor],
    features_df: pd.DataFrame,
    feature_names: Optional[List[str]] = None,
    gate_rul: bool = True,
) -> pd.DataFrame:
    """
    Generate diagnostic predictions (probabilities, predicted class, and RUL).
    """
    names = feature_names or _resolve_feature_columns(features_df)
    X = features_df[names].to_numpy(dtype=np.float32)

    pred_classes = classifier.predict(X)
    pred_proba = classifier.predict_proba(X)
    classes = list(classifier.classes_)

    results = pd.DataFrame({
        "predicted_fault": pred_classes,
        "confidence": np.max(pred_proba, axis=1),
    }, index=features_df.index)

    for idx, c in enumerate(classes):
        results[f"prob_{c}"] = pred_proba[:, idx]

    if regressor is not None:
        raw_rul = np.maximum(0.0, regressor.predict(X))
        if gate_rul:
            # Gated RUL: set to NaN if predicted class is healthy
            is_healthy = pred_classes == "healthy"
            results["predicted_rul_s"] = np.where(is_healthy, np.nan, raw_rul)
        else:
            results["predicted_rul_s"] = raw_rul
    else:
        results["predicted_rul_s"] = np.nan

    return results


def load_verna_models(
    artifact_dir: Union[str, Path] = "artifacts/v0_1"
) -> Tuple[HistGradientBoostingClassifier, Optional[HistGradientBoostingRegressor], Dict[str, Any]]:
    """
    Load serialized Verna models and metadata from disk.
    """
    dir_path = Path(artifact_dir)
    clf_file = dir_path / "verna_classifier.joblib"
    if not clf_file.exists():
        clf_file = dir_path / "verna_fault_classifier.joblib"
    assert clf_file.exists(), f"Classifier artifact not found in {dir_path}"

    classifier = joblib.load(clf_file)

    reg_file = dir_path / "verna_regressor.joblib"
    if not reg_file.exists():
        reg_file = dir_path / "verna_rul_regressor.joblib"
    regressor = joblib.load(reg_file) if reg_file.exists() else None

    meta_file = dir_path / "model_metadata.json"
    metadata = {}
    if meta_file.exists():
        with open(meta_file, "r") as f:
            metadata = json.load(f)

    return classifier, regressor, metadata
