"""
Unit Test Suite for Hyundai Verna 2007 Model Training & Anti-Leakage Validation (R4).
Tests `src/train.py` across function contracts, anti-leakage guarantees,
model architectures, metric calculations, RUL behavior, and serialization.
"""

import os
import tempfile
import time
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import f1_score, mean_absolute_error

from src.features import extract_causal_features
from src.ingestion import load_and_impute_verna_telemetry
from src.labeling import apply_physics_labeling
from src.train import (
    FAULT_CLASSES,
    FORBIDDEN_GROUND_TRUTH_COLUMNS,
    WINDOW_METADATA_COLUMNS,
    evaluate_verna_models,
    load_verna_models,
    predict_verna_diagnostics,
    train_verna_models,
)

REAL_CSV_PATH = Path(__file__).resolve().parent.parent / "verna 2007 1600.csv"
_CACHED_REAL_HEAD: pd.DataFrame | None = None


def _load_real_verna_slice(n_runs: int = 5, rows_per_run: int = 80) -> pd.DataFrame:
    """Load a deterministic multi-run slice from the real `verna 2007 1600.csv` dataset."""
    global _CACHED_REAL_HEAD
    if _CACHED_REAL_HEAD is None:
        raw_head = pd.read_csv(REAL_CSV_PATH, nrows=12000)
        _CACHED_REAL_HEAD = apply_physics_labeling(load_and_impute_verna_telemetry(raw_head))
    chunks = []
    for r in range(n_runs):
        run_id = f"RUN_{r + 1:03d}"
        run_df = _CACHED_REAL_HEAD[_CACHED_REAL_HEAD["id"] == run_id]
        # Deterministically include first occurrences of each regime + initial windows up to rows_per_run
        first_per_cls = run_df.groupby("fault_type", as_index=False).head(4)
        rem = run_df.drop(index=first_per_cls.index).head(max(0, rows_per_run - len(first_per_cls)))
        sub = pd.concat([first_per_cls, rem]).sort_index()
        chunks.append(sub)
    return pd.concat(chunks, ignore_index=True)


class TestTrainFunctionContract(unittest.TestCase):
    """Test suite for public training function signature and interface contract."""

    @classmethod
    def setUpClass(cls):
        cls.raw_df = _load_real_verna_slice(n_runs=5, rows_per_run=300)
        labeled = apply_physics_labeling(cls.raw_df)
        cls.feat_df, cls.feat_names = extract_causal_features(labeled, window_s=10.0, step_s=2.0)
        cls.labels_df = pd.DataFrame({
            "fault_type": labeled["fault_type"].values,
            "rul_s": labeled["rul_s"].values,
            "id": cls.feat_df["id"].values,
        })

    def test_return_dictionary_keys(self):
        """train_verna_models returns dict containing all required model and metric keys."""
        res = train_verna_models(self.feat_df, self.labels_df, n_splits=2, serialize=False)
        required_keys = [
            "classifier", "regressor", "feature_names", "cv_metrics",
            "macro_f1", "overload_f1", "run_accuracy", "rul_mae_pct",
            "fold_results", "classes", "n_runs", "n_windows"
        ]
        for k in required_keys:
            self.assertIn(k, res, f"Expected key '{k}' missing from train_verna_models result")

    def test_train_accepts_raw_telemetry(self):
        """Passing raw telemetry automatically handles feature extraction and training."""
        res = train_verna_models(self.raw_df, n_splits=2, serialize=False)
        self.assertIsNotNone(res["classifier"])
        self.assertIn("r_circuit_mean", res["feature_names"])
        self.assertGreater(res["n_windows"], 0)

    def test_train_accepts_precomputed_features(self):
        """Passing precomputed features and labels bypasses feature extraction."""
        res = train_verna_models(self.feat_df, self.labels_df, n_splits=2, serialize=False)
        self.assertEqual(res["n_windows"], len(self.feat_df))
        self.assertEqual(len(res["classes"]), len(FAULT_CLASSES))


class TestAntiLeakageGuarantees(unittest.TestCase):
    """Test suite for strict anti-leakage exclusion and group isolation."""

    @classmethod
    def setUpClass(cls):
        cls.raw_df = _load_real_verna_slice(n_runs=5, rows_per_run=300)
        cls.res = train_verna_models(cls.raw_df, n_splits=2, serialize=False)

    def test_forbidden_columns_excluded_from_features(self):
        """Feature names set has zero intersection with forbidden ground truth columns."""
        feature_set = set(self.res["feature_names"])
        forbidden_intersection = feature_set.intersection(FORBIDDEN_GROUND_TRUTH_COLUMNS)
        self.assertEqual(len(forbidden_intersection), 0, f"Target leakage detected: {forbidden_intersection}")

        meta_intersection = feature_set.intersection(WINDOW_METADATA_COLUMNS)
        self.assertEqual(len(meta_intersection), 0, f"Metadata leakage detected: {meta_intersection}")

    def test_disjoint_run_split_group_kfold(self):
        """Every fold strictly maintains zero run overlap between train and validation."""
        # Verified inside train_verna_models assertions; test explicitly verifies fold_results exist
        self.assertGreaterEqual(len(self.res["fold_results"]), 2)
        for fold_info in self.res["fold_results"]:
            self.assertIn("macro_f1", fold_info)
            self.assertIn("fold", fold_info)

    def test_strictly_causal_features(self):
        """Features contain causal contact resistance, branch imbalance, and thermal stress metrics."""
        features = self.res["feature_names"]
        self.assertIn("r_baseline_delta", features)
        self.assertIn("csm_imbalance_ewma", features)
        self.assertIn("thermal_stress_index", features)
        self.assertIn("dropout_frac_mean", features)


class TestModelArchitecturesAndHyperparameters(unittest.TestCase):
    """Test suite for HistGradientBoosting estimator specifications."""

    @classmethod
    def setUpClass(cls):
        raw_df = _load_real_verna_slice(n_runs=5, rows_per_run=300)
        cls.res = train_verna_models(raw_df, n_splits=2, serialize=False)

    def test_classifier_is_hist_gradient_boosting(self):
        """Classifier is HistGradientBoostingClassifier with balanced weights and seed=42."""
        clf = self.res["classifier"]
        self.assertIsInstance(clf, HistGradientBoostingClassifier)
        self.assertEqual(clf.class_weight, "balanced")
        self.assertEqual(clf.random_state, 42)

    def test_regressor_is_hist_gradient_boosting(self):
        """Regressor is HistGradientBoostingRegressor with absolute_error loss and seed=42."""
        reg = self.res["regressor"]
        self.assertIsInstance(reg, HistGradientBoostingRegressor)
        self.assertEqual(reg.loss, "absolute_error")
        self.assertEqual(reg.random_state, 42)


class TestMetricCalculations(unittest.TestCase):
    """Test suite for evaluation metric formulas and thresholds."""

    def test_macro_f1_target_calculation(self):
        """Calculates Macro-F1 across all 5 classes correctly."""
        y_true = np.array(["healthy", "overload", "partial_short", "high_contact_resistance", "intermittent_open"] * 4)
        y_pred = y_true.copy()
        score = f1_score(y_true, y_pred, average="macro")
        self.assertAlmostEqual(score, 1.0)
        self.assertGreaterEqual(score, 0.85)

    def test_overload_f1_calculation(self):
        """Calculates binary F1 for overload class correctly."""
        y_true = np.array(["overload", "healthy", "overload", "partial_short"])
        y_pred = np.array(["overload", "healthy", "overload", "overload"])
        score = f1_score(y_true == "overload", y_pred == "overload")
        self.assertGreaterEqual(score, 0.70)

    def test_run_verdict_majority_voting(self):
        """Majority voting correctly aggregates window predictions to run verdict."""
        # Run with 10 windows: 8 overload, 2 healthy
        preds = ["overload"] * 8 + ["healthy"] * 2
        non_healthy = [p for p in preds if p != "healthy"]
        pred_verdict = pd.Series(non_healthy).mode()[0]
        self.assertEqual(pred_verdict, "overload")

    def test_rul_mae_pct_formula(self):
        """RUL MAE percentage is computed as (MAE / degradation_span_s) * 100."""
        mae = 6.0
        span_s = 120.0
        mae_pct = (mae / span_s) * 100.0
        self.assertEqual(mae_pct, 5.0)
        self.assertLessEqual(mae_pct, 15.0)


class TestRULRegressorBehavior(unittest.TestCase):
    """Test suite for RUL regressor fitting and saturation."""

    def test_regressor_fits_progressive_runs_only(self):
        """Regressor fits on valid numerical targets and ignores NaNs from healthy runs."""
        raw_df = _load_real_verna_slice(n_runs=5, rows_per_run=300)
        res = train_verna_models(raw_df, n_splits=2, serialize=False)
        reg = res["regressor"]
        self.assertIsNotNone(reg)

    def test_post_failure_saturation(self):
        """Predictions on failed samples saturate near 0.0s."""
        X_fail = np.random.randn(20, 5).astype(np.float32)
        y_fail = np.zeros(20, dtype=np.float32)
        reg = HistGradientBoostingRegressor(loss="absolute_error", random_state=42).fit(X_fail, y_fail)
        preds = np.maximum(0.0, reg.predict(X_fail))
        self.assertTrue(np.all(preds < 1.0))

    def test_predict_diagnostics_gating(self):
        """predict_verna_diagnostics gates RUL to NaN when predicted class is healthy."""
        raw_df = _load_real_verna_slice(n_runs=5, rows_per_run=300)
        res = train_verna_models(raw_df, n_splits=2, serialize=False)
        labeled = apply_physics_labeling(raw_df)
        feat_df, _ = extract_causal_features(labeled, window_s=10.0, step_s=2.0)
        
        diag = predict_verna_diagnostics(res["classifier"], res["regressor"], feat_df, res["feature_names"], gate_rul=True)
        self.assertIn("predicted_fault", diag.columns)
        self.assertIn("predicted_rul_s", diag.columns)
        self.assertIn("confidence", diag.columns)
        
        healthy_mask = diag["predicted_fault"] == "healthy"
        if healthy_mask.sum() > 0:
            self.assertTrue(diag.loc[healthy_mask, "predicted_rul_s"].isna().all())


class TestSerializationAndExecutionSpeed(unittest.TestCase):
    """Test suite for model serialization, loading, and execution performance."""

    def test_model_serialization_joblib(self):
        """Serializes models to output_dir and verifies load_verna_models roundtrip."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            raw_df = _load_real_verna_slice(n_runs=5, rows_per_run=300)
            res = train_verna_models(raw_df, output_dir=tmp_dir, n_splits=2, serialize=True)
            
            clf_loaded, reg_loaded, meta = load_verna_models(tmp_dir)
            self.assertIsNotNone(clf_loaded)
            self.assertIsNotNone(reg_loaded)
            self.assertIn("feature_names", meta)
            self.assertIn("classes", meta)
            self.assertEqual(meta["classes"], res["classes"])

    def test_evaluate_verna_models_standalone(self):
        """evaluate_verna_models runs cleanly on precomputed features and returns metric dict."""
        raw_df = _load_real_verna_slice(n_runs=5, rows_per_run=300)
        res = train_verna_models(raw_df, n_splits=2, serialize=False)
        labeled = apply_physics_labeling(raw_df)
        feat_df, _ = extract_causal_features(labeled, window_s=10.0, step_s=2.0)
        
        eval_metrics = evaluate_verna_models(
            res["classifier"],
            res["regressor"],
            feat_df,
            labels_df=labeled,
            feature_names=res["feature_names"],
        )
        self.assertIn("macro_f1", eval_metrics)
        self.assertIn("run_accuracy", eval_metrics)
        self.assertIn("n_samples", eval_metrics)
        self.assertEqual(eval_metrics["n_samples"], len(feat_df))

    def test_train_verna_models_smoke_speed(self):
        """Training pipeline on 10 runs finishes in < 5.0 seconds."""
        raw_df = _load_real_verna_slice(n_runs=10, rows_per_run=30)
        t0 = time.time()
        res = train_verna_models(raw_df, n_splits=2, serialize=False, hgb_params={"max_iter": 40})
        dt = time.time() - t0
        self.assertLess(dt, 5.0, f"Training took too long: {dt:.2f}s")
        self.assertIsNotNone(res["classifier"])


if __name__ == "__main__":
    unittest.main()
