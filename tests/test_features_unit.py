"""
Unit Test Suite for Hyundai Verna 2007 Temporal Feature Extraction Module.
Verifies each sub-calculation, edge cases, numerical guards, and contract compliance in src/features.py.
"""

import unittest
import numpy as np
import pandas as pd

from src.features import (
    FEATURE_NAMES,
    FORBIDDEN_GROUND_TRUTH_COLUMNS,
    _compute_linear_slope,
    extract_causal_features,
)


def _create_minimal_run_df(
    run_id: str = "S01",
    n_samples: int = 150,
    fs_hz: float = 10.0,
    v_bus: float = 13.66,
    csm1: float = 10.0,
    csm2: float = 6.0,
    ina_i: float = 0.52,
    temp_c: float = 45.0,
    power_w: float = 7.1,
    dropout_frac: float = 0.0,
) -> pd.DataFrame:
    """Helper to generate a minimal valid telemetry DataFrame for unit testing."""
    t = np.arange(n_samples, dtype=np.float64) / fs_hz
    return pd.DataFrame(
        {
            "id": run_id,
            "timestamp_s": t,
            "v_bus": np.full(n_samples, v_bus, dtype=np.float64),
            "csm1": np.full(n_samples, csm1, dtype=np.float64),
            "csm2": np.full(n_samples, csm2, dtype=np.float64),
            "ina_i": np.full(n_samples, ina_i, dtype=np.float64),
            "temp_c": np.full(n_samples, temp_c, dtype=np.float64),
            "power_w": np.full(n_samples, power_w, dtype=np.float64),
            "dropout_frac": np.full(n_samples, dropout_frac, dtype=np.float64),
        }
    )


class TestLinearSlopeComputation(unittest.TestCase):
    """Unit tests for the _compute_linear_slope helper function."""

    def test_flat_signal_zero_slope(self):
        t = np.linspace(0, 10, 100)
        y = np.full(100, 15.0)
        slope = _compute_linear_slope(t, y)
        self.assertAlmostEqual(slope, 0.0, places=6)

    def test_known_positive_slope(self):
        t = np.linspace(0, 10, 100)
        target_slope = 3.5
        y = 10.0 + target_slope * t
        slope = _compute_linear_slope(t, y)
        self.assertAlmostEqual(slope, target_slope, places=5)

    def test_known_negative_slope(self):
        t = np.linspace(0, 10, 100)
        target_slope = -2.25
        y = 50.0 + target_slope * t
        slope = _compute_linear_slope(t, y)
        self.assertAlmostEqual(slope, target_slope, places=5)

    def test_insufficient_points_returns_zero(self):
        t_empty = np.array([], dtype=np.float64)
        y_empty = np.array([], dtype=np.float64)
        self.assertEqual(_compute_linear_slope(t_empty, y_empty), 0.0)

        t_single = np.array([1.0])
        y_single = np.array([42.0])
        self.assertEqual(_compute_linear_slope(t_single, y_single), 0.0)

    def test_identical_timestamps_zero_variance(self):
        t = np.full(50, 5.0)
        y = np.linspace(0, 10, 50)
        slope = _compute_linear_slope(t, y)
        self.assertEqual(slope, 0.0)


class TestEmptyAndEdgeInputs(unittest.TestCase):
    """Unit tests for edge case inputs and schema invariants."""

    def test_empty_dataframe(self):
        df_empty = pd.DataFrame()
        feat_df, feat_names = extract_causal_features(df_empty)
        self.assertEqual(len(feat_df), 0)
        self.assertEqual(feat_names, FEATURE_NAMES)
        for col in ["id", "window_idx", "t_start_s", "t_end_s"] + FEATURE_NAMES:
            self.assertIn(col, feat_df.columns)

    def test_insufficient_samples_below_window(self):
        # 40 samples at 10 Hz is 4.0s, window is 10.0s (100 samples)
        df_short = _create_minimal_run_df(n_samples=40)
        feat_df, feat_names = extract_causal_features(
            df_short, window_s=10.0, step_s=2.0
        )
        self.assertEqual(len(feat_df), 0)
        self.assertEqual(feat_names, FEATURE_NAMES)

    def test_missing_channels_synthesized_with_physical_defaults(self):
        # Provide only id and timestamp
        df_minimal = pd.DataFrame(
            {
                "id": ["S01"] * 120,
                "timestamp_s": np.arange(120, dtype=np.float64) * 0.1,
            }
        )
        feat_df, feat_names = extract_causal_features(df_minimal)
        self.assertEqual(len(feat_df), 2)
        self.assertEqual(feat_df[feat_names].isnull().sum().sum(), 0)

    def test_flexible_channel_naming_space_separated(self):
        # Test space-separated column names as found in raw telemetry CSVs
        t = np.arange(120, dtype=np.float64) * 0.1
        df_raw_names = pd.DataFrame(
            {
                "run_id": ["S01"] * 120,
                "time": t,
                "v mean": [13.7] * 120,
                "csm1 mean A": [9.5] * 120,
                "csm2 mean A": [5.8] * 120,
                "ina i mean mA": [520.0] * 120,
                "temp mean C": [48.0] * 120,
                "power mean W": [7.1] * 120,
                "dropout frac": [0.0] * 120,
            }
        )
        feat_df, feat_names = extract_causal_features(df_raw_names)
        self.assertEqual(len(feat_df), 2)
        self.assertAlmostEqual(feat_df["v_bus_mean"].iloc[0], 13.7, places=2)
        self.assertAlmostEqual(feat_df["csm1_mean"].iloc[0], 9.5, places=2)


class TestContactResistanceProgression(unittest.TestCase):
    """Unit tests for Feature 6: Contact Resistance Progression."""

    def test_zero_current_guard_prevents_inf_and_nan(self):
        df = _create_minimal_run_df(n_samples=120, csm1=0.0, ina_i=0.0)
        feat_df, _ = extract_causal_features(df)
        self.assertFalse(np.isinf(feat_df[FEATURE_NAMES].to_numpy()).any())
        self.assertFalse(feat_df[FEATURE_NAMES].isnull().any().any())

    def test_single_window_self_references_window_zero(self):
        # Exactly 100 samples -> 1 window
        df = _create_minimal_run_df(n_samples=100)
        feat_df, _ = extract_causal_features(df)
        self.assertEqual(len(feat_df), 1)
        self.assertEqual(feat_df["r_baseline_delta"].iloc[0], 0.0)
        self.assertEqual(feat_df["r_ratio"].iloc[0], 1.0)

    def test_multi_window_baseline_references_window_one(self):
        # 160 samples -> 4 windows (0, 1, 2, 3)
        df = _create_minimal_run_df(n_samples=160)
        feat_df, _ = extract_causal_features(df)
        self.assertEqual(len(feat_df), 4)
        # Window 0 self-references
        self.assertEqual(feat_df["r_baseline_delta"].iloc[0], 0.0)
        self.assertEqual(feat_df["r_ratio"].iloc[0], 1.0)
        # Window 1 has delta 0.0 and ratio 1.0 relative to itself
        self.assertAlmostEqual(feat_df["r_baseline_delta"].iloc[1], 0.0, places=5)
        self.assertAlmostEqual(feat_df["r_ratio"].iloc[1], 1.0, places=5)

    def test_resistance_slope_sign(self):
        # Steadily dropping voltage simulates rising contact resistance
        df_rising = _create_minimal_run_df(n_samples=120)
        df_rising["v_bus"] = 13.8 - np.linspace(0.0, 1.0, 120)
        feat_df, _ = extract_causal_features(df_rising)
        self.assertGreater(feat_df["r_circuit_slope"].iloc[0], 0.0)


class TestBranchLeakageAndImbalance(unittest.TestCase):
    """Unit tests for Feature 7: Dual-Sensor Branch Leakage & Imbalance."""

    def test_perfectly_balanced_branches(self):
        df = _create_minimal_run_df(n_samples=120, csm1=8.0, csm2=8.0)
        feat_df, _ = extract_causal_features(df)
        self.assertAlmostEqual(feat_df["csm_ratio_mean"].iloc[0], 1.0, places=4)
        self.assertAlmostEqual(feat_df["csm_imbalance_mean"].iloc[0], 0.0, places=4)

    def test_severe_branch_leakage_imbalance(self):
        df = _create_minimal_run_df(n_samples=120, csm1=18.0, csm2=2.0)
        feat_df, _ = extract_causal_features(df)
        # |18 - 2| / (18 + 2) = 16 / 20 = 0.8
        self.assertAlmostEqual(feat_df["csm_imbalance_mean"].iloc[0], 0.8, places=3)
        self.assertGreater(feat_df["csm_imbalance_mean"].iloc[0], 0.70)

    def test_both_branches_zero_idle_handling(self):
        df = _create_minimal_run_df(n_samples=120, csm1=0.0, csm2=0.0)
        feat_df, _ = extract_causal_features(df)
        self.assertEqual(feat_df["csm_ratio_mean"].iloc[0], 1.0)
        self.assertEqual(feat_df["csm_imbalance_mean"].iloc[0], 0.0)

    def test_extreme_branch_ratio_clamped(self):
        df = _create_minimal_run_df(n_samples=120, csm1=0.001, csm2=25.0)
        feat_df, _ = extract_causal_features(df)
        self.assertTrue(np.all(feat_df["csm_ratio_max"] <= 50.0))

    def test_causal_ewma_smoothing(self):
        # 160 samples -> 4 windows
        df = _create_minimal_run_df(n_samples=160, csm1=10.0, csm2=5.0)
        feat_df, _ = extract_causal_features(df)
        # In a constant signal, EWMA converges exactly to the mean
        for i in range(len(feat_df)):
            self.assertAlmostEqual(
                feat_df["csm_imbalance_ewma"].iloc[i],
                feat_df["csm_imbalance_mean"].iloc[i],
                places=4,
            )


class TestArcingAndIntermittentOpenMetrics(unittest.TestCase):
    """Unit tests for Feature 8: Arcing & Intermittent Open Metrics."""

    def test_healthy_zero_dropouts(self):
        df = _create_minimal_run_df(n_samples=120, dropout_frac=0.0)
        feat_df, _ = extract_causal_features(df)
        self.assertEqual(feat_df["dropout_frac_mean"].iloc[0], 0.0)
        self.assertEqual(feat_df["dropout_frac_max"].iloc[0], 0.0)
        self.assertEqual(feat_df["dropout_count"].iloc[0], 0.0)

    def test_discrete_dropout_burst(self):
        df = _create_minimal_run_df(n_samples=120)
        # Inject 5 dropouts in window 0 (samples 10-14)
        df.loc[10:14, "dropout_frac"] = 1.0
        df.loc[10:14, "csm1"] = 0.0
        feat_df, _ = extract_causal_features(df)
        self.assertGreater(feat_df["dropout_count"].iloc[0], 0.0)
        self.assertGreater(feat_df["dropout_frac_max"].iloc[0], 0.0)

    def test_quantum_didt_spike_calibration(self):
        # 6.6 A single-step jump in 0.1 s yields 66.0 A/s transition rate
        df = _create_minimal_run_df(n_samples=120, csm1=10.0)
        df.loc[25, "csm1"] = 16.6
        feat_df, _ = extract_causal_features(df)
        self.assertAlmostEqual(feat_df["didt_peak"].iloc[0], 66.0, delta=1.0)

    def test_constant_signal_zero_jitter_and_outliers(self):
        df = _create_minimal_run_df(n_samples=120, csm1=10.0)
        feat_df, _ = extract_causal_features(df)
        self.assertEqual(feat_df["didt_peak"].iloc[0], 0.0)
        self.assertEqual(feat_df["didt_std"].iloc[0], 0.0)
        self.assertEqual(feat_df["outlier_3sigma_frac"].iloc[0], 0.0)
        self.assertEqual(feat_df["current_hf_jitter"].iloc[0], 0.0)


class TestThermalStressTracking(unittest.TestCase):
    """Unit tests for Feature 9: Thermal-Stress Tracking."""

    def test_zero_current_zero_joule_energy(self):
        df = _create_minimal_run_df(n_samples=120, csm1=0.0)
        feat_df, _ = extract_causal_features(df)
        self.assertEqual(feat_df["joule_energy"].iloc[0], 0.0)
        self.assertEqual(feat_df["thermal_to_elec_ratio"].iloc[0], 0.0)

    def test_sustained_overload_vs_brief_inrush_thermal_stress(self):
        # Run 1: Brief inrush (0.4s spike to 28A, then 8A idle)
        df_inrush = _create_minimal_run_df(n_samples=150, csm1=8.0)
        df_inrush.loc[0:3, "csm1"] = 28.0

        # Run 2: Sustained overload (28A for entire 15.0s)
        df_overload = _create_minimal_run_df(n_samples=150, csm1=28.0)

        f_inrush, _ = extract_causal_features(df_inrush)
        f_overload, _ = extract_causal_features(df_overload)

        # Sustained overload must accumulate significantly higher thermal stress index
        self.assertGreater(
            f_overload["thermal_stress_index"].iloc[-1],
            f_inrush["thermal_stress_index"].iloc[-1] * 5.0,
        )

    def test_cooling_negative_temperature_slope(self):
        df = _create_minimal_run_df(n_samples=120)
        df["temp_c"] = 60.0 - np.linspace(0, 10, 120)  # -1.0 °C/s cooling
        feat_df, _ = extract_causal_features(df)
        self.assertLess(feat_df["temp_c_slope"].iloc[0], 0.0)
        self.assertLess(feat_df["thermal_to_elec_ratio"].iloc[0], 0.0)


class TestAntiLeakageAndContractCompliance(unittest.TestCase):
    """Unit tests for Feature 10: Anti-Leakage & Contract Guarantees."""

    def test_zero_forbidden_ground_truth_intersection(self):
        df = _create_minimal_run_df(n_samples=120)
        _, feat_names = extract_causal_features(df)
        leakage = set(feat_names).intersection(FORBIDDEN_GROUND_TRUTH_COLUMNS)
        self.assertEqual(
            len(leakage), 0, f"Target leakage detected in features: {leakage}"
        )

    def test_float32_downcasting_all_features(self):
        df = _create_minimal_run_df(n_samples=120)
        feat_df, feat_names = extract_causal_features(df)
        for col in feat_names:
            self.assertEqual(
                feat_df[col].dtype,
                np.float32,
                f"Feature '{col}' is {feat_df[col].dtype}, expected float32",
            )

    def test_run_boundary_isolation_no_contamination(self):
        df1 = _create_minimal_run_df(run_id="RUN_A", n_samples=120, csm1=5.0)
        df2 = _create_minimal_run_df(run_id="RUN_B", n_samples=120, csm1=25.0)
        combined = pd.concat([df1, df2], ignore_index=True)

        feat_df, _ = extract_causal_features(combined)
        self.assertEqual(set(feat_df["id"].unique()), {"RUN_A", "RUN_B"})

        a_csm = feat_df[feat_df["id"] == "RUN_A"]["csm1_mean"]
        b_csm = feat_df[feat_df["id"] == "RUN_B"]["csm1_mean"]

        self.assertTrue(np.all(a_csm < 10.0))
        self.assertTrue(np.all(b_csm > 20.0))

    def test_deterministic_reproducibility(self):
        df = _create_minimal_run_df(n_samples=150)
        f1, _ = extract_causal_features(df)
        f2, _ = extract_causal_features(df)
        pd.testing.assert_frame_equal(f1, f2)

    def test_shuffled_rows_sorted_chronologically(self):
        df = _create_minimal_run_df(n_samples=120)
        shuffled = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
        f_ordered, _ = extract_causal_features(df)
        f_shuffled, _ = extract_causal_features(shuffled)
        pd.testing.assert_frame_equal(f_ordered, f_shuffled)


if __name__ == "__main__":
    unittest.main()
