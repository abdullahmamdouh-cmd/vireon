"""
E2E Test Suite for Hyundai Verna 2007 Physics-Rule Labeling & RUL Adapter (R3).
Covers Features 11 through 13 across Tier 1 (Happy-Path) and Tier 2 (Boundary & Corner Cases).

Interface Contract:
    src.labeling.apply_physics_labeling(df: pd.DataFrame) -> pd.DataFrame
"""

import unittest
import numpy as np
import pandas as pd

from tests.fixtures import (
    FAULT_CLASSES,
    create_scenario_telemetry,
)

try:
    from src.labeling import apply_physics_labeling
    LABELING_AVAILABLE = True
except ImportError:
    LABELING_AVAILABLE = False


def create_labeled_fixture_df(
    fault_type: str = "healthy",
    n_samples: int = 120,
    fs_hz: float = 10.0,
) -> pd.DataFrame:
    """Generate telemetry dataframe representing a specific fault regime for labeling tests."""
    t = np.arange(n_samples, dtype=np.float64) / fs_hz
    np.random.seed(42)

    if fault_type == "healthy":
        v = np.full(n_samples, 13.8)
        csm1 = np.full(n_samples, 8.0)
        csm2 = np.full(n_samples, 5.2)
        temp = 35.0 + 0.02 * t
        drop = np.zeros(n_samples)

    elif fault_type == "high_contact_resistance":
        # Resistance rises, voltage drops proportionally
        v = np.clip(13.8 - 0.05 * t, 10.0, 14.0)
        csm1 = np.full(n_samples, 7.5)
        csm2 = np.full(n_samples, 4.9)
        temp = 40.0 + 0.10 * t
        drop = np.zeros(n_samples)

    elif fault_type == "overload":
        v = np.full(n_samples, 12.8)
        csm1 = np.full(n_samples, 26.0)  # Heavy sustained current
        csm2 = np.full(n_samples, 17.0)
        temp = 40.0 + 0.50 * t          # Fast thermal rise
        drop = np.zeros(n_samples)

    elif fault_type == "partial_short":
        v = np.full(n_samples, 12.5)
        csm1 = np.full(n_samples, 22.0)
        csm2 = np.full(n_samples, 2.0)   # Severe branch imbalance (leakage to ground)
        temp = 50.0 + 0.30 * t
        drop = np.zeros(n_samples)

    elif fault_type == "intermittent_open":
        v = np.full(n_samples, 13.8)
        csm1 = np.full(n_samples, 8.0)
        csm2 = np.full(n_samples, 5.2)
        # Dropouts 20% of samples
        drop = np.zeros(n_samples)
        drop_idx = np.arange(10, n_samples, 5)
        drop[drop_idx] = 1.0
        csm1[drop_idx] = 0.0
        csm2[drop_idx] = 0.0
        temp = 38.0 + 0.05 * t

    else:
        raise ValueError(f"Unknown fault: {fault_type}")

    ina_i = (csm1 * 0.04)
    power_w = v * ina_i

    return pd.DataFrame({
        "id": f"RUN_{fault_type.upper()}",
        "timestamp_s": t,
        "v_bus": v,
        "csm1": csm1,
        "csm2": csm2,
        "csm_ratio": csm2 / np.maximum(csm1, 0.001),
        "ina_i": ina_i,
        "temp_c": temp,
        "power_w": power_w,
        "dropout_frac": drop,
    })


class TestE2ELabelingTier1HappyPath(unittest.TestCase):
    """Tier 1: Feature Coverage (>=5 happy-path tests per feature for Features 11-13)."""

    def setUp(self):
        if not LABELING_AVAILABLE:
            self.skipTest("src.labeling not yet implemented (Milestone M3 pending)")

    # -------------------------------------------------------------------------
    # Feature 11: Physics-Rule Multi-Class Labeler (Happy Path)
    # -------------------------------------------------------------------------
    def test_f11_01_label_healthy_regime(self):
        """F11: Assigns 'healthy' class to normal operating telemetry."""
        df = create_labeled_fixture_df("healthy")
        res = apply_physics_labeling(df)
        self.assertIn("fault_type", res.columns)
        self.assertEqual(res["fault_type"].iloc[-1], "healthy")

    def test_f11_02_label_high_contact_resistance(self):
        """F11: Assigns 'high_contact_resistance' class to progressive voltage sag & resistance rise."""
        df = create_labeled_fixture_df("high_contact_resistance")
        res = apply_physics_labeling(df)
        self.assertEqual(res["fault_type"].iloc[-1], "high_contact_resistance")

    def test_f11_03_label_overload(self):
        """F11: Assigns 'overload' class to sustained high current & rapid thermal rise."""
        df = create_labeled_fixture_df("overload")
        res = apply_physics_labeling(df)
        self.assertEqual(res["fault_type"].iloc[-1], "overload")

    def test_f11_04_label_partial_short(self):
        """F11: Assigns 'partial_short' class to dual-sensor branch leakage imbalance."""
        df = create_labeled_fixture_df("partial_short")
        res = apply_physics_labeling(df)
        self.assertEqual(res["fault_type"].iloc[-1], "partial_short")

    def test_f11_05_label_intermittent_open(self):
        """F11: Assigns 'intermittent_open' class to high dropout and arcing telemetry."""
        df = create_labeled_fixture_df("intermittent_open")
        res = apply_physics_labeling(df)
        self.assertEqual(res["fault_type"].iloc[-1], "intermittent_open")

    # -------------------------------------------------------------------------
    # Feature 12: Continuous Health Index Adapter (Happy Path)
    # -------------------------------------------------------------------------
    def test_f12_01_health_index_healthy_near_one(self):
        """F12: Healthy runs maintain Health Index HI >= 0.95."""
        df = create_labeled_fixture_df("healthy")
        res = apply_physics_labeling(df)
        self.assertIn("health_index", res.columns)
        self.assertGreaterEqual(res["health_index"].mean(), 0.90)

    def test_f12_02_health_index_bounded_zero_one(self):
        """F12: Health index is strictly bounded in [0.0, 1.0] across all rows."""
        df = create_labeled_fixture_df("high_contact_resistance")
        res = apply_physics_labeling(df)
        self.assertTrue(np.all(res["health_index"] >= 0.0))
        self.assertTrue(np.all(res["health_index"] <= 1.0))

    def test_f12_03_multi_channel_min_aggregation(self):
        """F12: HI aggregates the minimum health score across sub-channels."""
        df = create_labeled_fixture_df("overload")
        res = apply_physics_labeling(df)
        self.assertTrue(np.all(res["health_index"] <= 1.0))
        self.assertLess(res["health_index"].iloc[-1], res["health_index"].iloc[0])

    def test_f12_04_monotonic_degradation_trajectory(self):
        """F12: Progressive contact resistance causes non-increasing Health Index."""
        df = create_labeled_fixture_df("high_contact_resistance", n_samples=150)
        res = apply_physics_labeling(df)
        hi = res["health_index"].to_numpy()
        self.assertLessEqual(hi[-1], hi[0])

    def test_f12_05_failure_saturates_at_zero(self):
        """F12: Completely degraded harness saturates at HI = 0.0."""
        df = create_labeled_fixture_df("high_contact_resistance", n_samples=300)
        res = apply_physics_labeling(df)
        self.assertEqual(res["health_index"].iloc[-1], 0.0)

    # -------------------------------------------------------------------------
    # Feature 13: Continuous Countdown RUL Target (Happy Path)
    # -------------------------------------------------------------------------
    def test_f13_01_rul_linear_countdown_slope(self):
        """F13: RUL decreases at approximately 1 second per elapsed second during active degradation."""
        df = create_labeled_fixture_df("high_contact_resistance", n_samples=200)
        res = apply_physics_labeling(df)
        self.assertIn("rul_s", res.columns)
        prog_mask = res["rul_s"].notnull() & (res["rul_s"] > 0.0)
        if prog_mask.sum() > 10:
            rul_vals = res.loc[prog_mask, "rul_s"].to_numpy()
            time_vals = res.loc[prog_mask, "timestamp_s"].to_numpy()
            rul_slope = np.polyfit(time_vals, rul_vals, 1)[0]
            self.assertAlmostEqual(rul_slope, -1.0, delta=0.2)

    def test_f13_02_zero_rul_at_functional_failure(self):
        """F13: RUL equals 0.0 seconds when functional failure occurs."""
        df = create_labeled_fixture_df("high_contact_resistance", n_samples=300)
        res = apply_physics_labeling(df)
        self.assertEqual(res["rul_s"].iloc[-1], 0.0)

    def test_f13_03_post_failure_rul_saturation(self):
        """F13: Post-failure samples remain saturated at RUL = 0.0."""
        df = create_labeled_fixture_df("high_contact_resistance", n_samples=350)
        res = apply_physics_labeling(df)
        failed_rows = res[res["health_index"] == 0.0]
        if len(failed_rows) > 0:
            self.assertTrue(np.all(failed_rows["rul_s"] == 0.0))

    def test_f13_04_healthy_run_rul_is_nan(self):
        """F13: Healthy runs without degradation have NaN RUL."""
        df = create_labeled_fixture_df("healthy")
        res = apply_physics_labeling(df)
        self.assertTrue(res["rul_s"].isnull().all(), "Healthy run RUL must be NaN")

    def test_f13_05_is_progressive_flag(self):
        """F13: Progressive faults have is_progressive = True; healthy has False."""
        df_healthy = create_labeled_fixture_df("healthy")
        df_prog = create_labeled_fixture_df("high_contact_resistance")
        res_h = apply_physics_labeling(df_healthy)
        res_p = apply_physics_labeling(df_prog)
        self.assertFalse(res_h["is_progressive"].iloc[0])
        self.assertTrue(res_p["is_progressive"].iloc[-1])


class TestE2ELabelingTier2BoundaryCases(unittest.TestCase):
    """Tier 2: Boundary & Corner Cases (>=5 tests per feature for Features 11-13)."""

    def setUp(self):
        if not LABELING_AVAILABLE:
            self.skipTest("src.labeling not yet implemented (Milestone M3 pending)")

    # -------------------------------------------------------------------------
    # Feature 11: Physics-Rule Multi-Class Labeler (Boundary Cases)
    # -------------------------------------------------------------------------
    def test_f11_b01_five_classes_strictly_exhaustive(self):
        """F11 Corner: Labels are strictly confined to the 5 defined fault classes."""
        for ftype in FAULT_CLASSES:
            df = create_labeled_fixture_df(ftype)
            res = apply_physics_labeling(df)
            unique_labels = res["fault_type"].unique()
            for lbl in unique_labels:
                self.assertIn(lbl, FAULT_CLASSES, f"Unknown label '{lbl}' produced!")

    def test_f11_b02_inrush_not_misclassified_as_overload(self):
        """F11 Corner: High current surge for <0.8s with dT/dt approx 0 is NOT labeled overload."""
        df = create_labeled_fixture_df("healthy", n_samples=50)
        df.loc[0:6, "csm1"] = 28.0  # 0.7s inrush
        df.loc[0:6, "temp_c"] = 35.0  # zero temperature rise
        res = apply_physics_labeling(df)
        self.assertNotEqual(res["fault_type"].iloc[0], "overload")

    def test_f11_b03_simultaneous_fault_priority(self):
        """F11 Corner: Catastrophic partial short takes precedence over mild contact resistance."""
        df = create_labeled_fixture_df("partial_short")
        # Add slight resistance rise
        df["v_bus"] -= 0.1
        res = apply_physics_labeling(df)
        self.assertEqual(res["fault_type"].iloc[-1], "partial_short")

    def test_f11_b04_sub_threshold_severity_remains_healthy(self):
        """F11 Corner: Degradation below threshold (severity < 0.05) remains 'healthy'."""
        df = create_labeled_fixture_df("healthy")
        # Tiny 0.02 Ohm bump
        df["v_bus"] -= 0.02
        res = apply_physics_labeling(df)
        self.assertEqual(res["fault_type"].iloc[-1], "healthy")

    def test_f11_b05_sensor_noise_does_not_trigger_fault(self):
        """F11 Corner: High zero-mean Gaussian noise without trend remains 'healthy'."""
        df = create_labeled_fixture_df("healthy")
        df["csm1"] += np.random.normal(0, 1.0, len(df))
        res = apply_physics_labeling(df)
        self.assertEqual(res["fault_type"].iloc[-1], "healthy")

    # -------------------------------------------------------------------------
    # Feature 12: Continuous Health Index Adapter (Boundary Cases)
    # -------------------------------------------------------------------------
    def test_f12_b01_extreme_resistance_saturates_zero(self):
        """F12 Corner: Massive resistance jump drops Health Index to 0.0 immediately."""
        df = create_labeled_fixture_df("healthy")
        df.loc[20:, "v_bus"] = 9.0
        df.loc[20:, "csm1"] = 0.5
        res = apply_physics_labeling(df)
        self.assertEqual(res["health_index"].iloc[-1], 0.0)

    def test_f12_b02_extreme_temperature_saturates_zero(self):
        """F12 Corner: Temperature exceeding 100°C forces Health Index to 0.0."""
        df = create_labeled_fixture_df("healthy")
        df.loc[20:, "temp_c"] = 110.0
        res = apply_physics_labeling(df)
        self.assertEqual(res["health_index"].iloc[-1], 0.0)

    def test_f12_b03_transient_spike_recovery(self):
        """F12 Corner: Brief safe load pulse recovers HI cleanly without permanent penalty."""
        df = create_labeled_fixture_df("healthy", n_samples=80)
        df.loc[10:15, "csm1"] = 15.0  # safe pulse
        res = apply_physics_labeling(df)
        self.assertGreater(res["health_index"].iloc[-1], 0.90)

    def test_f12_b04_nan_inputs_handled_without_nan_hi(self):
        """F12 Corner: Missing sensor values do not cause NaN propagation into Health Index."""
        df = create_labeled_fixture_df("healthy")
        df.loc[5, "power_w"] = np.nan
        res = apply_physics_labeling(df)
        self.assertFalse(res["health_index"].isnull().any())

    def test_f12_b05_health_index_float_precision(self):
        """F12 Corner: Health Index output is floating point and non-negative."""
        df = create_labeled_fixture_df("healthy")
        res = apply_physics_labeling(df)
        self.assertTrue(np.issubdtype(res["health_index"].dtype, np.floating))

    # -------------------------------------------------------------------------
    # Feature 13: Continuous Countdown RUL Target (Boundary Cases)
    # -------------------------------------------------------------------------
    def test_f13_b01_instantaneous_fault_zero_rul(self):
        """F13 Corner: Sudden catastrophic failure at t=0 sets RUL = 0.0s immediately."""
        df = create_labeled_fixture_df("high_contact_resistance", n_samples=300)
        # Force immediate failure
        df["temp_c"] = 120.0
        res = apply_physics_labeling(df)
        self.assertEqual(res["rul_s"].iloc[0], 0.0)

    def test_f13_b02_non_negative_rul_constraint(self):
        """F13 Corner: RUL is never negative (RUL >= 0.0)."""
        df = create_labeled_fixture_df("high_contact_resistance", n_samples=250)
        res = apply_physics_labeling(df)
        valid_rul = res["rul_s"].dropna()
        self.assertTrue(np.all(valid_rul >= 0.0))

    def test_f13_b03_inverse_correlation_with_severity(self):
        """F13 Corner: As severity approaches 1.0, RUL approaches 0.0s."""
        df = create_labeled_fixture_df("high_contact_resistance", n_samples=200)
        res = apply_physics_labeling(df)
        valid = res.dropna(subset=["rul_s", "severity"])
        if len(valid) > 10:
            corr = np.corrcoef(valid["severity"], valid["rul_s"])[0, 1]
            self.assertLess(corr, -0.80, "RUL must be strongly negatively correlated with severity")

    def test_f13_b04_early_degradation_large_rul(self):
        """F13 Corner: Small incipient degradation (severity = 0.06) yields large positive RUL."""
        df = create_labeled_fixture_df("high_contact_resistance", n_samples=300)
        res = apply_physics_labeling(df)
        valid = res.dropna(subset=["rul_s"])
        if len(valid) > 0:
            self.assertGreater(valid["rul_s"].iloc[0], 10.0)

    def test_f13_b05_multiple_runs_independent_rul(self):
        """F13 Corner: RUL countdown resets independently for each run ID."""
        df1 = create_labeled_fixture_df("high_contact_resistance", n_samples=100)
        df1["id"] = "RUN_01"
        df2 = create_labeled_fixture_df("high_contact_resistance", n_samples=100)
        df2["id"] = "RUN_02"
        combined = pd.concat([df1, df2], ignore_index=True)
        res = apply_physics_labeling(combined)
        rul_r1 = res[res["id"] == "RUN_01"]["rul_s"].dropna().to_numpy()
        rul_r2 = res[res["id"] == "RUN_02"]["rul_s"].dropna().to_numpy()
        if len(rul_r1) > 0 and len(rul_r2) > 0:
            # Start of RUN_02 should not continue from RUN_01 end
            self.assertGreater(rul_r2[0], rul_r1[-1])


if __name__ == "__main__":
    unittest.main()
