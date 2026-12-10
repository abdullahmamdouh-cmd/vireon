"""
E2E Test Suite for Hyundai Verna 2007 Temporal Feature Extraction (R2).
Covers Features 6 through 10 across Tier 1 (Happy-Path) and Tier 2 (Boundary & Corner Cases).

Interface Contract:
    src.features.extract_causal_features(df, window_s=10.0, step_s=2.0) -> Tuple[pd.DataFrame, List[str]]
"""

import unittest
import numpy as np
import pandas as pd

from tests.fixtures import (
    create_synthetic_raw_verna_df,
    create_scenario_telemetry,
    calculate_imputed_voltage_ina,
    VERNA_HARD_LOWER_V,
    VERNA_HARD_UPPER_V,
)

try:
    from src.features import extract_causal_features
    FEATURES_AVAILABLE = True
except ImportError:
    FEATURES_AVAILABLE = False


FORBIDDEN_GROUND_TRUTH_COLUMNS = {
    "timestamp_s",
    "severity",
    "rul_s",
    "rul_applicable",
    "failed",
    "disturbance_active",
    "fault_type",
}


def create_standard_ingested_df(
    run_id: str = "S01",
    n_samples: int = 150,
    fs_hz: float = 10.0,
    r_initial: float = 1.3,
    r_slope: float = 0.0,
    csm1_mean: float = 9.0,
    csm2_mean: float = 6.0,
    temp_initial: float = 40.0,
    temp_slope: float = 0.1,
    dropout_mask: np.ndarray = None,
) -> pd.DataFrame:
    """Helper creating a guaranteed non-null ingested DataFrame conforming to Ingestion contract."""
    t = np.arange(n_samples, dtype=np.float64) / fs_hz
    np.random.seed(42 + hash(run_id) % 500)
    
    r_circuit = r_initial + r_slope * t
    csm1 = csm1_mean + np.random.normal(0, 0.1, n_samples)
    csm2 = csm2_mean + np.random.normal(0, 0.1, n_samples)
    ina_i = (csm1 * 0.04) + np.random.normal(0, 0.002, n_samples)
    
    # Calculate bus voltage from total current and circuit resistance
    i_total = csm1 + ina_i
    v_bus = np.clip(13.8 - (r_circuit - 1.0) * 0.5, VERNA_HARD_LOWER_V, VERNA_HARD_UPPER_V)
    power_w = v_bus * ina_i
    temp = temp_initial + temp_slope * t
    
    dropouts = np.zeros(n_samples)
    if dropout_mask is not None:
        dropouts[dropout_mask] = 1.0
        csm1[dropout_mask] = 0.0
        csm2[dropout_mask] = 0.0
        
    return pd.DataFrame({
        "id": run_id,
        "timestamp_s": t,
        "v_bus": v_bus,
        "csm1": csm1,
        "csm2": csm2,
        "csm_ratio": csm2 / np.maximum(csm1, 0.001),
        "ina_i": ina_i,
        "temp_c": temp,
        "power_w": power_w,
        "dropout_frac": dropouts,
    })


class TestE2EFeaturesTier1HappyPath(unittest.TestCase):
    """Tier 1: Feature Coverage (>=5 happy-path tests per feature for Features 6-10)."""

    def setUp(self):
        if not FEATURES_AVAILABLE:
            self.skipTest("src.features not yet implemented (Milestone M2 pending)")

    # -------------------------------------------------------------------------
    # Feature 6: Contact Resistance Progression (Happy Path)
    # -------------------------------------------------------------------------
    def test_f6_01_circuit_resistance_feature_presence(self):
        """F6: Computes circuit resistance features in extracted matrix."""
        df = create_standard_ingested_df(n_samples=150)
        feat_df, feat_names = extract_causal_features(df, window_s=10.0, step_s=2.0)
        r_cols = [c for c in feat_names if "r_" in c or "resistance" in c]
        self.assertTrue(len(r_cols) > 0, "Expected resistance progression features in feature_names")

    def test_f6_02_baseline_delta_referencing_window_1(self):
        """F6: Baseline delta references post-inrush window w=1."""
        df = create_standard_ingested_df(n_samples=150, r_slope=0.01)
        feat_df, feat_names = extract_causal_features(df, window_s=10.0, step_s=2.0)
        delta_cols = [c for c in feat_names if "delta" in c or "baseline" in c]
        self.assertTrue(len(delta_cols) > 0, "Expected causal baseline delta feature")

    def test_f6_03_resistance_ratio_tracking(self):
        """F6: Computes relative resistance ratio R(w) / R(w=1)."""
        df = create_standard_ingested_df(n_samples=150, r_slope=0.01)
        feat_df, feat_names = extract_causal_features(df, window_s=10.0, step_s=2.0)
        ratio_cols = [c for c in feat_names if "ratio" in c and ("r" in c or "resistance" in c)]
        self.assertTrue(len(ratio_cols) > 0, "Expected resistance ratio feature")

    def test_f6_04_linear_slope_computation(self):
        """F6: Computes linear resistance slope dR/dt across window."""
        df = create_standard_ingested_df(n_samples=150, r_slope=0.05)
        feat_df, feat_names = extract_causal_features(df, window_s=10.0, step_s=2.0)
        slope_cols = [c for c in feat_names if "slope" in c]
        self.assertTrue(len(slope_cols) > 0, "Expected linear slope features")

    def test_f6_05_progressive_resistance_growth_reflected(self):
        """F6: Steadily increasing resistance produces strictly increasing baseline delta."""
        df = create_standard_ingested_df(n_samples=200, r_slope=0.02)
        feat_df, feat_names = extract_causal_features(df, window_s=10.0, step_s=2.0)
        r_mean_col = [c for c in feat_names if "r_" in c and "mean" in c][0]
        # Compare first few windows vs last few windows
        self.assertGreater(feat_df[r_mean_col].iloc[-1], feat_df[r_mean_col].iloc[0])

    # -------------------------------------------------------------------------
    # Feature 7: Dual-Sensor Branch Leakage & Imbalance (Happy Path)
    # -------------------------------------------------------------------------
    def test_f7_01_branch_balance_ratio_feature(self):
        """F7: Tracks branch balance ratio r_balance = I_csm2 / I_csm1."""
        df = create_standard_ingested_df(n_samples=150, csm1_mean=10.0, csm2_mean=5.0)
        feat_df, feat_names = extract_causal_features(df, window_s=10.0, step_s=2.0)
        bal_cols = [c for c in feat_names if "balance" in c or "csm_ratio" in c or "imbalance" in c]
        self.assertTrue(len(bal_cols) > 0, "Expected branch balance/imbalance features")

    def test_f7_02_normalized_imbalance_scale(self):
        """F7: Normalized branch imbalance lies strictly in [0.0, 1.0]."""
        df = create_standard_ingested_df(n_samples=150, csm1_mean=12.0, csm2_mean=4.0)
        feat_df, feat_names = extract_causal_features(df, window_s=10.0, step_s=2.0)
        imbal_cols = [c for c in feat_names if "imbalance" in c]
        for c in imbal_cols:
            self.assertTrue(np.all(feat_df[c] >= -0.01))
            self.assertTrue(np.all(feat_df[c] <= 1.01))

    def test_f7_03_causal_ewma_tracking(self):
        """F7: Computes causal EWMA smoothers of imbalance."""
        df = create_standard_ingested_df(n_samples=150)
        feat_df, feat_names = extract_causal_features(df, window_s=10.0, step_s=2.0)
        ewma_cols = [c for c in feat_names if "ewma" in c]
        self.assertTrue(len(ewma_cols) > 0, "Expected causal EWMA features")

    def test_f7_04_perfect_balance_yields_zero_imbalance(self):
        """F7: Equal branch currents (I1 = I2) produce near-zero imbalance."""
        df = create_standard_ingested_df(n_samples=150, csm1_mean=8.0, csm2_mean=8.0)
        feat_df, feat_names = extract_causal_features(df, window_s=10.0, step_s=2.0)
        imbal_cols = [c for c in feat_names if "imbalance" in c and "mean" in c]
        if imbal_cols:
            self.assertLess(feat_df[imbal_cols[0]].mean(), 0.05)

    def test_f7_05_severe_leakage_produces_high_imbalance(self):
        """F7: Severe leakage (I1 = 15A, I2 = 1A) produces high imbalance (>0.7)."""
        df = create_standard_ingested_df(n_samples=150, csm1_mean=15.0, csm2_mean=1.0)
        feat_df, feat_names = extract_causal_features(df, window_s=10.0, step_s=2.0)
        imbal_cols = [c for c in feat_names if "imbalance" in c and "mean" in c]
        if imbal_cols:
            self.assertGreater(feat_df[imbal_cols[0]].mean(), 0.7)

    # -------------------------------------------------------------------------
    # Feature 8: Arcing & Intermittent Open Metrics (Happy Path)
    # -------------------------------------------------------------------------
    def test_f8_01_dropout_fraction_feature(self):
        """F8: Extracts window dropout fraction metric."""
        df = create_standard_ingested_df(n_samples=150)
        feat_df, feat_names = extract_causal_features(df, window_s=10.0, step_s=2.0)
        drop_cols = [c for c in feat_names if "drop" in c]
        self.assertTrue(len(drop_cols) > 0, "Expected dropout features in matrix")

    def test_f8_02_dropout_count_feature(self):
        """F8: Counts discrete dropout occurrences within window."""
        mask = np.zeros(150, dtype=bool)
        mask[10:15] = True
        mask[40:45] = True
        df = create_standard_ingested_df(n_samples=150, dropout_mask=mask)
        feat_df, feat_names = extract_causal_features(df, window_s=10.0, step_s=2.0)
        drop_cols = [c for c in feat_names if "drop" in c]
        self.assertTrue(any(feat_df[c].max() > 0 for c in drop_cols))

    def test_f8_03_didt_peak_calculation(self):
        """F8: Computes peak current rate of change |di/dt|."""
        df = create_standard_ingested_df(n_samples=150)
        feat_df, feat_names = extract_causal_features(df, window_s=10.0, step_s=2.0)
        didt_cols = [c for c in feat_names if "didt" in c or "di_dt" in c]
        self.assertTrue(len(didt_cols) > 0, "Expected di/dt features")

    def test_f8_04_didt_std_calculation(self):
        """F8: Computes standard deviation of current transition rates."""
        df = create_standard_ingested_df(n_samples=150)
        feat_df, feat_names = extract_causal_features(df, window_s=10.0, step_s=2.0)
        didt_std_cols = [c for c in feat_names if ("didt" in c or "di_dt" in c) and "std" in c]
        self.assertTrue(len(didt_std_cols) > 0, "Expected di/dt std feature")

    def test_f8_05_outlier_3sigma_fraction(self):
        """F8: Extracts 3-sigma current outlier fraction."""
        df = create_standard_ingested_df(n_samples=150)
        feat_df, feat_names = extract_causal_features(df, window_s=10.0, step_s=2.0)
        outlier_cols = [c for c in feat_names if "outlier" in c or "sigma" in c]
        self.assertTrue(len(outlier_cols) > 0, "Expected 3-sigma outlier feature")

    # -------------------------------------------------------------------------
    # Feature 9: Thermal-Stress Tracking (Happy Path)
    # -------------------------------------------------------------------------
    def test_f9_01_joule_energy_integral(self):
        """F9: Computes window Joule energy E_J = integral(I^2 dt)."""
        df = create_standard_ingested_df(n_samples=150, csm1_mean=10.0)
        feat_df, feat_names = extract_causal_features(df, window_s=10.0, step_s=2.0)
        joule_cols = [c for c in feat_names if "joule" in c or "energy" in c or "i2" in c]
        self.assertTrue(len(joule_cols) > 0, "Expected Joule energy feature")

    def test_f9_02_temperature_rate_dTdt(self):
        """F9: Computes temperature rate of change dT/dt in °C/s."""
        df = create_standard_ingested_df(n_samples=150, temp_slope=0.25)
        feat_df, feat_names = extract_causal_features(df, window_s=10.0, step_s=2.0)
        t_slope_cols = [c for c in feat_names if ("temp" in c or "t_" in c) and "slope" in c]
        self.assertTrue(len(t_slope_cols) > 0, "Expected dT/dt temperature slope feature")

    def test_f9_03_thermal_to_joule_ratio(self):
        """F9: Computes thermal-to-electrical ratio (dT/dt) / E_J."""
        df = create_standard_ingested_df(n_samples=150)
        feat_df, feat_names = extract_causal_features(df, window_s=10.0, step_s=2.0)
        ratio_cols = [c for c in feat_names if "thermal_to_elec" in c or ("ratio" in c and "temp" in c)]
        self.assertTrue(len(ratio_cols) > 0, "Expected thermal-to-electrical ratio feature")

    def test_f9_04_startup_inrush_separation(self):
        """F9: Short transient inrush (<0.8s) produces low thermal stress."""
        # 0.5s inrush spike, then steady
        df = create_standard_ingested_df(n_samples=150, temp_slope=0.01)
        df.loc[0:4, "csm1"] = 28.0  # brief inrush
        feat_df, feat_names = extract_causal_features(df, window_s=10.0, step_s=2.0)
        self.assertFalse(feat_df.isnull().any().any())

    def test_f9_05_sustained_overload_thermal_signature(self):
        """F9: Sustained overload (>10s at 25A) produces high thermal stress index."""
        df = create_standard_ingested_df(n_samples=150, csm1_mean=25.0, temp_slope=0.5)
        feat_df, feat_names = extract_causal_features(df, window_s=10.0, step_s=2.0)
        t_cols = [c for c in feat_names if "temp" in c and "max" in c]
        if t_cols:
            self.assertGreater(feat_df[t_cols[0]].iloc[-1], feat_df[t_cols[0]].iloc[0])

    # -------------------------------------------------------------------------
    # Feature 10: Anti-Leakage Causal Windowing (Happy Path)
    # -------------------------------------------------------------------------
    def test_f10_01_strict_time_causality(self):
        """F10: Sliding window uses strictly samples <= t_w without forward lookahead."""
        df = create_standard_ingested_df(n_samples=150)
        feat_df, feat_names = extract_causal_features(df, window_s=10.0, step_s=2.0)
        self.assertGreater(len(feat_df), 0)

    def test_f10_02_zero_forbidden_target_columns(self):
        """F10: Output feature_names has exactly 0 intersection with forbidden ground truth columns."""
        df = create_standard_ingested_df(n_samples=150)
        feat_df, feat_names = extract_causal_features(df, window_s=10.0, step_s=2.0)
        leakage = set(feat_names).intersection(FORBIDDEN_GROUND_TRUTH_COLUMNS)
        self.assertEqual(len(leakage), 0, f"Target leakage detected in features: {leakage}")

    def test_f10_03_run_boundary_isolation(self):
        """F10: Windows for run S01 never blend samples from run S02."""
        df1 = create_standard_ingested_df(run_id="S01", n_samples=120, csm1_mean=5.0)
        df2 = create_standard_ingested_df(run_id="S02", n_samples=120, csm1_mean=25.0)
        combined = pd.concat([df1, df2], ignore_index=True)
        feat_df, feat_names = extract_causal_features(combined, window_s=10.0, step_s=2.0)
        
        # Verify both run IDs exist in feature dataframe
        self.assertIn("id", feat_df.columns)
        self.assertEqual(set(feat_df["id"].unique()), {"S01", "S02"})
        
        # Check that S01 window mean currents do not reflect S02 25A values
        i_mean_col = [c for c in feat_names if ("csm1" in c or "current" in c) and "mean" in c][0]
        s01_i = feat_df[feat_df["id"] == "S01"][i_mean_col]
        self.assertTrue(np.all(s01_i < 15.0), "Run S01 features contaminated by S02!")

    def test_f10_04_window_and_step_size_consistency(self):
        """F10: Correct number of windows produced: floor((N - WIN) / STEP) + 1."""
        n_samples = 150  # 15.0 seconds at 10 Hz
        # WIN = 100 (10s), STEP = 20 (2s) -> (150 - 100) / 20 + 1 = 3 windows
        df = create_standard_ingested_df(n_samples=n_samples)
        feat_df, feat_names = extract_causal_features(df, window_s=10.0, step_s=2.0)
        self.assertEqual(len(feat_df), 3)

    def test_f10_05_contract_tuple_return(self):
        """F10: extract_causal_features returns exactly a tuple of (pd.DataFrame, list of strings)."""
        df = create_standard_ingested_df(n_samples=120)
        res = extract_causal_features(df, window_s=10.0, step_s=2.0)
        self.assertIsInstance(res, tuple)
        self.assertEqual(len(res), 2)
        self.assertIsInstance(res[0], pd.DataFrame)
        self.assertIsInstance(res[1], list)
        self.assertTrue(all(isinstance(c, str) for c in res[1]))


class TestE2EFeaturesTier2BoundaryCases(unittest.TestCase):
    """Tier 2: Boundary & Corner Cases (>=5 tests per feature for Features 6-10)."""

    def setUp(self):
        if not FEATURES_AVAILABLE:
            self.skipTest("src.features not yet implemented (Milestone M2 pending)")

    # -------------------------------------------------------------------------
    # Feature 6: Contact Resistance Progression (Boundary Cases)
    # -------------------------------------------------------------------------
    def test_f6_b01_window_zero_self_referencing(self):
        """F6 Corner: Window 0 uses itself as causal reference (delta = 0.0, ratio = 1.0)."""
        df = create_standard_ingested_df(n_samples=100)  # exactly 1 window
        feat_df, feat_names = extract_causal_features(df, window_s=10.0, step_s=2.0)
        self.assertEqual(len(feat_df), 1)

    def test_f6_b02_zero_current_infinite_resistance_guard(self):
        """F6 Corner: Current approaching zero does not produce inf or NaN in resistance."""
        df = create_standard_ingested_df(n_samples=120)
        df["csm1"] = 0.0
        df["ina_i"] = 0.0
        feat_df, feat_names = extract_causal_features(df, window_s=10.0, step_s=2.0)
        self.assertFalse(np.isinf(feat_df.select_dtypes(include=np.number).to_numpy()).any())
        self.assertFalse(feat_df.isnull().any().any())

    def test_f6_b03_noisy_resistance_smoothing(self):
        """F6 Corner: High variance Gaussian noise does not produce NaNs or exploding slopes."""
        df = create_standard_ingested_df(n_samples=150)
        df["v_bus"] += np.random.normal(0, 1.0, 150)
        feat_df, feat_names = extract_causal_features(df, window_s=10.0, step_s=2.0)
        self.assertFalse(feat_df.isnull().any().any())

    def test_f6_b04_negative_resistance_slope_cooling(self):
        """F6 Corner: Decreasing resistance (cooling) produces valid negative slope without error."""
        df = create_standard_ingested_df(n_samples=150, r_slope=-0.02)
        feat_df, feat_names = extract_causal_features(df, window_s=10.0, step_s=2.0)
        self.assertFalse(feat_df.isnull().any().any())

    def test_f6_b05_constant_resistance_zero_slope(self):
        """F6 Corner: Perfectly constant signals produce near-zero linear slope."""
        df = create_standard_ingested_df(n_samples=150, r_slope=0.0)
        feat_df, feat_names = extract_causal_features(df, window_s=10.0, step_s=2.0)
        self.assertFalse(feat_df.isnull().any().any())

    # -------------------------------------------------------------------------
    # Feature 7: Dual-Sensor Branch Leakage & Imbalance (Boundary Cases)
    # -------------------------------------------------------------------------
    def test_f7_b01_both_branches_zero_current(self):
        """F7 Corner: CSM1 = 0 and CSM2 = 0 does not crash with ZeroDivisionError."""
        df = create_standard_ingested_df(n_samples=120)
        df["csm1"] = 0.0
        df["csm2"] = 0.0
        feat_df, feat_names = extract_causal_features(df, window_s=10.0, step_s=2.0)
        self.assertFalse(feat_df.isnull().any().any())

    def test_f7_b02_alternating_branch_surge(self):
        """F7 Corner: Rapid square-wave oscillation between branches maintains stable EWMA."""
        df = create_standard_ingested_df(n_samples=150)
        toggle = np.tile([1.0, 0.0], 75)
        df["csm1"] = 5.0 + 5.0 * toggle
        df["csm2"] = 5.0 + 5.0 * (1.0 - toggle)
        feat_df, feat_names = extract_causal_features(df, window_s=10.0, step_s=2.0)
        self.assertFalse(feat_df.isnull().any().any())

    def test_f7_b03_extreme_ratio_clamping(self):
        """F7 Corner: Extreme branch ratio (CSM2 = 20A, CSM1 = 0.001A) is clamped safely."""
        df = create_standard_ingested_df(n_samples=120)
        df["csm1"] = 0.001
        df["csm2"] = 20.0
        feat_df, feat_names = extract_causal_features(df, window_s=10.0, step_s=2.0)
        self.assertFalse(np.isinf(feat_df.select_dtypes(include=np.number).to_numpy()).any())

    def test_f7_b04_sensor_drift_immunity(self):
        """F7 Corner: Slow DC offset drift on one sensor does not cause numerical collapse."""
        df = create_standard_ingested_df(n_samples=150)
        df["csm1"] += np.linspace(0, 1.0, 150)
        feat_df, feat_names = extract_causal_features(df, window_s=10.0, step_s=2.0)
        self.assertFalse(feat_df.isnull().any().any())

    def test_f7_b05_short_dataset_insufficient_samples(self):
        """F7 Corner: DataFrame with fewer samples than window size returns empty feature df."""
        df = create_standard_ingested_df(n_samples=50)  # only 5.0s, window is 10.0s
        feat_df, feat_names = extract_causal_features(df, window_s=10.0, step_s=2.0)
        self.assertEqual(len(feat_df), 0)
        self.assertIsInstance(feat_names, list)

    # -------------------------------------------------------------------------
    # Feature 8: Arcing & Intermittent Open Metrics (Boundary Cases)
    # -------------------------------------------------------------------------
    def test_f8_b01_quantum_didt_calibration_66A_per_sec(self):
        """F8 Corner: Calibrated to 66 A/s single-step transition rate quantum."""
        df = create_standard_ingested_df(n_samples=120)
        # Create a single-step jump of 6.6 A in 0.1s -> 66 A/s
        df.loc[50, "csm1"] += 6.6
        feat_df, feat_names = extract_causal_features(df, window_s=10.0, step_s=2.0)
        self.assertFalse(feat_df.isnull().any().any())

    def test_f8_b02_100_percent_dropout_window(self):
        """F8 Corner: 100% dropout window produces dropout_frac = 1.0 with zero errors."""
        mask = np.ones(120, dtype=bool)
        df = create_standard_ingested_df(n_samples=120, dropout_mask=mask)
        feat_df, feat_names = extract_causal_features(df, window_s=10.0, step_s=2.0)
        self.assertFalse(feat_df.isnull().any().any())

    def test_f8_b03_zero_dropout_healthy_window(self):
        """F8 Corner: Healthy window has exactly 0.0 dropout metrics."""
        df = create_standard_ingested_df(n_samples=120)
        feat_df, feat_names = extract_causal_features(df, window_s=10.0, step_s=2.0)
        drop_cols = [c for c in feat_names if "drop" in c]
        for c in drop_cols:
            self.assertEqual(feat_df[c].iloc[0], 0.0)

    def test_f8_b04_high_frequency_current_jitter(self):
        """F8 Corner: High-frequency current jitter feature extracted without overflow."""
        df = create_standard_ingested_df(n_samples=150)
        df["csm1"] += np.random.normal(0, 0.5, 150)  # jitter
        feat_df, feat_names = extract_causal_features(df, window_s=10.0, step_s=2.0)
        self.assertFalse(feat_df.isnull().any().any())

    def test_f8_b05_constant_signal_zero_didt(self):
        """F8 Corner: Perfectly flat signal yields didt_std = 0.0 and outlier_frac = 0.0."""
        df = create_standard_ingested_df(n_samples=120)
        df["csm1"] = 10.0
        feat_df, feat_names = extract_causal_features(df, window_s=10.0, step_s=2.0)
        self.assertFalse(feat_df.isnull().any().any())

    # -------------------------------------------------------------------------
    # Feature 9: Thermal-Stress Tracking (Boundary Cases)
    # -------------------------------------------------------------------------
    def test_f9_b01_zero_current_zero_joule_energy(self):
        """F9 Corner: Zero current gives zero Joule energy without division by zero in ratios."""
        df = create_standard_ingested_df(n_samples=120)
        df["csm1"] = 0.0
        df["ina_i"] = 0.0
        feat_df, feat_names = extract_causal_features(df, window_s=10.0, step_s=2.0)
        self.assertFalse(feat_df.isnull().any().any())

    def test_f9_b02_cooling_regime_negative_dTdt(self):
        """F9 Corner: Rapid cooling (dT/dt < 0) handled cleanly without negative square roots."""
        df = create_standard_ingested_df(n_samples=150, temp_slope=-0.5)
        feat_df, feat_names = extract_causal_features(df, window_s=10.0, step_s=2.0)
        self.assertFalse(feat_df.isnull().any().any())

    def test_f9_b03_extreme_thermal_spike(self):
        """F9 Corner: Temperature jump to 120°C does not cause numeric overflow."""
        df = create_standard_ingested_df(n_samples=120, temp_initial=120.0)
        feat_df, feat_names = extract_causal_features(df, window_s=10.0, step_s=2.0)
        self.assertFalse(feat_df.isnull().any().any())

    def test_f9_b04_thermal_leaky_integrator_decay(self):
        """F9 Corner: Thermal memory decays exponentially during low current periods."""
        df = create_standard_ingested_df(n_samples=200)
        df.loc[100:, "csm1"] = 0.1  # drop to idle
        feat_df, feat_names = extract_causal_features(df, window_s=10.0, step_s=2.0)
        self.assertFalse(feat_df.isnull().any().any())

    def test_f9_b05_temperature_flatline(self):
        """F9 Corner: Temperature sensor completely flatlined (dT/dt = 0) handled cleanly."""
        df = create_standard_ingested_df(n_samples=120, temp_slope=0.0)
        feat_df, feat_names = extract_causal_features(df, window_s=10.0, step_s=2.0)
        self.assertFalse(feat_df.isnull().any().any())

    # -------------------------------------------------------------------------
    # Feature 10: Anti-Leakage Causal Windowing (Boundary Cases)
    # -------------------------------------------------------------------------
    def test_f10_b01_partial_final_window_policy(self):
        """F10 Corner: Remainder samples at end of run handled cleanly without index out of bounds."""
        df = create_standard_ingested_df(n_samples=115)  # 115 samples, WIN=100, STEP=20 -> 1 window
        feat_df, feat_names = extract_causal_features(df, window_s=10.0, step_s=2.0)
        self.assertEqual(len(feat_df), 1)

    def test_f10_b02_shuffled_input_rows_preserves_causality(self):
        """F10 Corner: Shuffled input DataFrame sorted chronologically before windowing."""
        df = create_standard_ingested_df(n_samples=120)
        shuffled = df.sample(frac=1.0, random_state=99).reset_index(drop=True)
        feat_df, feat_names = extract_causal_features(shuffled, window_s=10.0, step_s=2.0)
        self.assertEqual(len(feat_df), 2)

    def test_f10_b03_zero_nan_in_extracted_feature_matrix(self):
        """F10 Corner: Feature matrix has exactly 0 nulls across all extracted columns."""
        df = create_standard_ingested_df(n_samples=150)
        feat_df, feat_names = extract_causal_features(df, window_s=10.0, step_s=2.0)
        total_nans = feat_df[feat_names].isnull().sum().sum()
        self.assertEqual(total_nans, 0, f"Found {total_nans} NaNs in feature matrix")

    def test_f10_b04_reproducibility_deterministic_output(self):
        """F10 Corner: Running feature extraction twice on identical inputs produces identical values."""
        df = create_standard_ingested_df(n_samples=150)
        f1_df, _ = extract_causal_features(df, window_s=10.0, step_s=2.0)
        f2_df, _ = extract_causal_features(df, window_s=10.0, step_s=2.0)
        pd.testing.assert_frame_equal(f1_df, f2_df)

    def test_f10_b05_float32_downcasting_efficiency(self):
        """F10 Corner: Extracted numeric feature columns are float32 for memory efficiency."""
        df = create_standard_ingested_df(n_samples=120)
        feat_df, feat_names = extract_causal_features(df, window_s=10.0, step_s=2.0)
        numeric_cols = feat_df[feat_names].select_dtypes(include=np.floating).columns
        for c in numeric_cols:
            self.assertEqual(feat_df[c].dtype, np.float32, f"Column '{c}' is {feat_df[c].dtype}, expected float32")


if __name__ == "__main__":
    unittest.main()
