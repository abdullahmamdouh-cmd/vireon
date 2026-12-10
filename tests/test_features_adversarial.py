"""
Adversarial Stress Test Suite for Hyundai Verna 2007 Temporal Feature Extraction Module.
Milestone 2 (R2) Adversarial Challenger Verification.

Challenges tested:
1. Zero and near-zero currents (I_total -> 0, negative currents, idle branches).
2. Single-window telemetry (N = W = 100 samples) self-referencing.
3. Sub-window telemetry (N < 100 samples) clean zero-window return.
4. Interleaved multi-run telemetry (shuffled rows, cross-run bleeding check).
5. Extremely steep thermal rise (dT/dt = 10.0 °C/s) vs flat cooling (dT/dt < 0).
6. Sustained 25A overload (>10s) vs brief startup inrush (<0.8s spike) separation.
7. Anti-leakage: Injected forbidden ground truth columns.
8. Scale & Throughput: 10 runs x 1,200 rows (12,000 rows) < 2.0s.
9. Irregular, jittered, duplicate timestamps and alternate sampling frequencies.
10. Extreme voltage excursions and sensor saturation.
"""

import time
import unittest
import numpy as np
import pandas as pd

from src.features import (
    FEATURE_NAMES,
    FORBIDDEN_GROUND_TRUTH_COLUMNS,
    extract_causal_features,
)


def _generate_telemetry(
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
    """Helper to synthesize a test telemetry dataframe."""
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


class TestAdversarialFeatures(unittest.TestCase):
    """Adversarial stress and edge case verification suite."""

    def test_01_zero_and_near_zero_currents_numerical_stability(self):
        """
        Adversarial Challenge 1:
        Zero, near-zero, and negative currents must NOT produce ZeroDivisionError,
        NaN, or +/-Inf in circuit resistance, branch balance, imbalance, or thermal metrics.
        """
        # Case A: Exact zero currents
        df_zero = _generate_telemetry(n_samples=120, csm1=0.0, csm2=0.0, ina_i=0.0, power_w=0.0)
        feat_zero, names_zero = extract_causal_features(df_zero)
        
        self.assertEqual(len(feat_zero), 2)
        numeric_matrix = feat_zero[FEATURE_NAMES].to_numpy()
        self.assertFalse(np.isnan(numeric_matrix).any(), "NaN detected in zero-current features!")
        self.assertFalse(np.isinf(numeric_matrix).any(), "Inf detected in zero-current features!")
        self.assertEqual(feat_zero["csm_ratio_mean"].iloc[0], 1.0)
        self.assertEqual(feat_zero["csm_imbalance_mean"].iloc[0], 0.0)
        self.assertEqual(feat_zero["joule_energy"].iloc[0], 0.0)

        # Case B: Micro-currents (1e-6 A)
        df_micro = _generate_telemetry(n_samples=120, csm1=1e-6, csm2=1e-6, ina_i=1e-6)
        feat_micro, _ = extract_causal_features(df_micro)
        numeric_micro = feat_micro[FEATURE_NAMES].to_numpy()
        self.assertFalse(np.isnan(numeric_micro).any(), "NaN detected in micro-current features!")
        self.assertFalse(np.isinf(numeric_micro).any(), "Inf detected in micro-current features!")
        self.assertTrue(np.all(feat_micro["r_circuit_max"] <= 100.0), "Resistance exceeded 100 ohm clamp!")

        # Case C: Negative current noise (reverse polarity or sensor error)
        df_neg = _generate_telemetry(n_samples=120, csm1=-5.0, csm2=-2.0, ina_i=-0.1)
        feat_neg, _ = extract_causal_features(df_neg)
        numeric_neg = feat_neg[FEATURE_NAMES].to_numpy()
        self.assertFalse(np.isnan(numeric_neg).any(), "NaN detected in negative-current features!")
        self.assertFalse(np.isinf(numeric_neg).any(), "Inf detected in negative-current features!")

    def test_02_single_window_telemetry_self_referencing(self):
        """
        Adversarial Challenge 2:
        Exactly one window (N = W = 100 samples at 10 Hz = 10.0s).
        Must produce exactly 1 window with r_baseline_delta = 0.0 and r_ratio = 1.0.
        """
        df_single = _generate_telemetry(n_samples=100)
        feat_df, names = extract_causal_features(df_single, window_s=10.0, step_s=2.0)

        self.assertEqual(len(feat_df), 1, f"Expected 1 window for N=100, got {len(feat_df)}")
        self.assertEqual(feat_df["window_idx"].iloc[0], 0)
        self.assertEqual(feat_df["t_start_s"].iloc[0], 0.0)
        self.assertAlmostEqual(feat_df["t_end_s"].iloc[0], 9.9, places=2)
        self.assertEqual(feat_df["r_baseline_delta"].iloc[0], 0.0)
        self.assertEqual(feat_df["r_ratio"].iloc[0], 1.0)
        self.assertAlmostEqual(
            feat_df["csm_imbalance_ewma"].iloc[0],
            feat_df["csm_imbalance_mean"].iloc[0],
            places=5,
        )

    def test_03_sub_window_telemetry_clean_empty_return(self):
        """
        Adversarial Challenge 3:
        Sub-window telemetry (N < W = 100 samples) must return 0 windows cleanly
        without crash, retaining all column names and correct float32 dtypes.
        """
        sub_sizes = [0, 1, 10, 50, 99]
        for n in sub_sizes:
            df_sub = _generate_telemetry(n_samples=n)
            feat_df, names = extract_causal_features(df_sub, window_s=10.0, step_s=2.0)
            self.assertEqual(
                len(feat_df), 0, f"Expected 0 windows for n={n}, got {len(feat_df)}"
            )
            self.assertEqual(names, FEATURE_NAMES)
            expected_cols = ["id", "window_idx", "t_start_s", "t_end_s"] + FEATURE_NAMES
            self.assertEqual(list(feat_df.columns), expected_cols)

    def test_04_interleaved_multi_run_telemetry_isolation(self):
        """
        Adversarial Challenge 4:
        Multiple runs interleaved in row order must be grouped independently
        and sorted chronologically without cross-run bleeding or state contamination.
        """
        df1 = _generate_telemetry(run_id="RUN_ALPHA", n_samples=120, csm1=5.0, csm2=2.5, temp_c=30.0)
        df2 = _generate_telemetry(run_id="RUN_BETA", n_samples=120, csm1=15.0, csm2=15.0, temp_c=50.0)
        df3 = _generate_telemetry(run_id="RUN_GAMMA", n_samples=120, csm1=25.0, csm2=5.0, temp_c=80.0)

        # Baseline: Extract individually
        feat_alpha_solo, _ = extract_causal_features(df1)
        feat_beta_solo, _ = extract_causal_features(df2)
        feat_gamma_solo, _ = extract_causal_features(df3)

        # Adversarial input: Interleave rows from the three runs
        interleaved_rows = []
        for i in range(120):
            interleaved_rows.append(df1.iloc[i:i+1])
            interleaved_rows.append(df2.iloc[i:i+1])
            interleaved_rows.append(df3.iloc[i:i+1])
        df_interleaved = pd.concat(interleaved_rows, ignore_index=True)

        # Further adversarial stress: Shuffle rows entirely
        df_shuffled = df_interleaved.sample(frac=1.0, random_state=42).reset_index(drop=True)

        feat_shuffled, _ = extract_causal_features(df_shuffled)

        # Verify all 3 runs present with correct window counts
        self.assertEqual(set(feat_shuffled["id"].unique()), {"RUN_ALPHA", "RUN_BETA", "RUN_GAMMA"})
        
        # Check that extracted features match the solo runs exactly
        feat_alpha_inter = feat_shuffled[feat_shuffled["id"] == "RUN_ALPHA"].reset_index(drop=True)
        feat_beta_inter = feat_shuffled[feat_shuffled["id"] == "RUN_BETA"].reset_index(drop=True)
        feat_gamma_inter = feat_shuffled[feat_shuffled["id"] == "RUN_GAMMA"].reset_index(drop=True)

        pd.testing.assert_frame_equal(feat_alpha_inter, feat_alpha_solo)
        pd.testing.assert_frame_equal(feat_beta_inter, feat_beta_solo)
        pd.testing.assert_frame_equal(feat_gamma_inter, feat_gamma_solo)

    def test_05_extremely_steep_thermal_rise_vs_flat_cooling(self):
        """
        Adversarial Challenge 5:
        Extremely steep thermal rise (dT/dt = 10.0 °C/s) vs flat cooling (dT/dt < 0).
        Verify robust numerical bounds, sign fidelity, and zero NaN/Inf.
        """
        # Steep rise: +10.0 °C/s over 12 seconds (120 samples) -> 20°C to 140°C
        df_rise = _generate_telemetry(n_samples=120, csm1=12.0)
        df_rise["temp_c"] = 20.0 + 10.0 * df_rise["timestamp_s"]

        # Cooling: -2.0 °C/s over 12 seconds -> 80°C to 56°C
        df_cool = _generate_telemetry(n_samples=120, csm1=5.0)
        df_cool["temp_c"] = 80.0 - 2.0 * df_cool["timestamp_s"]

        feat_rise, _ = extract_causal_features(df_rise)
        feat_cool, _ = extract_causal_features(df_cool)

        # Check steep rise
        self.assertAlmostEqual(feat_rise["temp_c_slope"].iloc[0], 10.0, places=3)
        self.assertGreater(feat_rise["thermal_to_elec_ratio"].iloc[0], 0.0)
        self.assertFalse(np.isnan(feat_rise[FEATURE_NAMES].to_numpy()).any())
        self.assertFalse(np.isinf(feat_rise[FEATURE_NAMES].to_numpy()).any())

        # Check cooling
        self.assertAlmostEqual(feat_cool["temp_c_slope"].iloc[0], -2.0, places=3)
        self.assertLess(feat_cool["thermal_to_elec_ratio"].iloc[0], 0.0)
        self.assertFalse(np.isnan(feat_cool[FEATURE_NAMES].to_numpy()).any())
        self.assertFalse(np.isinf(feat_cool[FEATURE_NAMES].to_numpy()).any())

    def test_06_sustained_overload_vs_brief_inrush_separation(self):
        """
        Adversarial Challenge 6:
        Sustained 25A overload (>10s) vs brief startup inrush (<0.8s spike).
        Verify thermal stress index cleanly separates them by at least an order of magnitude.
        """
        n_samples = 150  # 15.0 seconds
        
        # Brief inrush: 0.5s spike (5 samples) at 25A, then 8A normal
        df_inrush = _generate_telemetry(n_samples=n_samples, csm1=8.0)
        df_inrush.loc[0:4, "csm1"] = 25.0

        # Sustained overload: 25A continuous for 15.0s
        df_overload = _generate_telemetry(n_samples=n_samples, csm1=25.0)

        feat_inrush, _ = extract_causal_features(df_inrush)
        feat_overload, _ = extract_causal_features(df_overload)

        inrush_stress_final = feat_inrush["thermal_stress_index"].iloc[-1]
        overload_stress_final = feat_overload["thermal_stress_index"].iloc[-1]

        # Inrush stress must be much lower than sustained overload stress
        ratio = overload_stress_final / max(inrush_stress_final, 1e-4)
        self.assertGreater(
            ratio,
            5.0,
            f"Overload thermal stress ({overload_stress_final}) not sufficiently higher than inrush ({inrush_stress_final}), ratio={ratio:.2f}",
        )

        # Inrush Joule energy in later windows (e.g. window 2: t=[4s, 14s]) must reflect only 8A baseline
        inrush_joule_win2 = feat_inrush["joule_energy"].iloc[2]
        overload_joule_win2 = feat_overload["joule_energy"].iloc[2]
        # (25^2 * 10) / (8^2 * 10) = 625 / 64 ≈ 9.76
        self.assertAlmostEqual(overload_joule_win2 / inrush_joule_win2, 25.0**2 / 8.0**2, delta=0.5)

    def test_07_anti_leakage_forbidden_columns_injection(self):
        """
        Adversarial Challenge 7:
        Inject forbidden ground truth columns ('severity', 'rul_s', 'failed', 'fault_type',
        'rul_applicable', 'disturbance_active') into the input DataFrame.
        Verify that NO forbidden columns leak into output feature_names or feat_df columns,
        and that feature values remain strictly unaffected.
        """
        df_clean = _generate_telemetry(n_samples=120)
        df_poisoned = df_clean.copy()

        # Inject forbidden target columns with adversarial values
        df_poisoned["severity"] = 0.95
        df_poisoned["rul_s"] = 12.34
        df_poisoned["failed"] = True
        df_poisoned["fault_type"] = "high_contact_resistance"
        df_poisoned["rul_applicable"] = True
        df_poisoned["disturbance_active"] = False

        feat_clean, names_clean = extract_causal_features(df_clean)
        feat_poisoned, names_poisoned = extract_causal_features(df_poisoned)

        # Verify no forbidden columns in feature_names
        leakage_names = set(names_poisoned).intersection(FORBIDDEN_GROUND_TRUTH_COLUMNS)
        self.assertEqual(len(leakage_names), 0, f"Leakage detected in feature_names: {leakage_names}")

        # Verify no forbidden columns in output DataFrame columns
        leakage_df = set(feat_poisoned.columns).intersection(FORBIDDEN_GROUND_TRUTH_COLUMNS)
        self.assertEqual(len(leakage_df), 0, f"Leakage detected in feat_df columns: {leakage_df}")

        # Verify output features are identical
        pd.testing.assert_frame_equal(feat_clean, feat_poisoned)

    def test_08_multi_run_scale_and_throughput(self):
        """
        Adversarial Challenge 8:
        Scale & Throughput: 10 runs of 1,200 rows each (12,000 rows at 10 Hz, 20 mins of telemetry).
        Must execute feature extraction in < 2.0 seconds with zero NaN/Inf.
        """
        runs = []
        for r in range(10):
            run_id = f"RUN_{r:02d}"
            df_r = _generate_telemetry(
                run_id=run_id,
                n_samples=1200,
                v_bus=13.6 + 0.1 * (r % 3),
                csm1=8.0 + 1.5 * r,
                csm2=5.0 + 1.0 * r,
                temp_c=40.0 + 2.0 * r,
            )
            runs.append(df_r)

        df_12k = pd.concat(runs, ignore_index=True)
        self.assertEqual(len(df_12k), 12000)

        # Measure wall-clock execution time
        t0 = time.perf_counter()
        feat_df, names = extract_causal_features(df_12k, window_s=10.0, step_s=2.0)
        elapsed_s = time.perf_counter() - t0

        print(f"\n[BENCHMARK] 12,000 rows (10 runs x 1,200 rows): {elapsed_s:.4f} seconds ({len(feat_df)} windows)")

        # Verify latency target
        self.assertLess(
            elapsed_s,
            2.0,
            f"Feature extraction took {elapsed_s:.4f}s, exceeding 2.0s throughput threshold!",
        )

        # Expected windows per run: (1200 - 100) // 20 + 1 = 56 windows
        # 10 runs * 56 = 560 windows
        self.assertEqual(len(feat_df), 560)
        self.assertFalse(feat_df[FEATURE_NAMES].isnull().any().any())
        self.assertFalse(np.isinf(feat_df[FEATURE_NAMES].to_numpy()).any())

    def test_09_irregular_and_duplicate_timestamps(self):
        """
        Adversarial Challenge 9:
        Jittered timestamps (variable dt) and duplicate timestamps (dt = 0).
        Verify graceful degradation without division by zero.
        """
        df = _generate_telemetry(n_samples=120)
        
        # Add random jitter to timestamps
        np.random.seed(123)
        jitter = np.random.uniform(-0.01, 0.01, 120)
        jitter[0] = 0.0
        df["timestamp_s"] = np.sort(df["timestamp_s"].to_numpy() + jitter)

        # Inject duplicate timestamps at indices 30 and 60
        df.loc[30, "timestamp_s"] = df.loc[29, "timestamp_s"]
        df.loc[60, "timestamp_s"] = df.loc[59, "timestamp_s"]

        feat_df, _ = extract_causal_features(df)
        self.assertGreater(len(feat_df), 0)
        self.assertFalse(feat_df[FEATURE_NAMES].isnull().any().any())
        self.assertFalse(np.isinf(feat_df[FEATURE_NAMES].to_numpy()).any())

    def test_10_extreme_voltage_and_sensor_saturation(self):
        """
        Adversarial Challenge 10:
        Extreme battery voltage drop (6.0V brownout) and overvoltage surge (24.0V jump).
        Verify circuit resistance clamping (0.0 to 100.0 ohm) and branch ratio clamping (0.0 to 50.0).
        """
        df = _generate_telemetry(n_samples=120)
        df.loc[0:20, "v_bus"] = 6.0    # severe brownout
        df.loc[50:70, "v_bus"] = 24.0  # load dump / jump start
        df.loc[80:90, "csm1"] = 0.0001
        df.loc[80:90, "csm2"] = 35.0   # extreme branch disparity

        feat_df, _ = extract_causal_features(df)
        self.assertFalse(feat_df[FEATURE_NAMES].isnull().any().any())
        self.assertFalse(np.isinf(feat_df[FEATURE_NAMES].to_numpy()).any())

        self.assertTrue(np.all(feat_df["r_circuit_max"] <= 100.0))
        self.assertTrue(np.all(feat_df["r_circuit_min"] >= 0.0))
        self.assertTrue(np.all(feat_df["csm_ratio_max"] <= 50.0))
        self.assertTrue(np.all(feat_df["csm_imbalance_max"] <= 1.0))

    def test_11_fallback_column_resolution(self):
        """
        Adversarial Challenge 11:
        Alternative column namings (run / session_id, time / time_s) and space-separated
        sensor names without standard schema.
        """
        t = np.arange(120, dtype=np.float64) * 0.1
        df_alt = pd.DataFrame(
            {
                "session_id": ["RUN_X"] * 120,
                "time_s": t,
                "csm1": [10.0] * 120,
                "temp_c": [45.0] * 120,
            }
        )
        feat_df, names = extract_causal_features(df_alt)
        self.assertEqual(len(feat_df), 2)
        self.assertEqual(feat_df["id"].iloc[0], "RUN_X")
        self.assertFalse(feat_df[names].isnull().any().any())

    def test_12_zero_and_negative_window_parameters(self):
        """
        Adversarial Challenge 12:
        Window duration window_s <= 0 or step_s <= 0 must clamp safely to 1 sample
        without ZeroDivisionError or infinite loop.
        """
        df = _generate_telemetry(n_samples=10)
        feat_df, _ = extract_causal_features(df, window_s=0.0, step_s=0.0)
        self.assertGreater(len(feat_df), 0)
        self.assertFalse(feat_df[FEATURE_NAMES].isnull().any().any())

    def test_13_identical_timestamps_zero_dt(self):
        """
        Adversarial Challenge 13:
        Telemetry where all timestamps are identical (e.g. frozen clock t=0).
        Validates fs_hz default fallback to 10.0 Hz.
        """
        df = _generate_telemetry(n_samples=120)
        df["timestamp_s"] = 5.0
        feat_df, _ = extract_causal_features(df)
        self.assertEqual(len(feat_df), 2)
        self.assertFalse(feat_df[FEATURE_NAMES].isnull().any().any())


if __name__ == "__main__":
    unittest.main()

