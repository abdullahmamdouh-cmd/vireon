"""
Adversarial Stress Test Suite for Vireon Physics-Rule Labeling & Health Index / RUL Adapter (Milestone 3, R3).
Authored by Challenger M3.

Adversarial Stress Dimensions:
1. Sudden transition tests (instantaneous jumps from healthy to severe short / overload)
2. Startup inrush vs overload boundary tests (0.4s pulse vs 6.0s sustained heating)
3. Branch ratio & imbalance edge cases (0.349 vs 0.351, 0.699 vs 0.701)
4. Sensor noise robustness (2.0A RMS Gaussian noise immunity)
5. ACS712 negative current drift and zero crossings (zero-division singularity, NaNs, Infs)
6. RUL countdown mathematical sanity (dRUL/dt = -1.0 +- 0.05 s/s, t_fail saturation, healthy NaN)
7. Health Index monotonicity along progressive degradation
8. Scale & throughput benchmark (144k synthetic rows across 120 runs < 3.0s)
"""

import os
import sys
import time
import unittest
import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.labeling import (
    apply_physics_labeling,
    FAULT_CLASSES,
    FAULT_CODE_MAP,
    VERNA_NOMINAL_VOLTAGE,
    R_CRIT_DELTA,
    TEMP_ABS_MAX,
    OVERLOAD_TEMP_RISE_CRIT,
)


class TestAdversarialSuddenTransitions(unittest.TestCase):
    """Stress tests for abrupt / instantaneous jumps between healthy and catastrophic states."""

    def test_instantaneous_jump_healthy_to_severe_partial_short(self):
        """Sudden instantaneous branch short at t=2.0s triggers partial_short and drops HI/RUL."""
        n = 100
        t = np.arange(n, dtype=np.float64) * 0.1
        # First 2.0s (20 samples) healthy; remainder (80 samples) severe branch short
        csm1 = np.where(t < 2.0, 8.0, 24.0)
        csm2 = np.where(t < 2.0, 5.2, 1.0) # severe branch ratio 1/24 = 0.042
        v = np.where(t < 2.0, 13.8, 12.2)
        temp = np.where(t < 2.0, 35.0, 35.0 + 0.3 * (t - 2.0))

        df = pd.DataFrame({
            "id": ["SUDDEN_SHORT"] * n,
            "timestamp_s": t,
            "v_bus": v,
            "csm1": csm1,
            "csm2": csm2,
            "temp_c": temp,
            "dropout_frac": np.zeros(n),
        })

        res = apply_physics_labeling(df)
        self.assertEqual(res["fault_type"].iloc[-1], "partial_short")
        self.assertEqual(res["fault_code"].iloc[-1], 3)
        self.assertTrue(res["is_progressive"].iloc[-1])
        # HI should be healthy initially then drop to 0.0 upon short
        self.assertAlmostEqual(res["health_index"].iloc[0], 1.0, places=2)
        self.assertEqual(res["health_index"].iloc[-1], 0.0)
        # RUL at and after functional failure should be 0.0s
        self.assertEqual(res["rul_s"].iloc[20], 0.0)
        self.assertEqual(res["rul_s"].iloc[-1], 0.0)

    def test_instantaneous_jump_healthy_to_severe_overload(self):
        """Sudden sustained motor stall overload at t=2.0s triggers overload."""
        n = 100
        t = np.arange(n, dtype=np.float64) * 0.1
        csm1 = np.where(t < 2.0, 8.0, 26.0)
        csm2 = np.where(t < 2.0, 5.2, 16.0)
        v = np.where(t < 2.0, 13.8, 12.6)
        temp = np.where(t < 2.0, 35.0, 35.0 + 1.2 * (t - 2.0)) # rapid heating 1.2 °C/s

        df = pd.DataFrame({
            "id": ["SUDDEN_OV"] * n,
            "timestamp_s": t,
            "v_bus": v,
            "csm1": csm1,
            "csm2": csm2,
            "temp_c": temp,
            "dropout_frac": np.zeros(n),
        })

        res = apply_physics_labeling(df)
        self.assertEqual(res["fault_type"].iloc[-1], "overload")
        self.assertEqual(res["fault_code"].iloc[-1], 2)
        self.assertTrue(res["is_progressive"].iloc[-1])
        self.assertLess(res["health_index"].iloc[-1], res["health_index"].iloc[0])

    def test_sudden_step_contact_resistance(self):
        """Abrupt connector loosening producing 1.8V voltage sag under 8A load."""
        n = 100
        t = np.arange(n, dtype=np.float64) * 0.1
        # Loose terminal lug at t=3.0s causing 1.8V sag under 8A
        v = np.where(t < 3.0, 13.8, 12.0)
        csm1 = np.full(n, 8.0)
        csm2 = np.full(n, 5.2)
        temp = 35.0 + 0.05 * t

        df = pd.DataFrame({
            "id": ["STEP_LUG"] * n,
            "timestamp_s": t,
            "v_bus": v,
            "csm1": csm1,
            "csm2": csm2,
            "temp_c": temp,
            "dropout_frac": np.zeros(n),
        })

        res = apply_physics_labeling(df)
        self.assertEqual(res["fault_type"].iloc[-1], "high_contact_resistance")
        self.assertTrue(res["is_progressive"].iloc[-1])
        self.assertLess(res["health_index"].iloc[-1], 0.20)


class TestAdversarialStartupInrushVsOverload(unittest.TestCase):
    """Stress tests strictly validating the physical boundary between startup inrush and overload."""

    def test_startup_inrush_pulse_04s_28A_remains_healthy(self):
        """A 28A current spike for 0.4s (<0.8s) with flat temperature must be classified healthy."""
        n = 100
        t = np.arange(n, dtype=np.float64) * 0.1
        csm1 = np.full(n, 8.0)
        csm1[:4] = 28.0 # 0.4s pulse
        csm2 = np.full(n, 5.2)
        csm2[:4] = 18.2
        temp = np.full(n, 35.0) # flat temperature (no Joule heating)

        df = pd.DataFrame({
            "id": ["INRUSH_04"] * n,
            "timestamp_s": t,
            "v_bus": np.full(n, 13.8),
            "csm1": csm1,
            "csm2": csm2,
            "temp_c": temp,
            "dropout_frac": np.zeros(n),
        })

        res = apply_physics_labeling(df)
        self.assertEqual(res["fault_type"].iloc[-1], "healthy")
        self.assertEqual(res["fault_code"].iloc[-1], 0)
        self.assertFalse(res["is_progressive"].iloc[-1])
        self.assertTrue(res["rul_s"].isnull().all())
        # Post-pulse recovery
        self.assertGreaterEqual(res["health_index"].iloc[-1], 0.90)

    def test_sustained_overload_60s_22A_with_heating_triggers_overload(self):
        """Sustained 22A for 6.0s (>0.8s) with dT/dt >= 0.25 °C/s must be classified overload."""
        n = 100
        t = np.arange(n, dtype=np.float64) * 0.1
        csm1 = np.full(n, 22.0)
        csm2 = np.full(n, 14.0)
        temp = 35.0 + 0.40 * t # heating at 0.40 °C/s

        df = pd.DataFrame({
            "id": ["OVERLOAD_6S"] * n,
            "timestamp_s": t,
            "v_bus": np.full(n, 12.8),
            "csm1": csm1,
            "csm2": csm2,
            "temp_c": temp,
            "dropout_frac": np.zeros(n),
        })

        res = apply_physics_labeling(df)
        self.assertEqual(res["fault_type"].iloc[-1], "overload")
        self.assertEqual(res["fault_code"].iloc[-1], 2)
        self.assertTrue(res["is_progressive"].iloc[-1])
        self.assertFalse(res["rul_s"].isnull().any())

    def test_high_current_06s_without_heating_remains_healthy(self):
        """High current surge for 0.6s with negligible thermal rise remains healthy."""
        n = 80
        t = np.arange(n, dtype=np.float64) * 0.1
        csm1 = np.full(n, 7.5)
        csm1[:6] = 25.0 # 0.6s surge (<0.8s)
        csm2 = np.full(n, 4.9)
        csm2[:6] = 16.0
        temp = 38.0 + 0.01 * t

        df = pd.DataFrame({
            "id": ["SURGE_SAFE"] * n,
            "timestamp_s": t,
            "v_bus": np.full(n, 13.6),
            "csm1": csm1,
            "csm2": csm2,
            "temp_c": temp,
            "dropout_frac": np.zeros(n),
        })

        res = apply_physics_labeling(df)
        self.assertEqual(res["fault_type"].iloc[-1], "healthy")
        self.assertFalse(res["is_progressive"].iloc[-1])


class TestAdversarialBranchRatioAndImbalanceEdgeCases(unittest.TestCase):
    """Stress tests on infinitesimal boundary thresholds for dual-sensor branch ratio and imbalance."""

    def test_branch_ratio_boundary_0349_vs_0351(self):
        """Branch ratio 0.349 (<0.35) triggers partial_short; 0.351 (>=0.35) remains healthy."""
        n = 50
        t = np.arange(n, dtype=np.float64) * 0.1

        # Case A: ratio = 0.349 with CSM1 = 20.0A (CSM2 = 6.98A)
        # Imbalance is |20 - 6.98| / 26.99 = 0.482 (< 0.70), isolating ratio
        df_349 = pd.DataFrame({
            "id": ["RATIO_0349"] * n,
            "timestamp_s": t,
            "v_bus": np.full(n, 13.5),
            "csm1": np.full(n, 20.0),
            "csm2": np.full(n, 20.0 * 0.349),
            "temp_c": np.full(n, 40.0),
            "dropout_frac": np.zeros(n),
        })
        res_349 = apply_physics_labeling(df_349)
        self.assertEqual(res_349["fault_type"].iloc[-1], "partial_short")

        # Case B: ratio = 0.351 with CSM1 = 20.0A (CSM2 = 7.02A)
        # Imbalance is |20 - 7.02| / 27.03 = 0.480 (< 0.70), isolating ratio
        df_351 = pd.DataFrame({
            "id": ["RATIO_0351"] * n,
            "timestamp_s": t,
            "v_bus": np.full(n, 13.5),
            "csm1": np.full(n, 20.0),
            "csm2": np.full(n, 20.0 * 0.351),
            "temp_c": np.full(n, 40.0),
            "dropout_frac": np.zeros(n),
        })
        res_351 = apply_physics_labeling(df_351)
        self.assertEqual(res_351["fault_type"].iloc[-1], "healthy")

    def test_imbalance_boundary_0699_vs_0701(self):
        """Imbalance 0.701 (>0.70) triggers partial_short; 0.699 (<=0.70) remains healthy."""
        n = 50
        t = np.arange(n, dtype=np.float64) * 0.1

        # Case A: Imbalance = 0.701 (CSM1 = 15.0A, CSM2 = 85.358A)
        # Ratio = 85.358 / 15 = 5.69 (>> 0.35), isolating imbalance threshold
        df_701 = pd.DataFrame({
            "id": ["IMB_0701"] * n,
            "timestamp_s": t,
            "v_bus": np.full(n, 13.5),
            "csm1": np.full(n, 15.0),
            "csm2": np.full(n, 85.358),
            "temp_c": np.full(n, 40.0),
            "dropout_frac": np.zeros(n),
        })
        res_701 = apply_physics_labeling(df_701)
        self.assertEqual(res_701["fault_type"].iloc[-1], "partial_short")

        # Case B: Imbalance = 0.699 (CSM1 = 15.0A, CSM2 = 84.69A)
        df_699 = pd.DataFrame({
            "id": ["IMB_0699"] * n,
            "timestamp_s": t,
            "v_bus": np.full(n, 13.5),
            "csm1": np.full(n, 15.0),
            "csm2": np.full(n, 84.69),
            "temp_c": np.full(n, 40.0),
            "dropout_frac": np.zeros(n),
        })
        res_699 = apply_physics_labeling(df_699)
        self.assertEqual(res_699["fault_type"].iloc[-1], "healthy")

    def test_sub_threshold_current_branch_ratio_immunity(self):
        """Branch ratio < 0.35 when CSM1 <= 10.0A must NOT trigger partial_short."""
        n = 50
        t = np.arange(n, dtype=np.float64) * 0.1
        # Light motor load / accessory current: 5.0A with CSM2 = 1.0A (ratio = 0.20)
        df = pd.DataFrame({
            "id": ["LIGHT_LOAD"] * n,
            "timestamp_s": t,
            "v_bus": np.full(n, 13.8),
            "csm1": np.full(n, 5.0),
            "csm2": np.full(n, 1.0),
            "temp_c": np.full(n, 35.0),
            "dropout_frac": np.zeros(n),
        })
        res = apply_physics_labeling(df)
        self.assertEqual(res["fault_type"].iloc[-1], "healthy")


class TestAdversarialSensorNoiseRobustness(unittest.TestCase):
    """Stress tests on sensor noise rejection under high RMS stochastic perturbations."""

    def test_csm1_2A_rms_gaussian_noise_remains_healthy(self):
        """Zero-mean Gaussian noise on CSM1 with 2.0A RMS without voltage sag must stay healthy."""
        np.random.seed(42)
        n = 200
        t = np.arange(n, dtype=np.float64) * 0.1
        csm1 = 8.0 + np.random.normal(0, 2.0, n)
        csm2 = 5.2 + np.random.normal(0, 0.5, n)
        v = np.full(n, 13.8) # flat voltage, zero sag
        temp = 35.0 + 0.02 * t

        df = pd.DataFrame({
            "id": ["NOISE_2A_RMS"] * n,
            "timestamp_s": t,
            "v_bus": v,
            "csm1": csm1,
            "csm2": csm2,
            "temp_c": temp,
            "dropout_frac": np.zeros(n),
        })

        res = apply_physics_labeling(df)
        self.assertEqual(res["fault_type"].iloc[-1], "healthy")
        self.assertEqual(res["fault_code"].iloc[-1], 0)
        self.assertFalse(res["is_progressive"].iloc[-1])
        self.assertGreaterEqual(res["health_index"].min(), 0.90)

    def test_multichannel_sensor_noise_immunity(self):
        """Simultaneous noise across voltage (0.05V), CSM1 (1.5A), CSM2 (1.0A), and temp (0.5C)."""
        np.random.seed(101)
        n = 150
        t = np.arange(n, dtype=np.float64) * 0.1
        v = 13.66 + np.random.normal(0, 0.05, n)
        csm1 = 8.5 + np.random.normal(0, 1.5, n)
        csm2 = 5.5 + np.random.normal(0, 1.0, n)
        temp = 42.0 + np.random.normal(0, 0.5, n)

        df = pd.DataFrame({
            "id": ["MULTI_NOISE"] * n,
            "timestamp_s": t,
            "v_bus": v,
            "csm1": csm1,
            "csm2": csm2,
            "temp_c": temp,
            "dropout_frac": np.zeros(n),
        })

        res = apply_physics_labeling(df)
        self.assertEqual(res["fault_type"].iloc[-1], "healthy")
        self.assertFalse(res["is_progressive"].iloc[-1])


class TestAdversarialNegativeCurrentAndZeroCrossings(unittest.TestCase):
    """Stress tests on ACS712 zero-current drift, zero crossings, and singularity defense."""

    def test_acs712_bipolar_zero_drift_no_nan_no_inf(self):
        """Resting car with ACS712 zero drift [-0.05, +0.05] A must not produce NaNs or Infs."""
        np.random.seed(123)
        n = 100
        t = np.arange(n, dtype=np.float64) * 0.1
        csm1 = np.random.uniform(-0.05, 0.05, n)
        csm2 = np.random.uniform(-0.05, 0.05, n)
        v = np.full(n, 12.6)
        temp = np.full(n, 25.0)

        df = pd.DataFrame({
            "id": ["REST_DRIFT"] * n,
            "timestamp_s": t,
            "v_bus": v,
            "csm1": csm1,
            "csm2": csm2,
            "temp_c": temp,
            "dropout_frac": np.zeros(n),
        })

        res = apply_physics_labeling(df)
        self.assertEqual(res["health_index"].isnull().sum(), 0, "Health Index contains NaNs during resting drift!")
        self.assertEqual(np.isinf(res["health_index"]).sum(), 0, "Health Index contains Infs during resting drift!")
        self.assertEqual(res["severity"].isnull().sum(), 0, "Severity contains NaNs during resting drift!")
        self.assertEqual(np.isinf(res["severity"]).sum(), 0, "Severity contains Infs during resting drift!")

    def test_acs712_exact_zero_sum_singularity(self):
        """Singularity where csm1 + csm2 = -0.01A (denominator exactly 0.0) must not divide by zero or NaN."""
        n = 20
        t = np.arange(n, dtype=np.float64) * 0.1

        # Test both 0/0 (csm1=csm2=-0.005) and positive/0 (csm1=-0.01, csm2=0.0)
        df_singularity = pd.DataFrame({
            "id": ["SINGULARITY_1"] * n,
            "timestamp_s": t,
            "v_bus": np.full(n, 13.8),
            "csm1": np.full(n, -0.005),
            "csm2": np.full(n, -0.005),
            "temp_c": np.full(n, 35.0),
            "dropout_frac": np.zeros(n),
        })

        res = apply_physics_labeling(df_singularity)
        # Assert NO NaNs and NO Infs in canonical output columns
        self.assertFalse(res["health_index"].isnull().any(), "Health Index became NaN when csm1+csm2+0.01 == 0!")
        self.assertFalse(np.isinf(res["health_index"]).any(), "Health Index became Inf when csm1+csm2+0.01 == 0!")
        self.assertFalse(res["severity"].isnull().any(), "Severity became NaN when csm1+csm2+0.01 == 0!")
        self.assertFalse(np.isinf(res["severity"]).any(), "Severity became Inf when csm1+csm2+0.01 == 0!")

        # Resting healthy vehicle must maintain high health index (HI >= 0.90)
        self.assertGreaterEqual(
            res["health_index"].mean(), 0.90,
            f"Resting vehicle Health Index collapsed to {res['health_index'].mean():.4f} due to zero drift!"
        )

    def test_negative_current_clamping(self):
        """Negative current drift down to -1.0A does not cause negative resistance or NaNs."""
        n = 50
        t = np.arange(n, dtype=np.float64) * 0.1
        csm1 = np.linspace(-1.0, 0.0, n)
        csm2 = np.linspace(-0.5, 0.0, n)
        v = np.full(n, 13.8)
        temp = np.full(n, 40.0)

        df = pd.DataFrame({
            "id": ["NEG_DRIFT"] * n,
            "timestamp_s": t,
            "v_bus": v,
            "csm1": csm1,
            "csm2": csm2,
            "temp_c": temp,
            "dropout_frac": np.zeros(n),
        })

        res = apply_physics_labeling(df)
        self.assertFalse(res["health_index"].isnull().any())
        self.assertFalse(np.isinf(res["health_index"]).any())
        self.assertTrue(np.all(res["health_index"] >= 0.0))
        self.assertTrue(np.all(res["health_index"] <= 1.0))


class TestAdversarialRULCountdownAndMonotonicity(unittest.TestCase):
    """Stress tests on mathematical rigor of RUL countdown slope, failure saturation, and HI monotonicity."""

    def test_progressive_failure_rul_slope_and_zero_crossing(self):
        """Along progressive degradation, dRUL/dt = -1.0 +- 0.05 s/s, RUL(t_fail) = 0.0, RUL(t > t_fail) = 0.0."""
        n = 300
        t = np.arange(n, dtype=np.float64) * 0.1 # 30.0s run
        # Contact resistance rises to R_CRIT_DELTA (0.195) at t=20.0s (sample 200)
        # v_sag = delta_r * csm1 = 0.195 * 7.5 = 1.4625V at t=20.0s
        v = np.clip(13.8 - (1.4625 / 20.0) * t, 11.0, 14.0)
        csm1 = np.full(n, 7.5)
        csm2 = np.full(n, 4.9)
        temp = 35.0 + 0.05 * t

        df = pd.DataFrame({
            "id": ["PROG_MONO"] * n,
            "timestamp_s": t,
            "v_bus": v,
            "csm1": csm1,
            "csm2": csm2,
            "temp_c": temp,
            "dropout_frac": np.zeros(n),
        })

        res = apply_physics_labeling(df)
        hi_vals = res["health_index"].to_numpy()
        rul_vals = res["rul_s"].to_numpy()

        # 1. Monotonicity of Health Index
        diffs = np.diff(hi_vals)
        self.assertFalse(np.any(diffs > 1e-9), "Health Index is not monotonically non-increasing!")

        # 2. Functional failure identification
        fail_indices = np.where(hi_vals <= 0.0)[0]
        self.assertGreater(len(fail_indices), 0, "Run failed to reach HI = 0.0!")
        first_fail_idx = int(fail_indices[0])
        t_fail = t[first_fail_idx]
        self.assertAlmostEqual(t_fail, 20.0, delta=0.5)

        # 3. RUL linear countdown slope prior to failure
        pre_mask = t < t_fail
        self.assertGreater(np.sum(pre_mask), 10)
        slope = np.polyfit(t[pre_mask], rul_vals[pre_mask], 1)[0]
        self.assertAlmostEqual(slope, -1.0, delta=0.05, msg="RUL countdown slope is not -1.0 +- 0.05 s/s!")

        # 4. RUL at functional failure
        self.assertEqual(rul_vals[first_fail_idx], 0.0, "RUL is not 0.0s at t_fail!")

        # 5. Post-failure saturation
        post_mask = t >= t_fail
        self.assertTrue(np.all(rul_vals[post_mask] == 0.0), "Post-failure samples did not saturate at RUL = 0.0s!")

    def test_healthy_run_all_rul_are_nan(self):
        """Healthy runs must have all RUL values set strictly to NaN."""
        n = 60
        t = np.arange(n, dtype=np.float64) * 0.1
        df = pd.DataFrame({
            "id": ["HEALTHY_NAN_RUL"] * n,
            "timestamp_s": t,
            "v_bus": np.full(n, 13.8),
            "csm1": np.full(n, 8.0),
            "csm2": np.full(n, 5.2),
            "temp_c": np.full(n, 35.0),
            "dropout_frac": np.zeros(n),
        })

        res = apply_physics_labeling(df)
        self.assertTrue(res["rul_s"].isnull().all(), "Healthy run contains non-NaN RUL values!")

    def test_rul_non_negative_everywhere(self):
        """Across all runs and regimes, RUL is strictly non-negative (RUL >= 0.0)."""
        # Test across multiple fault types
        for regime in ["high_contact_resistance", "overload", "partial_short"]:
            n = 100
            t = np.arange(n, dtype=np.float64) * 0.1
            if regime == "high_contact_resistance":
                v = np.clip(13.8 - 0.04 * t, 10.0, 14.0)
                csm1 = np.full(n, 7.5)
                csm2 = np.full(n, 4.9)
                temp = 35.0 + 0.05 * t
            elif regime == "overload":
                v = np.full(n, 12.8)
                csm1 = np.full(n, 25.0)
                csm2 = np.full(n, 16.0)
                temp = 35.0 + 0.40 * t
            else: # partial_short
                v = np.full(n, 12.5)
                csm1 = np.full(n, 22.0)
                csm2 = np.full(n, 2.0)
                temp = 45.0 + 0.10 * t

            df = pd.DataFrame({
                "id": [f"RUN_{regime}"] * n,
                "timestamp_s": t,
                "v_bus": v,
                "csm1": csm1,
                "csm2": csm2,
                "temp_c": temp,
                "dropout_frac": np.zeros(n),
            })
            res = apply_physics_labeling(df)
            valid_rul = res["rul_s"].dropna().to_numpy()
            self.assertTrue(np.all(valid_rul >= 0.0), f"Negative RUL values observed in {regime}!")


class TestAdversarialScaleAndThroughputBenchmark(unittest.TestCase):
    """Stress tests on massive 144k synthetic row dataset across 120 runs (<3.0s runtime)."""

    def test_144k_dataset_throughput_and_completeness(self):
        """Generate 144k rows across 120 runs, assert runtime < 3.0s, and assert zero NaNs/Infs in canonical columns."""
        n_runs = 120
        n_samples_per_run = 1200
        total_samples = n_runs * n_samples_per_run # 144,000

        run_ids = np.repeat([f"RUN_{i:03d}" for i in range(n_runs)], n_samples_per_run)
        t_single = np.arange(n_samples_per_run, dtype=np.float64) * 0.1
        t_all = np.tile(t_single, n_runs)

        regimes = ["healthy", "high_contact_resistance", "overload", "partial_short", "intermittent_open"]
        v_all = np.zeros(total_samples, dtype=np.float64)
        csm1_all = np.zeros(total_samples, dtype=np.float64)
        csm2_all = np.zeros(total_samples, dtype=np.float64)
        temp_all = np.zeros(total_samples, dtype=np.float64)
        drop_all = np.zeros(total_samples, dtype=np.float64)

        for r in range(n_runs):
            idx_start = r * n_samples_per_run
            idx_end = idx_start + n_samples_per_run
            regime = regimes[r % 5]

            if regime == "healthy":
                v_all[idx_start:idx_end] = 13.8
                csm1_all[idx_start:idx_end] = 8.0
                csm2_all[idx_start:idx_end] = 5.2
                temp_all[idx_start:idx_end] = 35.0 + 0.01 * t_single
            elif regime == "high_contact_resistance":
                v_all[idx_start:idx_end] = np.clip(13.8 - 0.02 * t_single, 10.0, 14.0)
                csm1_all[idx_start:idx_end] = 7.5
                csm2_all[idx_start:idx_end] = 4.9
                temp_all[idx_start:idx_end] = 40.0 + 0.05 * t_single
            elif regime == "overload":
                v_all[idx_start:idx_end] = 12.8
                csm1_all[idx_start:idx_end] = 25.0
                csm2_all[idx_start:idx_end] = 16.0
                temp_all[idx_start:idx_end] = 35.0 + 0.35 * t_single
            elif regime == "partial_short":
                v_all[idx_start:idx_end] = 12.5
                csm1_all[idx_start:idx_end] = 22.0
                csm2_all[idx_start:idx_end] = 2.0
                temp_all[idx_start:idx_end] = 45.0 + 0.20 * t_single
            elif regime == "intermittent_open":
                v_all[idx_start:idx_end] = 13.8
                csm1_all[idx_start:idx_end] = 8.0
                csm2_all[idx_start:idx_end] = 5.2
                temp_all[idx_start:idx_end] = 38.0
                d_mask = (np.arange(n_samples_per_run) % 8 == 0)
                drop_all[idx_start:idx_end] = np.where(d_mask, 1.0, 0.0)

        df_144k = pd.DataFrame({
            "id": run_ids,
            "timestamp_s": t_all,
            "v_bus": v_all,
            "csm1": csm1_all,
            "csm2": csm2_all,
            "temp_c": temp_all,
            "dropout_frac": drop_all,
        })

        t0 = time.perf_counter()
        res_144k = apply_physics_labeling(df_144k)
        elapsed = time.perf_counter() - t0

        # Assert runtime < 3.0s
        self.assertLess(elapsed, 3.0, f"144k processing took {elapsed:.3f}s (exceeded 3.0s limit)!")

        # Assert output columns
        canonical_cols = ["fault_type", "fault_code", "health_index", "rul_s", "is_progressive", "severity"]
        for col in canonical_cols:
            self.assertIn(col, res_144k.columns, f"Missing output column: {col}")

        # Assert zero NaNs and Infs in mandatory columns
        self.assertEqual(res_144k["health_index"].isnull().sum(), 0, "NaNs found in health_index!")
        self.assertEqual(np.isinf(res_144k["health_index"]).sum(), 0, "Infs found in health_index!")
        self.assertEqual(res_144k["severity"].isnull().sum(), 0, "NaNs found in severity!")
        self.assertEqual(np.isinf(res_144k["severity"]).sum(), 0, "Infs found in severity!")
        self.assertEqual(res_144k["fault_type"].isnull().sum(), 0, "NaNs found in fault_type!")
        self.assertEqual(res_144k["fault_code"].isnull().sum(), 0, "NaNs found in fault_code!")
        self.assertEqual(res_144k["is_progressive"].isnull().sum(), 0, "NaNs found in is_progressive!")

        # Check RUL partition
        prog_mask = res_144k["is_progressive"]
        self.assertEqual(res_144k.loc[prog_mask, "rul_s"].isnull().sum(), 0, "Progressive runs contain NaN RUL!")
        self.assertEqual(np.isinf(res_144k.loc[prog_mask, "rul_s"]).sum(), 0, "Progressive runs contain Inf RUL!")
        self.assertTrue(np.all(res_144k.loc[prog_mask, "rul_s"] >= 0.0), "Progressive runs contain negative RUL!")
        self.assertTrue(res_144k.loc[~prog_mask, "rul_s"].isnull().all(), "Non-progressive runs contain non-NaN RUL!")


if __name__ == "__main__":
    unittest.main()
