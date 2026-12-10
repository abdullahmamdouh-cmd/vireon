"""
Unit test suite for Vireon Physics-Rule Labeling & Health Index / RUL Adapter (Milestone 3, R3).
Tests all sub-calculations, edge cases, physics rule engines, HI channels, and RUL adapters.
"""

import os
import sys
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


class TestColumnResolutionAndGrouping(unittest.TestCase):
    """Unit tests for column resolution, fallback handling, and run grouping."""

    def test_missing_id_fallback_to_s01(self):
        """When 'id' column is missing, run defaults to 'S01' and processes cleanly."""
        df = pd.DataFrame({
            "timestamp_s": np.arange(20, dtype=np.float64) * 0.1,
            "v_bus": np.full(20, 13.8),
            "csm1": np.full(20, 8.0),
            "csm2": np.full(20, 5.2),
            "temp_c": np.full(20, 35.0),
        })
        res = apply_physics_labeling(df)
        self.assertIn("fault_type", res.columns)
        self.assertEqual(res["fault_type"].iloc[-1], "healthy")
        self.assertIn("id", res.columns)
        self.assertEqual(res["id"].iloc[0], "S01")

    def test_missing_timestamp_generates_synthetic(self):
        """When timestamp column is missing, synthetic timestamps are generated."""
        df = pd.DataFrame({
            "id": ["RUN_NO_TIME"] * 25,
            "v_bus": np.full(25, 13.8),
            "csm1": np.full(25, 8.0),
            "csm2": np.full(25, 5.2),
            "temp_c": np.full(25, 35.0),
        })
        res = apply_physics_labeling(df)
        self.assertEqual(len(res), 25)
        self.assertFalse(res["health_index"].isnull().any())

    def test_alternate_column_names_resolved(self):
        """Raw dataset column names ('v mean', 'csm1 mean A', 'temp mean C') resolve correctly."""
        df = pd.DataFrame({
            "id": ["S01"] * 30,
            "time": np.arange(30, dtype=np.float64) * 0.1,
            "v mean": np.full(30, 13.66),
            "csm1 mean A": np.full(30, 8.5),
            "csm2 mean A": np.full(30, 5.5),
            "temp mean C": np.full(30, 42.0),
            "dropout frac": np.zeros(30),
        })
        res = apply_physics_labeling(df)
        self.assertEqual(res["fault_type"].iloc[-1], "healthy")
        self.assertGreaterEqual(res["health_index"].mean(), 0.90)

    def test_empty_dataframe_preserves_structure(self):
        """Empty input DataFrame returns empty DataFrame with canonical added columns."""
        df = pd.DataFrame(columns=["id", "timestamp_s", "v_bus", "csm1"])
        res = apply_physics_labeling(df)
        self.assertEqual(len(res), 0)
        for col in ["fault_type", "fault_code", "health_index", "rul_s", "is_progressive", "severity"]:
            self.assertIn(col, res.columns)

    def test_preserves_input_columns_and_index(self):
        """Input custom columns and non-default index are strictly preserved."""
        custom_idx = pd.Index([101, 102, 103, 104, 105], name="custom_idx")
        df = pd.DataFrame({
            "id": ["RUN_IDX"] * 5,
            "timestamp_s": np.arange(5, dtype=np.float64) * 0.1,
            "v_bus": np.full(5, 13.8),
            "csm1": np.full(5, 8.0),
            "csm2": np.full(5, 5.2),
            "temp_c": np.full(5, 35.0),
            "custom_metadata_tag": ["alpha", "beta", "gamma", "delta", "epsilon"],
        }, index=custom_idx)
        res = apply_physics_labeling(df)
        pd.testing.assert_index_equal(res.index, custom_idx)
        self.assertEqual(list(res["custom_metadata_tag"]), ["alpha", "beta", "gamma", "delta", "epsilon"])

    def test_multi_run_grouping_independence(self):
        """Multiple runs in a single dataframe are grouped and processed independently."""
        df1 = pd.DataFrame({
            "id": ["RUN_A"] * 40,
            "timestamp_s": np.arange(40, dtype=np.float64) * 0.1,
            "v_bus": np.full(40, 13.8),
            "csm1": np.full(40, 8.0),
            "csm2": np.full(40, 5.2),
            "temp_c": np.full(40, 35.0),
        })
        # RUN_B is an overload run
        df2 = pd.DataFrame({
            "id": ["RUN_B"] * 40,
            "timestamp_s": np.arange(40, dtype=np.float64) * 0.1,
            "v_bus": np.full(40, 12.8),
            "csm1": np.full(40, 25.0),
            "csm2": np.full(40, 16.0),
            "temp_c": 40.0 + 0.60 * (np.arange(40, dtype=np.float64) * 0.1),
        })
        combined = pd.concat([df1, df2], ignore_index=True)
        res = apply_physics_labeling(combined)

        res_a = res[res["id"] == "RUN_A"]
        res_b = res[res["id"] == "RUN_B"]
        self.assertEqual(res_a["fault_type"].iloc[-1], "healthy")
        self.assertEqual(res_b["fault_type"].iloc[-1], "overload")
        self.assertFalse(res_a["is_progressive"].iloc[0])
        self.assertTrue(res_b["is_progressive"].iloc[-1])

    def test_duplicate_index_with_interleaved_runs(self):
        """Input DataFrame with duplicate index labels and interleaved runs preserves row order and index."""
        df = pd.DataFrame({
            "id": ["RUN_A", "RUN_B", "RUN_A", "RUN_B"],
            "timestamp_s": [0.0, 0.0, 0.1, 0.1],
            "v_bus": [13.8, 13.8, 13.8, 13.8],
            "csm1": [8.0, 8.0, 8.0, 8.0],
            "csm2": [5.2, 5.2, 5.2, 5.2],
            "temp_c": [35.0, 35.0, 35.0, 35.0],
            "custom_payload": ["p0", "p1", "p2", "p3"]
        }, index=[0, 1, 0, 1])

        res = apply_physics_labeling(df)
        self.assertEqual(list(res.index), [0, 1, 0, 1])
        self.assertEqual(list(res["id"]), ["RUN_A", "RUN_B", "RUN_A", "RUN_B"])
        self.assertEqual(list(res["custom_payload"]), ["p0", "p1", "p2", "p3"])
        self.assertFalse(res["health_index"].isnull().any())

    def test_repeated_index_labels_single_run(self):
        """Input DataFrame with repeated index labels within a single run preserves index alignment."""
        df = pd.DataFrame({
            "id": ["RUN_S"] * 4,
            "timestamp_s": [0.0, 0.1, 0.2, 0.3],
            "v_bus": [13.8] * 4,
            "csm1": [8.0] * 4,
            "csm2": [5.2] * 4,
            "temp_c": [35.0] * 4,
            "marker": [10, 20, 30, 40]
        }, index=[99, 99, 100, 100])

        res = apply_physics_labeling(df)
        self.assertEqual(list(res.index), [99, 99, 100, 100])
        self.assertEqual(list(res["marker"]), [10, 20, 30, 40])
        self.assertEqual(res["fault_type"].iloc[0], "healthy")



class TestPhysicsRulesAndClassification(unittest.TestCase):
    """Unit tests for the 5-regime decision tree and classification engine."""

    def test_healthy_nominal_operation(self):
        """Nominal operating parameters yield healthy classification."""
        n = 50
        df = pd.DataFrame({
            "id": ["RUN_HEALTHY"] * n,
            "timestamp_s": np.arange(n, dtype=np.float64) * 0.1,
            "v_bus": np.full(n, 13.66),
            "csm1": np.full(n, 8.5),
            "csm2": np.full(n, 5.5),
            "temp_c": 35.0 + 0.02 * (np.arange(n) * 0.1),
            "dropout_frac": np.zeros(n),
        })
        res = apply_physics_labeling(df)
        self.assertEqual(res["fault_type"].iloc[-1], "healthy")
        self.assertEqual(res["fault_code"].iloc[-1], 0)
        self.assertFalse(res["is_progressive"].iloc[-1])

    def test_overload_sustained_current_and_thermal_rise(self):
        """High current sustained for > 0.8s with dT/dt >= 0.25 °C/s yields overload."""
        n = 80
        t = np.arange(n, dtype=np.float64) * 0.1
        df = pd.DataFrame({
            "id": ["RUN_OVL"] * n,
            "timestamp_s": t,
            "v_bus": np.full(n, 12.8),
            "csm1": np.full(n, 24.0),
            "csm2": np.full(n, 15.0),
            "temp_c": 38.0 + 0.45 * t,
            "dropout_frac": np.zeros(n),
        })
        res = apply_physics_labeling(df)
        self.assertEqual(res["fault_type"].iloc[-1], "overload")
        self.assertEqual(res["fault_code"].iloc[-1], 2)
        self.assertTrue(res["is_progressive"].iloc[-1])

    def test_startup_inrush_rejection(self):
        """Brief current surge of 0.6s with negligible temperature rise remains healthy."""
        n = 60
        t = np.arange(n, dtype=np.float64) * 0.1
        csm1 = np.full(n, 8.0)
        csm1[:6] = 29.0  # 0.6s inrush surge
        df = pd.DataFrame({
            "id": ["RUN_INRUSH"] * n,
            "timestamp_s": t,
            "v_bus": np.full(n, 13.8),
            "csm1": csm1,
            "csm2": np.full(n, 5.2),
            "temp_c": 35.0 + 0.01 * t,
            "dropout_frac": np.zeros(n),
        })
        res = apply_physics_labeling(df)
        self.assertEqual(res["fault_type"].iloc[0], "healthy")
        self.assertEqual(res["fault_type"].iloc[-1], "healthy")

    def test_partial_short_severe_branch_imbalance(self):
        """Severe branch ratio < 0.35 with CSM1 > 10A yields partial_short."""
        n = 60
        t = np.arange(n, dtype=np.float64) * 0.1
        df = pd.DataFrame({
            "id": ["RUN_SHORT"] * n,
            "timestamp_s": t,
            "v_bus": np.full(n, 13.0),
            "csm1": np.full(n, 20.0),
            "csm2": np.full(n, 2.0),  # csm_ratio = 0.10 < 0.35
            "temp_c": 45.0 + 0.10 * t,
            "dropout_frac": np.zeros(n),
        })
        res = apply_physics_labeling(df)
        self.assertEqual(res["fault_type"].iloc[-1], "partial_short")
        self.assertEqual(res["fault_code"].iloc[-1], 3)
        self.assertTrue(res["is_progressive"].iloc[-1])

    def test_partial_short_priority_over_mild_contact_resistance(self):
        """When branch short and voltage sag co-exist, partial short takes precedence."""
        n = 60
        t = np.arange(n, dtype=np.float64) * 0.1
        df = pd.DataFrame({
            "id": ["RUN_SHORT_PRIORITY"] * n,
            "timestamp_s": t,
            "v_bus": 13.5 - 0.02 * t,  # mild sag
            "csm1": np.full(n, 18.0),
            "csm2": np.full(n, 2.2),   # severe imbalance
            "temp_c": 45.0 + 0.15 * t,
            "dropout_frac": np.zeros(n),
        })
        res = apply_physics_labeling(df)
        self.assertEqual(res["fault_type"].iloc[-1], "partial_short")

    def test_intermittent_open_dropout_bursts(self):
        """Repeated dropout bursts trigger intermittent_open classification."""
        n = 80
        t = np.arange(n, dtype=np.float64) * 0.1
        drop = np.zeros(n)
        drop[10:14] = 1.0
        drop[30:34] = 1.0
        drop[50:54] = 1.0
        drop[70:74] = 1.0
        df = pd.DataFrame({
            "id": ["RUN_OPEN"] * n,
            "timestamp_s": t,
            "v_bus": np.full(n, 13.8),
            "csm1": np.where(drop > 0, 0.0, 8.0),
            "csm2": np.where(drop > 0, 0.0, 5.2),
            "temp_c": 36.0 + 0.02 * t,
            "dropout_frac": drop,
        })
        res = apply_physics_labeling(df)
        self.assertEqual(res["fault_type"].iloc[-1], "intermittent_open")
        self.assertEqual(res["fault_code"].iloc[-1], 4)
        self.assertFalse(res["is_progressive"].iloc[-1])

    def test_high_contact_resistance_classification(self):
        """Progressive voltage sag >= 0.25V under load yields high_contact_resistance."""
        n = 100
        t = np.arange(n, dtype=np.float64) * 0.1
        df = pd.DataFrame({
            "id": ["RUN_HCR"] * n,
            "timestamp_s": t,
            "v_bus": 13.8 - 0.06 * t,  # sags by 0.60V
            "csm1": np.full(n, 7.5),
            "csm2": np.full(n, 4.9),
            "temp_c": 40.0 + 0.10 * t,
            "dropout_frac": np.zeros(n),
        })
        res = apply_physics_labeling(df)
        self.assertEqual(res["fault_type"].iloc[-1], "high_contact_resistance")
        self.assertEqual(res["fault_code"].iloc[-1], 1)
        self.assertTrue(res["is_progressive"].iloc[-1])

    def test_sub_threshold_resistance_remains_healthy(self):
        """Negligible resistance bump (< 0.05 Ohm) does not trigger fault."""
        n = 50
        t = np.arange(n, dtype=np.float64) * 0.1
        df = pd.DataFrame({
            "id": ["RUN_SUB"] * n,
            "timestamp_s": t,
            "v_bus": 13.8 - 0.015,  # tiny 0.015V sag
            "csm1": np.full(n, 8.0),
            "csm2": np.full(n, 5.2),
            "temp_c": 35.0 + 0.01 * t,
            "dropout_frac": np.zeros(n),
        })
        res = apply_physics_labeling(df)
        self.assertEqual(res["fault_type"].iloc[-1], "healthy")

    def test_sensor_noise_remains_healthy(self):
        """Zero-mean Gaussian noise on current sensor without sag remains healthy."""
        np.random.seed(999)
        n = 80
        t = np.arange(n, dtype=np.float64) * 0.1
        noisy_csm1 = 8.0 + np.random.normal(0, 1.2, n)
        df = pd.DataFrame({
            "id": ["RUN_NOISE"] * n,
            "timestamp_s": t,
            "v_bus": np.full(n, 13.8),
            "csm1": noisy_csm1,
            "csm2": np.full(n, 5.2),
            "temp_c": 35.0 + 0.02 * t,
            "dropout_frac": np.zeros(n),
        })
        res = apply_physics_labeling(df)
        self.assertEqual(res["fault_type"].iloc[-1], "healthy")


class TestHealthIndexCalculation(unittest.TestCase):
    """Unit tests for continuous multi-channel Health Index (HI) properties."""

    def test_health_index_strictly_bounded(self):
        """HI is strictly bounded in [0.0, 1.0] across various stress conditions."""
        n = 50
        t = np.arange(n, dtype=np.float64) * 0.1
        df = pd.DataFrame({
            "id": ["RUN_BOUNDS"] * n,
            "timestamp_s": t,
            "v_bus": np.linspace(14.0, 8.0, n),
            "csm1": np.linspace(5.0, 30.0, n),
            "csm2": np.full(n, 5.0),
            "temp_c": np.linspace(30.0, 115.0, n),
            "dropout_frac": np.linspace(0.0, 0.5, n),
        })
        res = apply_physics_labeling(df)
        hi = res["health_index"].to_numpy()
        self.assertTrue(np.all(hi >= 0.0))
        self.assertTrue(np.all(hi <= 1.0))

    def test_healthy_run_maintains_high_hi(self):
        """Healthy runs maintain Health Index HI >= 0.90."""
        n = 50
        df = pd.DataFrame({
            "id": ["RUN_H_HI"] * n,
            "timestamp_s": np.arange(n, dtype=np.float64) * 0.1,
            "v_bus": np.full(n, 13.8),
            "csm1": np.full(n, 8.0),
            "csm2": np.full(n, 5.2),
            "temp_c": np.full(n, 35.0),
        })
        res = apply_physics_labeling(df)
        self.assertGreaterEqual(res["health_index"].min(), 0.90)

    def test_extreme_temperature_forces_zero_hi(self):
        """Temperature >= 100°C forces Health Index to 0.0."""
        n = 30
        df = pd.DataFrame({
            "id": ["RUN_HOT"] * n,
            "timestamp_s": np.arange(n, dtype=np.float64) * 0.1,
            "v_bus": np.full(n, 13.8),
            "csm1": np.full(n, 8.0),
            "csm2": np.full(n, 5.2),
            "temp_c": np.linspace(40.0, 110.0, n),
        })
        res = apply_physics_labeling(df)
        self.assertEqual(res["health_index"].iloc[-1], 0.0)

    def test_progressive_fault_monotonic_hi(self):
        """Progressive faults exhibit non-increasing degradation trajectory."""
        n = 100
        t = np.arange(n, dtype=np.float64) * 0.1
        df = pd.DataFrame({
            "id": ["RUN_MONO"] * n,
            "timestamp_s": t,
            "v_bus": 13.8 - 0.04 * t,
            "csm1": np.full(n, 7.5),
            "csm2": np.full(n, 4.9),
            "temp_c": 40.0 + 0.10 * t,
        })
        res = apply_physics_labeling(df)
        hi = res["health_index"].to_numpy()
        self.assertTrue(np.all(np.diff(hi) <= 1e-10), "HI must be non-increasing for progressive faults")

    def test_safe_transient_pulse_recovers_cleanly(self):
        """Transient safe load pulse (15A for 0.5s) recovers HI > 0.90 after pulse ends."""
        n = 60
        t = np.arange(n, dtype=np.float64) * 0.1
        csm1 = np.full(n, 8.0)
        csm1[10:15] = 15.0  # safe pulse
        df = pd.DataFrame({
            "id": ["RUN_PULSE"] * n,
            "timestamp_s": t,
            "v_bus": np.full(n, 13.8),
            "csm1": csm1,
            "csm2": np.full(n, 5.2),
            "temp_c": 35.0 + 0.01 * t,
        })
        res = apply_physics_labeling(df)
        self.assertGreater(res["health_index"].iloc[-1], 0.90)

    def test_nan_sensor_values_no_nan_hi(self):
        """NaN values in input sensor columns do not produce NaN in health_index."""
        n = 30
        df = pd.DataFrame({
            "id": ["RUN_NAN"] * n,
            "timestamp_s": np.arange(n, dtype=np.float64) * 0.1,
            "v_bus": np.full(n, 13.8),
            "csm1": np.full(n, 8.0),
            "csm2": np.full(n, 5.2),
            "temp_c": np.full(n, 35.0),
        })
        df.loc[5, "v_bus"] = np.nan
        df.loc[10, "csm1"] = np.nan
        df.loc[15, "temp_c"] = np.nan
        res = apply_physics_labeling(df)
        self.assertFalse(res["health_index"].isnull().any())
        self.assertFalse(res["severity"].isnull().any())

    def test_zero_sum_denominator_singularity(self):
        """When csm1 + csm2 = -0.01A (denominator exactly 0.0), no division by zero or NaN occurs."""
        n = 15
        df = pd.DataFrame({
            "id": ["SINGULARITY_UNIT"] * n,
            "timestamp_s": np.arange(n, dtype=np.float64) * 0.1,
            "v_bus": np.full(n, 13.8),
            "csm1": np.full(n, -0.005),
            "csm2": np.full(n, -0.005),
            "temp_c": np.full(n, 35.0),
            "dropout_frac": np.zeros(n),
        })
        res = apply_physics_labeling(df)
        self.assertFalse(res["health_index"].isnull().any(), "Health Index became NaN when csm1+csm2 == -0.01!")
        self.assertFalse(np.isinf(res["health_index"]).any(), "Health Index became Inf when csm1+csm2 == -0.01!")
        self.assertFalse(res["severity"].isnull().any(), "Severity became NaN when csm1+csm2 == -0.01!")
        self.assertGreaterEqual(res["health_index"].mean(), 0.90, "Resting vehicle HI must remain >= 0.90")

    def test_all_zero_current_denominator(self):
        """When csm1 = 0.0 and csm2 = 0.0, imbalance evaluates safely to 0.0 without division by zero."""
        n = 15
        df = pd.DataFrame({
            "id": ["ZERO_CURR_UNIT"] * n,
            "timestamp_s": np.arange(n, dtype=np.float64) * 0.1,
            "v_bus": np.full(n, 13.8),
            "csm1": np.zeros(n),
            "csm2": np.zeros(n),
            "temp_c": np.full(n, 35.0),
            "dropout_frac": np.zeros(n),
        })
        res = apply_physics_labeling(df)
        self.assertFalse(res["health_index"].isnull().any())
        self.assertFalse(np.isinf(res["health_index"]).any())
        self.assertEqual(res["health_index"].iloc[-1], 1.0)
        self.assertEqual(res["severity"].iloc[-1], 0.0)



class TestRULAdapter(unittest.TestCase):
    """Unit tests for continuous Remaining Useful Life (RUL) countdown derivation."""

    def test_healthy_run_rul_is_nan(self):
        """Healthy runs have strictly NaN RUL."""
        n = 40
        df = pd.DataFrame({
            "id": ["RUN_HEALTHY_RUL"] * n,
            "timestamp_s": np.arange(n, dtype=np.float64) * 0.1,
            "v_bus": np.full(n, 13.8),
            "csm1": np.full(n, 8.0),
            "csm2": np.full(n, 5.2),
            "temp_c": np.full(n, 35.0),
        })
        res = apply_physics_labeling(df)
        self.assertTrue(res["rul_s"].isnull().all())

    def test_intermittent_open_rul_is_nan(self):
        """Non-progressive faults (intermittent_open) have strictly NaN RUL."""
        n = 60
        t = np.arange(n, dtype=np.float64) * 0.1
        drop = np.zeros(n)
        drop[::5] = 1.0  # 20% dropouts
        df = pd.DataFrame({
            "id": ["RUN_OPEN_RUL"] * n,
            "timestamp_s": t,
            "v_bus": np.full(n, 13.8),
            "csm1": np.where(drop > 0, 0.0, 8.0),
            "csm2": np.where(drop > 0, 0.0, 5.2),
            "temp_c": 35.0 + 0.01 * t,
            "dropout_frac": drop,
        })
        res = apply_physics_labeling(df)
        self.assertEqual(res["fault_type"].iloc[-1], "intermittent_open")
        self.assertTrue(res["rul_s"].isnull().all())

    def test_linear_countdown_slope_approx_neg_one(self):
        """During active degradation, RUL countdown slope is approximately -1.0 s/s."""
        n = 200
        t = np.arange(n, dtype=np.float64) * 0.1
        df = pd.DataFrame({
            "id": ["RUN_SLOPE_RUL"] * n,
            "timestamp_s": t,
            "v_bus": np.clip(13.8 - 0.05 * t, 10.0, 14.0),
            "csm1": np.full(n, 7.5),
            "csm2": np.full(n, 4.9),
            "temp_c": 40.0 + 0.10 * t,
        })
        res = apply_physics_labeling(df)
        prog_mask = res["rul_s"].notnull() & (res["rul_s"] > 0.0)
        self.assertGreater(prog_mask.sum(), 10)
        rul_vals = res.loc[prog_mask, "rul_s"].to_numpy()
        time_vals = res.loc[prog_mask, "timestamp_s"].to_numpy()
        slope = np.polyfit(time_vals, rul_vals, 1)[0]
        self.assertAlmostEqual(slope, -1.0, delta=0.05)

    def test_instantaneous_failure_zero_rul(self):
        """Catastrophic failure at t=0 sets RUL = 0.0s immediately."""
        n = 50
        df = pd.DataFrame({
            "id": ["RUN_INSTANT"] * n,
            "timestamp_s": np.arange(n, dtype=np.float64) * 0.1,
            "v_bus": np.full(n, 13.8),
            "csm1": np.full(n, 25.0),
            "csm2": np.full(n, 16.0),
            "temp_c": np.full(n, 120.0),  # extreme temp forces instant failure
        })
        res = apply_physics_labeling(df)
        self.assertEqual(res["rul_s"].iloc[0], 0.0)
        self.assertEqual(res["rul_s"].iloc[-1], 0.0)

    def test_post_failure_saturation_at_zero(self):
        """Once functional failure occurs (HI = 0.0), RUL saturates at 0.0s."""
        n = 320
        t = np.arange(n, dtype=np.float64) * 0.1
        df = pd.DataFrame({
            "id": ["RUN_SAT"] * n,
            "timestamp_s": t,
            "v_bus": np.clip(13.8 - 0.05 * t, 10.0, 14.0),
            "csm1": np.full(n, 7.5),
            "csm2": np.full(n, 4.9),
            "temp_c": 40.0 + 0.10 * t,
        })
        res = apply_physics_labeling(df)
        failed_rows = res[res["health_index"] == 0.0]
        self.assertGreater(len(failed_rows), 0)
        self.assertTrue(np.all(failed_rows["rul_s"] == 0.0))

    def test_rul_non_negative_constraint(self):
        """RUL is never negative under any degradation trajectory."""
        n = 250
        t = np.arange(n, dtype=np.float64) * 0.1
        df = pd.DataFrame({
            "id": ["RUN_NON_NEG"] * n,
            "timestamp_s": t,
            "v_bus": np.clip(13.8 - 0.06 * t, 10.0, 14.0),
            "csm1": np.full(n, 8.0),
            "csm2": np.full(n, 5.0),
            "temp_c": 40.0 + 0.15 * t,
        })
        res = apply_physics_labeling(df)
        valid_rul = res["rul_s"].dropna().to_numpy()
        self.assertTrue(np.all(valid_rul >= 0.0))

    def test_severity_inverse_correlation(self):
        """Severity is strongly negatively correlated with RUL (corr < -0.80)."""
        n = 180
        t = np.arange(n, dtype=np.float64) * 0.1
        df = pd.DataFrame({
            "id": ["RUN_CORR"] * n,
            "timestamp_s": t,
            "v_bus": np.clip(13.8 - 0.05 * t, 10.0, 14.0),
            "csm1": np.full(n, 7.5),
            "csm2": np.full(n, 4.9),
            "temp_c": 40.0 + 0.10 * t,
        })
        res = apply_physics_labeling(df)
        valid = res.dropna(subset=["rul_s", "severity"])
        self.assertGreater(len(valid), 10)
        corr = np.corrcoef(valid["severity"], valid["rul_s"])[0, 1]
        self.assertLess(corr, -0.80)


if __name__ == "__main__":
    unittest.main()
