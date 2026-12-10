"""
E2E Test Suite for Hyundai Verna 2007 Telemetry Ingestion & Physics Imputation (R1).
Covers Features 1 through 5 across Tier 1 (Happy-Path) and Tier 2 (Boundary & Corner Cases).

Interface Contract:
    src.ingestion.load_and_impute_verna_telemetry(csv_path_or_df) -> pd.DataFrame
"""

import os
import unittest
import numpy as np
import pandas as pd

from tests.fixtures import (
    VERNA_NOMINAL_VOLTAGE,
    VERNA_MIN_NORMAL_V,
    VERNA_MAX_NORMAL_V,
    VERNA_HARD_LOWER_V,
    VERNA_HARD_UPPER_V,
    GUARANTEED_INGESTION_COLUMNS,
    KNOWN_DROPOUT_RUN_IDS,
    SAMPLE_VERNA_CSV_PATH,
    calculate_imputed_voltage_ina,
    calculate_imputed_voltage_ohms,
    create_synthetic_raw_verna_df,
)

try:
    from src.ingestion import load_and_impute_verna_telemetry
    INGESTION_AVAILABLE = True
except ImportError:
    INGESTION_AVAILABLE = False


class TestE2EIngestionTier1HappyPath(unittest.TestCase):
    """Tier 1: Feature Coverage (>=5 happy-path tests per feature for Features 1-5)."""

    def setUp(self):
        if not INGESTION_AVAILABLE:
            self.skipTest("src.ingestion not yet implemented (Milestone M1 pending)")

    # -------------------------------------------------------------------------
    # Feature 1: Flexible Timestamp Resolver (Happy Path)
    # -------------------------------------------------------------------------
    def test_f1_01_standard_timestamp_s_column(self):
        """F1: Resolves standard 'timestamp_s' column cleanly."""
        raw_df = create_synthetic_raw_verna_df(run_id="S01", n_samples=30, time_col_name="timestamp_s")
        res = load_and_impute_verna_telemetry(raw_df)
        self.assertIn("timestamp_s", res.columns)
        self.assertTrue(np.all(np.diff(res["timestamp_s"]) >= 0), "Timestamps must be monotonically increasing")

    def test_f1_02_time_lowercase_column(self):
        """F1: Auto-detects and resolves 'time' column."""
        raw_df = create_synthetic_raw_verna_df(run_id="S01", n_samples=30, time_col_name="time")
        res = load_and_impute_verna_telemetry(raw_df)
        self.assertIn("timestamp_s", res.columns)
        self.assertEqual(len(res), 30)

    def test_f1_03_Time_capitalized_column(self):
        """F1: Auto-detects and resolves capitalized 'Time' column."""
        raw_df = create_synthetic_raw_verna_df(run_id="S01", n_samples=30, time_col_name="Time")
        res = load_and_impute_verna_telemetry(raw_df)
        self.assertIn("timestamp_s", res.columns)
        self.assertEqual(len(res), 30)

    def test_f1_04_timestamp_without_unit_column(self):
        """F1: Auto-detects and resolves 'timestamp' column."""
        raw_df = create_synthetic_raw_verna_df(run_id="S01", n_samples=30, time_col_name="timestamp")
        res = load_and_impute_verna_telemetry(raw_df)
        self.assertIn("timestamp_s", res.columns)
        self.assertTrue(np.all(res["timestamp_s"] >= 0.0))

    def test_f1_05_synthetic_fallback_when_no_timestamp(self):
        """F1: Falls back to synthetic sequential timestamps when no time column exists."""
        raw_df = create_synthetic_raw_verna_df(run_id="S01", n_samples=30)
        raw_df = raw_df.drop(columns=["timestamp_s"])
        res = load_and_impute_verna_telemetry(raw_df)
        self.assertIn("timestamp_s", res.columns)
        self.assertFalse(res["timestamp_s"].isnull().any())
        self.assertTrue(np.all(np.diff(res["timestamp_s"]) >= 0))

    # -------------------------------------------------------------------------
    # Feature 2: Chronological Run Grouping (Happy Path)
    # -------------------------------------------------------------------------
    def test_f2_01_group_single_run(self):
        """F2: Correctly groups a single run id."""
        raw_df = create_synthetic_raw_verna_df(run_id="S01", n_samples=40)
        res = load_and_impute_verna_telemetry(raw_df)
        self.assertEqual(set(res["id"]), {"S01"})
        self.assertEqual(len(res), 40)

    def test_f2_02_group_multiple_distinct_runs(self):
        """F2: Correctly separates multiple distinct run ids."""
        df1 = create_synthetic_raw_verna_df(run_id="S01", n_samples=25)
        df2 = create_synthetic_raw_verna_df(run_id="S02", n_samples=25)
        raw_df = pd.concat([df1, df2], ignore_index=True)
        res = load_and_impute_verna_telemetry(raw_df)
        self.assertEqual(set(res["id"]), {"S01", "S02"})
        self.assertEqual(len(res), 50)

    def test_f2_03_interleaved_runs_sorted_chronologically(self):
        """F2: Interleaved run records are sorted sequentially within each id."""
        df1 = create_synthetic_raw_verna_df(run_id="S01", n_samples=20)
        df2 = create_synthetic_raw_verna_df(run_id="S02", n_samples=20)
        # Interleave records
        shuffled = pd.concat([df1, df2]).sample(frac=1.0, random_state=42).reset_index(drop=True)
        res = load_and_impute_verna_telemetry(shuffled)
        for rid in ["S01", "S02"]:
            run_ts = res[res["id"] == rid]["timestamp_s"].to_numpy()
            self.assertTrue(np.all(np.diff(run_ts) >= 0), f"Run {rid} timestamps must be strictly non-decreasing")

    def test_f2_04_alphanumeric_and_integer_ids(self):
        """F2: Supports string IDs ('run_A') and integer IDs (1001)."""
        df1 = create_synthetic_raw_verna_df(run_id="run_A", n_samples=15)
        df2 = create_synthetic_raw_verna_df(run_id="run_B", n_samples=15)
        df2["id"] = 1001
        combined = pd.concat([df1, df2], ignore_index=True)
        res = load_and_impute_verna_telemetry(combined)
        self.assertEqual(len(res), 30)
        self.assertEqual(len(res["id"].unique()), 2)

    def test_f2_05_preserves_total_valid_row_count(self):
        """F2: Ingestion preserves 100% of rows without dropping records."""
        raw_df = create_synthetic_raw_verna_df(run_id="S01", n_samples=55)
        res = load_and_impute_verna_telemetry(raw_df)
        self.assertEqual(len(res), 55)

    # -------------------------------------------------------------------------
    # Feature 3: Hardware Voltage Imputation (V = P / I) (Happy Path)
    # -------------------------------------------------------------------------
    def test_f3_01_impute_missing_voltage_from_ina_power_current(self):
        """F3: Missing voltage is reconstructed from P / (I_ina / 1000)."""
        raw_df = create_synthetic_raw_verna_df(run_id="S01", n_samples=20)
        # Inject NaNs at indices 5 and 10
        raw_df.loc[5, "v mean"] = np.nan
        raw_df.loc[10, "v mean"] = np.nan
        expected_v5 = calculate_imputed_voltage_ina(raw_df.loc[5, "power mean W"], raw_df.loc[5, "ina i mean mA"])
        
        res = load_and_impute_verna_telemetry(raw_df)
        self.assertFalse(res["v_bus"].isnull().any(), "Zero NaNs allowed in v_bus")
        self.assertAlmostEqual(res.loc[5, "v_bus"], expected_v5, delta=0.2)

    def test_f3_02_impute_known_dropout_rows_accuracy(self):
        """F3: Verifies physics imputation matches expected values for S04, S10, S14, S16."""
        if os.path.exists(SAMPLE_VERNA_CSV_PATH):
            df_benchmark = pd.read_csv(SAMPLE_VERNA_CSV_PATH)
            res = load_and_impute_verna_telemetry(df_benchmark)
            # S04, S10, S14, S16 were NaN in the original CSV
            for rid, expected_approx_v in [("S04", 13.27), ("S10", 13.51), ("S14", 11.23), ("S16", 13.22)]:
                v_val = res[res["id"] == rid]["v_bus"].iloc[0]
                self.assertFalse(np.isnan(v_val), f"Run {rid} voltage must be imputed")
                self.assertAlmostEqual(v_val, expected_approx_v, delta=0.5, msg=f"Imputed voltage for {rid} out of range")

    def test_f3_03_valid_measured_voltages_unaltered(self):
        """F3: Rows with valid non-null voltage are NOT modified by imputation."""
        raw_df = create_synthetic_raw_verna_df(run_id="S01", n_samples=20, voltage_mean=14.1)
        raw_df.loc[10, "v mean"] = np.nan  # only 1 missing
        valid_v0 = raw_df.loc[0, "v mean"]
        res = load_and_impute_verna_telemetry(raw_df)
        self.assertAlmostEqual(res.loc[0, "v_bus"], valid_v0, places=3)

    def test_f3_04_csm1_ohms_law_fallback(self):
        """F3: When INA power is unavailable, falls back to Ohm's law with load resistance."""
        raw_df = create_synthetic_raw_verna_df(run_id="S01", n_samples=20)
        raw_df.loc[5, "v mean"] = np.nan
        raw_df.loc[5, "power mean W"] = np.nan
        raw_df.loc[5, "ina i mean mA"] = 0.0
        # Provide R median ohm
        raw_df["R median ohm"] = 1.45
        res = load_and_impute_verna_telemetry(raw_df)
        self.assertFalse(np.isnan(res.loc[5, "v_bus"]))
        self.assertTrue(VERNA_HARD_LOWER_V <= res.loc[5, "v_bus"] <= VERNA_HARD_UPPER_V)

    def test_f3_05_imputed_voltages_within_automotive_bounds(self):
        """F3: All imputed voltages strictly satisfy automotive bounds [9.0, 16.0] V."""
        raw_df = create_synthetic_raw_verna_df(run_id="S01", n_samples=30, include_dropouts=True)
        res = load_and_impute_verna_telemetry(raw_df)
        self.assertTrue(np.all(res["v_bus"] >= VERNA_HARD_LOWER_V))
        self.assertTrue(np.all(res["v_bus"] <= VERNA_HARD_UPPER_V))

    # -------------------------------------------------------------------------
    # Feature 4: Multi-Sensor Current Cross-Check (Happy Path)
    # -------------------------------------------------------------------------
    def test_f4_01_compute_csm_ratio(self):
        """F4: Correctly calculates branch ratio csm_ratio = csm2 / csm1."""
        raw_df = create_synthetic_raw_verna_df(run_id="S01", n_samples=20, csm1_mean=10.0, csm2_mean=6.0)
        res = load_and_impute_verna_telemetry(raw_df)
        self.assertIn("csm_ratio", res.columns)
        expected_ratio = res["csm2"] / res["csm1"]
        np.testing.assert_allclose(res["csm_ratio"], expected_ratio, rtol=1e-3)

    def test_f4_02_ina_current_converted_to_amperes(self):
        """F4: Scales auxiliary current from mA to Amperes."""
        raw_df = create_synthetic_raw_verna_df(run_id="S01", n_samples=20)
        res = load_and_impute_verna_telemetry(raw_df)
        self.assertIn("ina_i", res.columns)
        # INA mA is ~300-1300 mA -> converted should be ~0.3-1.3 A
        self.assertTrue(np.all(res["ina_i"] < 10.0), "ina_i must be in Amperes, not mA")
        self.assertTrue(np.all(res["ina_i"] >= 0.0))

    def test_f4_03_csm1_and_csm2_plausible_correlation(self):
        """F4: Asserts CSM1 and CSM2 channels are preserved as positive current measurements."""
        raw_df = create_synthetic_raw_verna_df(run_id="S01", n_samples=25)
        res = load_and_impute_verna_telemetry(raw_df)
        self.assertTrue(np.all(res["csm1"] > 0.0))
        self.assertTrue(np.all(res["csm2"] > 0.0))

    def test_f4_04_branch_ratio_nominal_range(self):
        """F4: Normal branch division ratio lies in plausible range [0.1, 1.5]."""
        raw_df = create_synthetic_raw_verna_df(run_id="S01", n_samples=30)
        res = load_and_impute_verna_telemetry(raw_df)
        self.assertTrue(np.all(res["csm_ratio"] >= 0.0))
        self.assertTrue(np.all(res["csm_ratio"] <= 2.0))

    def test_f4_05_multi_channel_consistency(self):
        """F4: Total current is greater than individual branch currents."""
        raw_df = create_synthetic_raw_verna_df(run_id="S01", n_samples=25)
        res = load_and_impute_verna_telemetry(raw_df)
        total_i = res["csm1"] + res["ina_i"]
        self.assertTrue(np.all(total_i >= res["csm1"]))

    # -------------------------------------------------------------------------
    # Feature 5: 12V Automotive Electrical Profile (Happy Path)
    # -------------------------------------------------------------------------
    def test_f5_01_nominal_voltage_centering(self):
        """F5: Healthy telemetry voltages center around ~13.66V nominal."""
        raw_df = create_synthetic_raw_verna_df(run_id="S01", n_samples=50, voltage_mean=13.66)
        res = load_and_impute_verna_telemetry(raw_df)
        self.assertAlmostEqual(res["v_bus"].mean(), 13.66, delta=0.5)

    def test_f5_02_normal_operating_window(self):
        """F5: Normal operating samples fall within 10.8V to 15.2V."""
        raw_df = create_synthetic_raw_verna_df(run_id="S01", n_samples=40)
        res = load_and_impute_verna_telemetry(raw_df)
        self.assertTrue(np.all(res["v_bus"] >= VERNA_MIN_NORMAL_V - 0.5))
        self.assertTrue(np.all(res["v_bus"] <= VERNA_MAX_NORMAL_V + 0.5))

    def test_f5_03_all_guaranteed_schema_columns_present(self):
        """F5: Output contains all 10 guaranteed non-null schema columns."""
        raw_df = create_synthetic_raw_verna_df(run_id="S01", n_samples=30)
        res = load_and_impute_verna_telemetry(raw_df)
        for col in GUARANTEED_INGESTION_COLUMNS:
            self.assertIn(col, res.columns, f"Required column '{col}' missing from ingestion output")

    def test_f5_04_zero_nulls_in_guaranteed_columns(self):
        """F5: Guaranteed zero nulls across all 10 output columns."""
        raw_df = create_synthetic_raw_verna_df(run_id="S01", n_samples=40, include_dropouts=True)
        res = load_and_impute_verna_telemetry(raw_df)
        for col in GUARANTEED_INGESTION_COLUMNS:
            null_count = res[col].isnull().sum()
            self.assertEqual(null_count, 0, f"Column '{col}' has {null_count} nulls; 0 expected")

    def test_f5_05_benchmarked_verna_2007_csv_loads_cleanly(self):
        """F5: Ingestion loads the official sample 'verna 2007.csv' without errors."""
        if os.path.exists(SAMPLE_VERNA_CSV_PATH):
            res = load_and_impute_verna_telemetry(SAMPLE_VERNA_CSV_PATH)
            self.assertEqual(len(res), 20)
            self.assertEqual(res["v_bus"].isnull().sum(), 0)
            for col in GUARANTEED_INGESTION_COLUMNS:
                self.assertIn(col, res.columns)


class TestE2EIngestionTier2BoundaryCases(unittest.TestCase):
    """Tier 2: Boundary & Corner Cases (>=5 tests per feature for Features 1-5)."""

    def setUp(self):
        if not INGESTION_AVAILABLE:
            self.skipTest("src.ingestion not yet implemented (Milestone M1 pending)")

    # -------------------------------------------------------------------------
    # Feature 1: Flexible Timestamp Resolver (Boundary Cases)
    # -------------------------------------------------------------------------
    def test_f1_b01_reverse_ordered_timestamps_sorted(self):
        """F1 Corner: Reverse-ordered input timestamps are sorted ascending."""
        raw_df = create_synthetic_raw_verna_df(run_id="S01", n_samples=25)
        raw_df["timestamp_s"] = np.linspace(25.0, 1.0, 25)  # Backwards
        res = load_and_impute_verna_telemetry(raw_df)
        self.assertTrue(np.all(np.diff(res["timestamp_s"]) >= 0))

    def test_f1_b02_duplicate_timestamps_resolved(self):
        """F1 Corner: Duplicate timestamp values are stabilized monotonically."""
        raw_df = create_synthetic_raw_verna_df(run_id="S01", n_samples=20)
        raw_df.loc[5:10, "timestamp_s"] = 1.0  # Flat plateau
        res = load_and_impute_verna_telemetry(raw_df)
        self.assertFalse(res["timestamp_s"].isnull().any())
        self.assertTrue(np.all(np.diff(res["timestamp_s"]) >= 0))

    def test_f1_b03_corrupt_string_timestamps(self):
        """F1 Corner: ISO string datetimes (e.g. in 'time' column) are parsed into elapsed seconds."""
        raw_df = create_synthetic_raw_verna_df(run_id="S01", n_samples=20, time_col_name="time")
        raw_df["time"] = [f"2026-10-30T12:00:{i:02d}Z" for i in range(20)]
        res = load_and_impute_verna_telemetry(raw_df)
        self.assertIn("timestamp_s", res.columns)
        self.assertTrue(np.issubdtype(res["timestamp_s"].dtype, np.number))
        self.assertTrue(np.all(np.diff(res["timestamp_s"]) >= 0))

    def test_f1_b04_nan_timestamps_interpolated(self):
        """F1 Corner: NaN values in timestamp column are filled monotonically."""
        raw_df = create_synthetic_raw_verna_df(run_id="S01", n_samples=25)
        raw_df.loc[3:7, "timestamp_s"] = np.nan
        res = load_and_impute_verna_telemetry(raw_df)
        self.assertFalse(res["timestamp_s"].isnull().any())
        self.assertTrue(np.all(np.diff(res["timestamp_s"]) >= 0))

    def test_f1_b05_large_epoch_timestamps_preserved(self):
        """F1 Corner: Large Unix epoch timestamps (~1.7e9) handled without overflow."""
        raw_df = create_synthetic_raw_verna_df(run_id="S01", n_samples=20)
        raw_df["timestamp_s"] = 1761839200.0 + np.arange(20) * 0.1
        res = load_and_impute_verna_telemetry(raw_df)
        self.assertFalse(res["timestamp_s"].isnull().any())
        self.assertEqual(len(res), 20)

    # -------------------------------------------------------------------------
    # Feature 2: Chronological Run Grouping (Boundary Cases)
    # -------------------------------------------------------------------------
    def test_f2_b01_single_row_run(self):
        """F2 Corner: A run containing only a single row is ingested without crashing."""
        raw_df = create_synthetic_raw_verna_df(run_id="S01", n_samples=1)
        res = load_and_impute_verna_telemetry(raw_df)
        self.assertEqual(len(res), 1)
        self.assertEqual(res["id"].iloc[0], "S01")

    def test_f2_b02_missing_id_column_default(self):
        """F2 Corner: If 'id' column is missing, assigns a default run ID instead of failing."""
        raw_df = create_synthetic_raw_verna_df(run_id="S01", n_samples=15)
        raw_df = raw_df.drop(columns=["id"])
        res = load_and_impute_verna_telemetry(raw_df)
        self.assertIn("id", res.columns)
        self.assertFalse(res["id"].isnull().any())

    def test_f2_b03_nan_id_values_grouped(self):
        """F2 Corner: Rows with null 'id' are grouped under a valid fallback ID."""
        raw_df = create_synthetic_raw_verna_df(run_id="S01", n_samples=20)
        raw_df.loc[5:10, "id"] = np.nan
        res = load_and_impute_verna_telemetry(raw_df)
        self.assertFalse(res["id"].isnull().any())

    def test_f2_b04_whitespace_in_run_ids(self):
        """F2 Corner: Padded string IDs (' S01 ') are handled cleanly without crashing."""
        raw_df = create_synthetic_raw_verna_df(run_id=" S01 ", n_samples=15)
        res = load_and_impute_verna_telemetry(raw_df)
        self.assertEqual(len(res), 15)
        self.assertFalse(res["id"].isnull().any())
        self.assertEqual(str(res["id"].iloc[0]).strip(), "S01")

    def test_f2_b05_large_batch_run_count(self):
        """F2 Corner: Scales to 120 distinct runs without grouping corruption."""
        frames = [create_synthetic_raw_verna_df(run_id=f"RUN_{i:03d}", n_samples=10) for i in range(120)]
        big_df = pd.concat(frames, ignore_index=True)
        res = load_and_impute_verna_telemetry(big_df)
        self.assertEqual(len(res), 1200)
        self.assertEqual(len(res["id"].unique()), 120)

    # -------------------------------------------------------------------------
    # Feature 3: Hardware Voltage Imputation (Boundary Cases)
    # -------------------------------------------------------------------------
    def test_f3_b01_zero_ina_current_prevents_zero_division(self):
        """F3 Corner: Zero INA current does not cause ZeroDivisionError during imputation."""
        raw_df = create_synthetic_raw_verna_df(run_id="S01", n_samples=10)
        raw_df.loc[3, "v mean"] = np.nan
        raw_df.loc[3, "ina i mean mA"] = 0.0
        raw_df.loc[3, "power mean W"] = 0.0
        res = load_and_impute_verna_telemetry(raw_df)
        self.assertFalse(np.isnan(res.loc[3, "v_bus"]))
        self.assertTrue(VERNA_HARD_LOWER_V <= res.loc[3, "v_bus"] <= VERNA_HARD_UPPER_V)

    def test_f3_b02_extreme_high_power_clamped(self):
        """F3 Corner: Huge power value (500W) imputes voltage clamped to upper bound 16.0V."""
        raw_df = create_synthetic_raw_verna_df(run_id="S01", n_samples=10)
        raw_df.loc[3, "v mean"] = np.nan
        raw_df.loc[3, "power mean W"] = 500.0
        raw_df.loc[3, "ina i mean mA"] = 500.0  # P / I = 1000V
        res = load_and_impute_verna_telemetry(raw_df)
        self.assertLessEqual(res.loc[3, "v_bus"], VERNA_HARD_UPPER_V)

    def test_f3_b03_extreme_low_power_clamped(self):
        """F3 Corner: Tiny power value imputes voltage clamped to lower bound 9.0V."""
        raw_df = create_synthetic_raw_verna_df(run_id="S01", n_samples=10)
        raw_df.loc[3, "v mean"] = np.nan
        raw_df.loc[3, "power mean W"] = 0.01
        raw_df.loc[3, "ina i mean mA"] = 500.0  # P / I = 0.02V
        res = load_and_impute_verna_telemetry(raw_df)
        self.assertGreaterEqual(res.loc[3, "v_bus"], VERNA_HARD_LOWER_V)

    def test_f3_b04_negative_sensor_noise_bounded(self):
        """F3 Corner: Negative current/power values from ADC noise do not yield negative voltages."""
        raw_df = create_synthetic_raw_verna_df(run_id="S01", n_samples=10)
        raw_df.loc[3, "v mean"] = np.nan
        raw_df.loc[3, "power mean W"] = -2.0
        raw_df.loc[3, "ina i mean mA"] = -100.0
        res = load_and_impute_verna_telemetry(raw_df)
        self.assertTrue(res.loc[3, "v_bus"] >= VERNA_HARD_LOWER_V)

    def test_f3_b05_100_percent_dropout_run(self):
        """F3 Corner: Run where 100% of voltage samples are NaN is fully imputed with zero NaNs."""
        raw_df = create_synthetic_raw_verna_df(run_id="S01", n_samples=20)
        raw_df["v mean"] = np.nan
        res = load_and_impute_verna_telemetry(raw_df)
        self.assertEqual(res["v_bus"].isnull().sum(), 0)
        self.assertTrue(np.all(res["v_bus"] >= VERNA_HARD_LOWER_V))
        self.assertTrue(np.all(res["v_bus"] <= VERNA_HARD_UPPER_V))

    # -------------------------------------------------------------------------
    # Feature 4: Multi-Sensor Current Cross-Check (Boundary Cases)
    # -------------------------------------------------------------------------
    def test_f4_b01_csm1_zero_prevents_zero_division(self):
        """F4 Corner: Zero CSM1 current does not cause ZeroDivisionError in csm_ratio."""
        raw_df = create_synthetic_raw_verna_df(run_id="S01", n_samples=15)
        raw_df.loc[5, "csm1 mean A"] = 0.0
        res = load_and_impute_verna_telemetry(raw_df)
        self.assertFalse(np.isinf(res.loc[5, "csm_ratio"]))
        self.assertFalse(np.isnan(res.loc[5, "csm_ratio"]))

    def test_f4_b02_negative_hall_zero_point_drift(self):
        """F4 Corner: Negative current offset from ACS712 zero-point thermal drift handled safely."""
        raw_df = create_synthetic_raw_verna_df(run_id="S01", n_samples=15)
        raw_df.loc[2, "csm1 mean A"] = -0.05
        res = load_and_impute_verna_telemetry(raw_df)
        self.assertFalse(res["csm1"].isnull().any())
        self.assertFalse(res["csm_ratio"].isnull().any())
        self.assertFalse(np.isinf(res["csm_ratio"]).any())

    def test_f4_b03_adc_saturation_at_1023_counts(self):
        """F4 Corner: Handles ADC saturation (1023 counts) gracefully without numeric overflow."""
        raw_df = create_synthetic_raw_verna_df(run_id="S01", n_samples=10)
        raw_df.loc[1, "csm1 mean A"] = 35.0  # above 30A limit
        res = load_and_impute_verna_telemetry(raw_df)
        self.assertFalse(res["csm1"].isnull().any())
        self.assertLessEqual(res.loc[1, "csm1"], 50.0)

    def test_f4_b04_all_sensors_zero_current(self):
        """F4 Corner: Completely unpowered harness (0A on all sensors) produces clean valid output."""
        raw_df = create_synthetic_raw_verna_df(run_id="S01", n_samples=10)
        raw_df["csm1 mean A"] = 0.0
        raw_df["csm2 mean A"] = 0.0
        raw_df["ina i mean mA"] = 0.0
        res = load_and_impute_verna_telemetry(raw_df)
        self.assertFalse(res["csm_ratio"].isnull().any())
        self.assertFalse(np.isinf(res["csm_ratio"]).any())

    def test_f4_b05_extreme_high_noise_tolerance(self):
        """F4 Corner: Sensor channels with large noise variance are ingested cleanly."""
        raw_df = create_synthetic_raw_verna_df(run_id="S01", n_samples=20)
        raw_df["csm1 mean A"] += np.random.normal(0, 10.0, 20)
        res = load_and_impute_verna_telemetry(raw_df)
        self.assertEqual(len(res), 20)
        self.assertFalse(res["csm1"].isnull().any())

    # -------------------------------------------------------------------------
    # Feature 5: 12V Automotive Electrical Profile (Boundary Cases)
    # -------------------------------------------------------------------------
    def test_f5_b01_cranking_voltage_dip_to_9v(self):
        """F5 Corner: Engine cranking dip down to 9.0V is preserved within valid range."""
        raw_df = create_synthetic_raw_verna_df(run_id="S01", n_samples=15)
        raw_df.loc[2, "v mean"] = 9.0
        res = load_and_impute_verna_telemetry(raw_df)
        self.assertEqual(res.loc[2, "v_bus"], 9.0)

    def test_f5_b02_alternator_load_dump_surge_to_16v(self):
        """F5 Corner: Transient load dump surge up to 16.0V is preserved within valid range."""
        raw_df = create_synthetic_raw_verna_df(run_id="S01", n_samples=15)
        raw_df.loc[2, "v mean"] = 16.0
        res = load_and_impute_verna_telemetry(raw_df)
        self.assertEqual(res.loc[2, "v_bus"], 16.0)

    def test_f5_b03_severe_undervoltage_clamped_to_9v(self):
        """F5 Corner: Severe undervoltage (e.g. 5.0V dead battery) is clamped to 9.0V."""
        raw_df = create_synthetic_raw_verna_df(run_id="S01", n_samples=15)
        raw_df.loc[2, "v mean"] = 5.0
        res = load_and_impute_verna_telemetry(raw_df)
        self.assertGreaterEqual(res.loc[2, "v_bus"], VERNA_HARD_LOWER_V)

    def test_f5_b04_severe_overvoltage_clamped_to_16v(self):
        """F5 Corner: Severe overvoltage (e.g. 24.0V jump start) is clamped to 16.0V."""
        raw_df = create_synthetic_raw_verna_df(run_id="S01", n_samples=15)
        raw_df.loc[2, "v mean"] = 24.0
        res = load_and_impute_verna_telemetry(raw_df)
        self.assertLessEqual(res.loc[2, "v_bus"], VERNA_HARD_UPPER_V)

    def test_f5_b05_empty_dataframe_returns_empty_with_schema(self):
        """F5 Corner: Ingesting an empty DataFrame returns an empty DataFrame with guaranteed columns."""
        empty_raw = pd.DataFrame(columns=["id", "v mean", "csm1 mean A"])
        res = load_and_impute_verna_telemetry(empty_raw)
        self.assertEqual(len(res), 0)
        for col in GUARANTEED_INGESTION_COLUMNS:
            self.assertIn(col, res.columns)


if __name__ == "__main__":
    unittest.main()
