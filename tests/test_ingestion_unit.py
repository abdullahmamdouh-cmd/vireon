"""
Unit tests for src/ingestion.py.
Verifies Hyundai Verna 2007 (12V) data ingestion, timestamp resolution,
physics-based voltage imputation (V = P / I_INA), Ohm's law fallback,
sensor cross-checks, and canonical output guarantees.
"""

from pathlib import Path
import time
import numpy as np
import pandas as pd
import pytest

from src.ingestion import (
    CANONICAL_COLUMNS,
    DEFAULT_DT,
    NOMINAL_VOLTAGE_12V,
    VOLTAGE_MAX_BOUND,
    VOLTAGE_MIN_BOUND,
    _extract_channel_series,
    _find_column,
    cross_check_currents,
    impute_missing_voltages,
    load_and_impute_verna_telemetry,
    resolve_id_column,
    resolve_timestamp_column,
    validate_12v_automotive_profile,
)

SAMPLE_CSV_PATH = Path(r"C:\Users\abdel\Downloads\verna 2007.csv")
ALIAS_CSV_PATH = Path(r"C:\Users\abdel\Downloads\verna2007.csv")


# -----------------------------------------------------------------------------
# 1. Tests against Real Verna 2007 CSV Telemetry
# -----------------------------------------------------------------------------

def test_load_real_verna_csv_preserves_all_rows():
    """Verify loading real verna 2007.csv preserves all 20 rows without dropping any."""
    assert SAMPLE_CSV_PATH.exists() or ALIAS_CSV_PATH.exists(), f"Missing required file: {SAMPLE_CSV_PATH}"
    df = load_and_impute_verna_telemetry(SAMPLE_CSV_PATH)

    # Must preserve exactly 20 rows
    assert len(df) == 20
    # Must contain all canonical columns
    for col in CANONICAL_COLUMNS:
        assert col in df.columns, f"Missing canonical column '{col}'"
    # Zero nulls across canonical columns
    assert not df[CANONICAL_COLUMNS].isna().any().any()


def test_alias_path_resolution():
    """Verify path alias resolution between 'verna2007.csv' and 'verna 2007.csv'."""
    df = load_and_impute_verna_telemetry(ALIAS_CSV_PATH)
    assert len(df) == 20
    assert not df[CANONICAL_COLUMNS].isna().any().any()


def test_real_verna_voltage_imputation_values():
    """
    Verify physics-based imputation (V = P / I_INA) on the 4 dropout rows
    (S04, S10, S14, S16) reproduces exact expected physical values.
    """
    df = load_and_impute_verna_telemetry(SAMPLE_CSV_PATH)

    # Check S04: power ~ 6.1325 W, ina_i ~ 461.8677 mA -> V ~ 13.2776 V
    s04 = df[df["id"] == "S04"].iloc[0]
    expected_s04_v = 6.1325 / (461.8677 / 1000.0)
    assert np.isclose(s04["v_bus"], expected_s04_v, atol=1e-3)
    assert 13.0 <= s04["v_bus"] <= 13.5

    # Check S10: power ~ 4.5552 W, ina_i ~ 337.6596 mA -> V ~ 13.4905 V
    s10 = df[df["id"] == "S10"].iloc[0]
    expected_s10_v = 4.5552 / (337.6596 / 1000.0)
    assert np.isclose(s10["v_bus"], expected_s10_v, atol=1e-3)
    assert 13.2 <= s10["v_bus"] <= 13.8

    # Check S14: power ~ 15.0063 W, ina_i ~ 1336.4788 mA -> V ~ 11.2282 V (cranking sag)
    s14 = df[df["id"] == "S14"].iloc[0]
    expected_s14_v = 15.0063 / (1336.4788 / 1000.0)
    assert np.isclose(s14["v_bus"], expected_s14_v, atol=1e-3)
    assert 11.0 <= s14["v_bus"] <= 11.5

    # Check S16: power ~ 8.4941 W, ina_i ~ 642.3263 mA -> V ~ 13.2240 V
    s16 = df[df["id"] == "S16"].iloc[0]
    expected_s16_v = 8.4941 / (642.3263 / 1000.0)
    assert np.isclose(s16["v_bus"], expected_s16_v, atol=1e-3)
    assert 13.0 <= s16["v_bus"] <= 13.5


def test_real_verna_secondary_voltage_stats_reconstruction():
    """Verify secondary statistics ('v min', 'v max', 'v std') are reconstructed for dropout rows."""
    df = load_and_impute_verna_telemetry(SAMPLE_CSV_PATH)

    for s_id in ["S04", "S10", "S14", "S16"]:
        row = df[df["id"] == s_id].iloc[0]
        assert not pd.isna(row["v min"])
        assert not pd.isna(row["v max"])
        assert not pd.isna(row["v std"])
        assert row["v min"] < row["v_bus"] < row["v max"]
        assert row["v std"] > 0.0


def test_real_verna_profile_validation():
    """Verify 12V automotive profile validation on the real dataset."""
    df = load_and_impute_verna_telemetry(SAMPLE_CSV_PATH)
    profile = validate_12v_automotive_profile(df)

    assert profile["all_bounded"] is True
    assert profile["profile_pass"] is True
    assert 13.0 <= profile["mean_voltage_v"] <= 14.0
    assert profile["min_voltage_v"] >= VOLTAGE_MIN_BOUND
    assert profile["max_voltage_v"] <= VOLTAGE_MAX_BOUND


# -----------------------------------------------------------------------------
# 2. Tests for Timestamp Resolution and Chronological Ordering
# -----------------------------------------------------------------------------

def test_timestamp_auto_detection_with_existing_numeric_column():
    """Verify auto-detection of existing timestamp column across candidate names."""
    for ts_name in ["timestamp", "time", "Time", "timestamp_s", "t", "ts"]:
        raw_df = pd.DataFrame({
            "id": ["RUN_1", "RUN_1", "RUN_1"],
            ts_name: [0.0, 0.5, 1.0],
            "v_bus": [13.5, 13.6, 13.7],
        })
        res_df, col_used = resolve_timestamp_column(raw_df)
        assert col_used == "timestamp_s"
        assert np.allclose(res_df["timestamp_s"].values, [0.0, 0.5, 1.0])


def test_timestamp_datetime_conversion():
    """Verify datetime timestamp columns are converted to elapsed seconds."""
    raw_df = pd.DataFrame({
        "id": ["RUN_1", "RUN_1", "RUN_1"],
        "datetime": ["2026-10-30 10:00:00", "2026-10-30 10:00:05", "2026-10-30 10:00:15"],
        "v_bus": [13.5, 13.6, 13.7],
    })
    res_df, col_used = resolve_timestamp_column(raw_df)
    assert col_used == "timestamp_s"
    assert np.allclose(res_df["timestamp_s"].values, [0.0, 5.0, 15.0])


def test_timestamp_synthetic_fallback_per_run():
    """Verify synthetic timestamp generation when no timestamp column is present."""
    raw_df = pd.DataFrame({
        "id": ["RUN_A", "RUN_A", "RUN_B", "RUN_B", "RUN_B"],
        "v_bus": [13.5, 13.6, 13.7, 13.8, 13.9],
    })
    dt = 0.04  # 25 Hz
    res_df, col_used = resolve_timestamp_column(raw_df, default_dt=dt)
    assert col_used == "timestamp_s"

    # Check RUN_A: 2 samples -> [0.0, 0.04]
    a_ts = res_df[res_df["id"] == "RUN_A"]["timestamp_s"].values
    assert np.allclose(a_ts, [0.0, 0.04])

    # Check RUN_B: 3 samples -> [0.0, 0.04, 0.08]
    b_ts = res_df[res_df["id"] == "RUN_B"]["timestamp_s"].values
    assert np.allclose(b_ts, [0.0, 0.04, 0.08])


def test_chronological_sorting_interleaved_runs():
    """Verify input records are strictly sorted by run id and timestamp sequentially."""
    raw_df = pd.DataFrame({
        "id": ["R2", "R1", "R2", "R1"],
        "time": [1.0, 2.0, 0.0, 1.0],
        "v_bus": [13.2, 13.5, 13.1, 13.4],
        "csm1": [10.0, 10.0, 10.0, 10.0],
        "csm2": [6.0, 6.0, 6.0, 6.0],
    })
    result = load_and_impute_verna_telemetry(raw_df)

    # First rows must be R1 sorted by timestamp [1.0, 2.0]
    # Followed by R2 sorted by timestamp [0.0, 1.0]
    expected_ids = ["R1", "R1", "R2", "R2"]
    expected_times = [1.0, 2.0, 0.0, 1.0]
    assert result["id"].tolist() == expected_ids
    assert result["timestamp_s"].tolist() == expected_times


# -----------------------------------------------------------------------------
# 3. Tests for Multi-Tier Physics Imputation
# -----------------------------------------------------------------------------

def test_imputation_tier1_primary_power_over_current():
    """Tier 1: Verify V = P / I_INA when I_INA > 0.010 A and P > 0."""
    df = pd.DataFrame({
        "id": ["R1"],
        "v_bus": [np.nan],
        "ina_i": [0.500],   # 0.5 A
        "power_w": [6.80],  # 6.8 W -> V = 13.6 V
        "csm1": [10.0],
        "csm2": [6.0],
    })
    imputed = impute_missing_voltages(df)
    assert np.isclose(imputed["v_bus"].iloc[0], 13.6, atol=1e-3)


def test_imputation_zero_voltage_dropout():
    """Verify unphysical zero voltage (e.g. sensor dropout 0.0V) is treated as missing and imputed."""
    df = pd.DataFrame({
        "id": ["R1"],
        "v_bus": [0.0],
        "ina_i": [0.500],
        "power_w": [6.85],  # 6.85 / 0.5 = 13.7 V
        "csm1": [10.0],
        "csm2": [6.0],
    })
    imputed = impute_missing_voltages(df)
    assert np.isclose(imputed["v_bus"].iloc[0], 13.7, atol=1e-3)


def test_imputation_tier2_ohms_law_fallback():
    """Tier 2: Verify Ohm's law fallback V = I_CSM1 * R_load when INA current/power missing."""
    df = pd.DataFrame({
        "id": ["R1"],
        "v_bus": [np.nan],
        "ina_i": [0.0],      # Missing / zero INA current
        "power_w": [0.0],    # Missing / zero power
        "csm1": [8.0],       # 8.0 A
        "csm2": [5.0],
        "R median ohm": [1.65],  # 1.65 ohm -> V = 8 * 1.65 = 13.2 V
    })
    imputed = impute_missing_voltages(df)
    assert np.isclose(imputed["v_bus"].iloc[0], 13.2, atol=1e-3)


def test_imputation_tier3_run_median_fallback():
    """Tier 3: Verify run-level median fallback when INA and CSM1/R are missing."""
    df = pd.DataFrame({
        "id": ["R1", "R1", "R1"],
        "v_bus": [13.4, np.nan, 13.8],  # Median = 13.6 V
        "ina_i": [0.0, 0.0, 0.0],
        "power_w": [0.0, 0.0, 0.0],
        "csm1": [0.0, 0.0, 0.0],
        "csm2": [0.0, 0.0, 0.0],
    })
    imputed = impute_missing_voltages(df)
    assert np.isclose(imputed["v_bus"].iloc[1], 13.6, atol=1e-3)


def test_imputation_tier4_global_nominal_fallback():
    """Tier 4: Verify vehicle global nominal default (13.6649 V) when all telemetry missing."""
    df = pd.DataFrame({
        "id": ["R1"],
        "v_bus": [np.nan],
        "ina_i": [0.0],
        "power_w": [0.0],
        "csm1": [0.0],
        "csm2": [0.0],
    })
    imputed = impute_missing_voltages(df)
    assert np.isclose(imputed["v_bus"].iloc[0], NOMINAL_VOLTAGE_12V, atol=1e-3)


def test_imputation_bounds_clipping():
    """Verify physical plausibility bounds [9.0 V, 16.0 V] strictly clip extreme values."""
    df = pd.DataFrame({
        "id": ["R1", "R2"],
        "v_bus": [np.nan, np.nan],
        "ina_i": [0.100, 0.100],
        # Row 0: P = 0.5 W -> V = 5.0 V (< 9.0 V) -> clips to 9.0 V
        # Row 1: P = 2.0 W -> V = 20.0 V (> 16.0 V) -> clips to 16.0 V
        "power_w": [0.50, 2.00],
        "csm1": [10.0, 10.0],
        "csm2": [6.0, 6.0],
    })
    imputed = impute_missing_voltages(df)
    assert imputed["v_bus"].iloc[0] == VOLTAGE_MIN_BOUND
    assert imputed["v_bus"].iloc[1] == VOLTAGE_MAX_BOUND


# -----------------------------------------------------------------------------
# 4. Tests for Current Cross-Checks and Imbalance
# -----------------------------------------------------------------------------

def test_current_cross_checks_and_ratio():
    """Verify csm_ratio and normalized branch imbalance index calculations."""
    df = pd.DataFrame({
        "id": ["R1", "R2"],
        "timestamp_s": [0.0, 1.0],
        "v_bus": [13.5, 13.5],
        "csm1": [10.0, 20.0],
        "csm2": [5.0, 5.0],
        "ina_i": [0.5, 0.5],
        "power_w": [6.75, 6.75],
        "temp_c": [45.0, 50.0],
        "dropout_frac": [0.0, 0.0],
    })
    result = cross_check_currents(df)

    # R1: csm_ratio = 5.0 / 10.0 = 0.50
    # imbalance = |10 - 5| / (10 + 5 + 0.01) = 5 / 15.01 ~ 0.3331
    assert np.isclose(result["csm_ratio"].iloc[0], 0.50, atol=1e-3)
    expected_imb_0 = 5.0 / 15.01
    assert np.isclose(result["csm_imbalance"].iloc[0], expected_imb_0, atol=1e-3)

    # R2: csm_ratio = 5.0 / 20.0 = 0.25 (asymmetric load / partial short branch 1)
    assert np.isclose(result["csm_ratio"].iloc[1], 0.25, atol=1e-3)


def test_zero_csm1_clamping_prevents_division_by_zero():
    """Verify zero or near-zero CSM1 does not produce inf or NaN in csm_ratio."""
    df = pd.DataFrame({
        "id": ["R1"],
        "timestamp_s": [0.0],
        "v_bus": [13.5],
        "csm1": [0.0],   # Clamped to 0.01
        "csm2": [5.0],
        "ina_i": [0.5],
        "power_w": [6.75],
        "temp_c": [45.0],
        "dropout_frac": [0.0],
    })
    result = cross_check_currents(df)
    assert not np.isnan(result["csm_ratio"].iloc[0])
    assert not np.isinf(result["csm_ratio"].iloc[0])
    assert np.isclose(result["csm_ratio"].iloc[0], 5.0 / 0.01, atol=1e-3)


def test_current_cross_checks_fill_missing_currents():
    """Verify missing current values are filled using group medians and defaults."""
    df = pd.DataFrame({
        "id": ["R1", "R1"],
        "timestamp_s": [0.0, 1.0],
        "v_bus": [13.5, 13.5],
        "csm1": [12.0, np.nan],
        "csm2": [np.nan, 7.0],
        "ina_i": [np.nan, 0.45],
        "power_w": [np.nan, 6.0],
    })
    result = cross_check_currents(df)
    assert not result["csm1"].isna().any()
    assert not result["csm2"].isna().any()
    assert not result["ina_i"].isna().any()
    assert not result["power_w"].isna().any()
    assert result["csm1"].iloc[1] == 12.0  # Filled from group median


# -----------------------------------------------------------------------------
# 5. Tests for Canonical Column Outputs, Fallback Names, and Type Safety
# -----------------------------------------------------------------------------

def test_canonical_columns_and_data_types():
    """Verify all 10 canonical columns are present, non-null, and have correct data types."""
    raw_df = pd.DataFrame({
        "id": [1, 2],
        "time": [0.0, 0.1],
        "v mean": [13.5, np.nan],
        "csm1 mean A": [10.0, 12.0],
        "csm2 mean A": [6.0, 7.0],
        "ina i mean mA": [500.0, 600.0],  # In mA -> should convert to 0.5, 0.6 A
        "power mean W": [6.75, 8.10],
        "temp mean C": [40.0, 42.0],
        "dropout frac": [0.0, 0.01],
    })
    result = load_and_impute_verna_telemetry(raw_df)

    for col in CANONICAL_COLUMNS:
        assert col in result.columns
        assert not result[col].isna().any()

    assert result["id"].dtype == object or result["id"].dtype == "string"
    for col in CANONICAL_COLUMNS[1:]:
        assert result[col].dtype == np.float64

    # Check that mA was converted to A
    assert np.isclose(result["ina_i"].iloc[0], 0.5, atol=1e-3)
    assert np.isclose(result["ina_i"].iloc[1], 0.6, atol=1e-3)


def test_id_resolver_variants():
    """Verify run identifier resolution across candidate names."""
    for id_col_name in ["run_id", "session_id", "run", "session"]:
        raw_df = pd.DataFrame({
            id_col_name: ["RUN_42"],
            "v_bus": [13.5],
            "csm1": [10.0],
            "csm2": [6.0],
            "ina_i": [0.5],
            "power_w": [6.75],
        })
        res_df, col_name = resolve_id_column(raw_df)
        assert col_name == "id"
        assert res_df["id"].iloc[0] == "RUN_42"


def test_id_resolver_missing_creates_default():
    """Verify missing run identifier creates default 'S01'."""
    raw_df = pd.DataFrame({
        "v_bus": [13.5],
        "csm1": [10.0],
        "csm2": [6.0],
    })
    res_df, col_name = resolve_id_column(raw_df, default_id="S01")
    assert col_name == "id"
    assert res_df["id"].iloc[0] == "S01"


def test_power_mw_conversion():
    """Verify power column in mW is converted to W."""
    raw_df = pd.DataFrame({
        "id": ["R1"],
        "timestamp_s": [0.0],
        "v_bus": [13.5],
        "power_mW": [6750.0],  # 6750 mW -> 6.75 W
        "csm1": [10.0],
        "csm2": [6.0],
    })
    res = load_and_impute_verna_telemetry(raw_df)
    assert np.isclose(res["power_w"].iloc[0], 6.75, atol=1e-2)


def test_empty_dataframe_returns_empty_canonical_structure():
    """Verify passing an empty dataframe returns an empty dataframe with canonical columns."""
    empty_df = pd.DataFrame()
    result = load_and_impute_verna_telemetry(empty_df)
    assert result.empty
    assert list(result.columns) == CANONICAL_COLUMNS


def test_file_not_found_raises_error():
    """Verify non-existent file path raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_and_impute_verna_telemetry("non_existent_file_path_12345.csv")


def test_invalid_data_type_raises_type_error():
    """Verify invalid input data type raises TypeError."""
    with pytest.raises(TypeError):
        load_and_impute_verna_telemetry(12345)  # type: ignore


def test_validate_12v_missing_vbus_raises_value_error():
    """Verify validate_12v_automotive_profile raises ValueError if v_bus is missing."""
    df_no_v = pd.DataFrame({"csm1": [10.0]})
    with pytest.raises(ValueError, match="v_bus"):
        validate_12v_automotive_profile(df_no_v)


# -----------------------------------------------------------------------------
# 6. Comprehensive Remediation Tests for M1 Edge Cases & Performance
# -----------------------------------------------------------------------------

def test_144k_throughput_under_2_seconds():
    """Verify ingestion of 144,000 rows with 20% dropouts completes in < 2.0 seconds."""
    n_rows = 144_000
    n_runs = 100
    rng = np.random.default_rng(42)

    run_ids = [f"RUN_{i:03d}" for i in range(n_runs)]
    interleaved_ids = rng.choice(run_ids, size=n_rows)
    timestamps = rng.uniform(0, 1000, size=n_rows)

    csm1 = rng.normal(10.0, 1.5, size=n_rows)
    csm2 = rng.normal(6.0, 1.0, size=n_rows)
    ina_i_ma = rng.normal(520.0, 50.0, size=n_rows)
    power_w = rng.normal(7.0, 0.8, size=n_rows)
    v_bus = rng.normal(13.66, 0.3, size=n_rows)

    # 20% voltage dropouts
    dropout_idx = rng.choice(n_rows, size=int(n_rows * 0.20), replace=False)
    v_bus[dropout_idx] = np.nan

    # 15% INA dropouts (forcing fallback to Ohm's law / medians)
    ina_drop_idx = rng.choice(n_rows, size=int(n_rows * 0.15), replace=False)
    ina_i_ma[ina_drop_idx] = 0.0
    power_w[ina_drop_idx] = 0.0

    df_144k = pd.DataFrame({
        "id": interleaved_ids,
        "time": timestamps,
        "v mean": v_bus,
        "csm1 mean A": csm1,
        "csm2 mean A": csm2,
        "ina i mean mA": ina_i_ma,
        "power mean W": power_w,
        "temp mean C": 50.0,
        "dropout frac": 0.0,
        "R median ohm": 1.366,
    })

    t0 = time.perf_counter()
    res = load_and_impute_verna_telemetry(df_144k)
    elapsed = time.perf_counter() - t0

    assert elapsed < 2.0, f"144k ingestion took {elapsed:.3f}s (exceeded 2.0s SLA)"
    assert len(res) == 144_000
    for col in CANONICAL_COLUMNS:
        assert col in res.columns
        assert not res[col].isna().any(), f"NaN found in canonical column {col}"
    assert res["v_bus"].min() >= VOLTAGE_MIN_BOUND
    assert res["v_bus"].max() <= VOLTAGE_MAX_BOUND


def test_negative_sensor_drift_and_idle_branch_ratio():
    """Verify negative current drift from ACS712 sensors does not produce division by zero, NaN, or Inf."""
    df = pd.DataFrame({
        "id": ["R1", "R1", "R1"],
        "timestamp_s": [0.0, 1.0, 2.0],
        "v_bus": [13.5, 13.5, 13.5],
        # Row 0: balanced negative drift near zero (-0.005, -0.005) -> denom clamped, imbalance=0.0, ratio=1.0
        # Row 1: asymmetric drift (-0.02, 0.01) -> denom clamped, imbalance=1.0, finite ratio
        # Row 2: negative drift (-0.01, 0.0) -> denom clamped, imbalance=1.0
        "csm1": [-0.005, -0.02, -0.01],
        "csm2": [-0.005, 0.01, 0.0],
        "ina_i": [0.5, 0.5, 0.5],
        "power_w": [6.75, 6.75, 6.75],
    })
    res = cross_check_currents(df)

    # Imbalance checks
    assert not res["csm_imbalance"].isna().any(), "NaN found in csm_imbalance"
    assert not np.isinf(res["csm_imbalance"].values).any(), "Inf found in csm_imbalance"
    assert (res["csm_imbalance"] >= 0.0).all(), "Negative value found in csm_imbalance"
    assert np.isclose(res["csm_imbalance"].iloc[0], 0.0, atol=1e-4)
    assert np.isclose(res["csm_imbalance"].iloc[1], 1.0, atol=1e-4)

    # Branch ratio checks
    assert not res["csm_ratio"].isna().any(), "NaN found in csm_ratio"
    assert not np.isinf(res["csm_ratio"].values).any(), "Inf found in csm_ratio"
    assert np.isclose(res["csm_ratio"].iloc[0], 1.0, atol=1e-3)  # Both branches idle -> balanced 1.0


def test_timestamp_s_column_with_iso_strings():
    """Verify column already named 'timestamp_s' containing ISO strings is parsed into numeric seconds."""
    df = pd.DataFrame({
        "id": ["RUN_1", "RUN_1", "RUN_1"],
        "timestamp_s": ["2026-10-30T10:00:00Z", "2026-10-30T10:00:05Z", "2026-10-30T10:00:15Z"],
        "v_bus": [13.5, 13.6, 13.7],
        "csm1": [10.0, 10.0, 10.0],
        "csm2": [6.0, 6.0, 6.0],
    })
    res_df, col_used = resolve_timestamp_column(df)
    assert col_used == "timestamp_s"
    assert res_df["timestamp_s"].dtype == np.float64
    assert np.allclose(res_df["timestamp_s"].values, [0.0, 5.0, 15.0])

    # Also verify full load_and_impute_verna_telemetry pipeline
    full_res = load_and_impute_verna_telemetry(df)
    assert full_res["timestamp_s"].dtype == np.float64
    assert np.allclose(full_res["timestamp_s"].values, [0.0, 5.0, 15.0])


def test_interleaved_runs_timestamp_monotonicity():
    """Verify interleaved run records assign index-aligned timestamps and sort monotonically per run."""
    df = pd.DataFrame({
        "id": ["R1", "R2", "R1", "R2"],
        "datetime": [
            "2026-10-30 10:00:00",
            "2026-10-30 12:00:00",
            "2026-10-30 10:00:08",
            "2026-10-30 12:00:20",
        ],
        "v_bus": [13.4, 13.5, 13.6, 13.7],
        "csm1": [10.0, 10.0, 10.0, 10.0],
        "csm2": [6.0, 6.0, 6.0, 6.0],
    })

    # resolve_timestamp_column must align to original indices
    resolved, _ = resolve_timestamp_column(df)
    assert np.isclose(resolved.loc[0, "timestamp_s"], 0.0)
    assert np.isclose(resolved.loc[1, "timestamp_s"], 0.0)
    assert np.isclose(resolved.loc[2, "timestamp_s"], 8.0)
    assert np.isclose(resolved.loc[3, "timestamp_s"], 20.0)

    # Full pipeline must sort per run and maintain monotonicity
    result = load_and_impute_verna_telemetry(df)
    r1_ts = result[result["id"] == "R1"]["timestamp_s"].values
    r2_ts = result[result["id"] == "R2"]["timestamp_s"].values
    assert np.all(np.diff(r1_ts) >= 0.0)
    assert np.all(np.diff(r2_ts) >= 0.0)
    assert np.allclose(r1_ts, [0.0, 8.0])
    assert np.allclose(r2_ts, [0.0, 20.0])


def test_primary_current_preserved_without_1000x_division():
    """Verify columns like 'primary_current' containing substring 'ma' are not erroneously divided by 1000."""
    df = pd.DataFrame({
        "primary_current": [10.0, 12.5, 25.0],
        "estimator_csm": [8.0, 9.5, 11.0],
        "smart_shunt": [15.0, 16.0, 17.0],
        "ina_i_mA": [500.0, 600.0, 700.0],
        "current_ma": [400.0, 450.0, 500.0],
    })

    # Ampere columns must preserve full magnitude
    s_primary = _extract_channel_series(df, ["primary_current"], default_val=0.0)
    assert np.allclose(s_primary.values, [10.0, 12.5, 25.0])

    s_estimator = _extract_channel_series(df, ["estimator_csm"], default_val=0.0)
    assert np.allclose(s_estimator.values, [8.0, 9.5, 11.0])

    s_shunt = _extract_channel_series(df, ["smart_shunt"], default_val=0.0)
    assert np.allclose(s_shunt.values, [15.0, 16.0, 17.0])

    # Legitimate milliamp columns must be converted to Amperes
    s_ina_ma = _extract_channel_series(df, ["ina_i_mA"], default_val=0.0)
    assert np.allclose(s_ina_ma.values, [0.5, 0.6, 0.7])

    s_curr_ma = _extract_channel_series(df, ["current_ma"], default_val=0.0)
    assert np.allclose(s_curr_ma.values, [0.4, 0.45, 0.5])


def test_integer_and_mixed_column_headers():
    """Verify _find_column and ingestion handle non-string / integer column headers without AttributeError."""
    df_ints = pd.DataFrame(
        [[1, 0.0, 13.5, 10.0, 6.0]],
        columns=[0, 1, "v mean", "csm1", "csm2"],
    )
    # Direct _find_column check
    match = _find_column(df_ints, ["v mean", "voltage"])
    assert match == "v mean"
    assert _find_column(df_ints, ["nonexistent"]) is None

    # Full pipeline check
    res = load_and_impute_verna_telemetry(df_ints)
    assert not res.empty
    assert "v_bus" in res.columns
    assert np.isclose(res["v_bus"].iloc[0], 13.5)


def test_validate_12v_empty_and_nan_guards():
    """Verify validate_12v_automotive_profile handles empty DataFrames and NaN values gracefully."""
    # Empty DataFrame guard
    empty_df = pd.DataFrame(columns=["v_bus"])
    r_empty = validate_12v_automotive_profile(empty_df)
    assert r_empty["n_samples"] == 0
    assert r_empty["all_bounded"] is True
    assert r_empty["profile_pass"] is False
    assert np.isnan(r_empty["mean_voltage_v"])

    # DataFrame with NaNs must fail profile validation (all_bounded = False)
    nan_df = pd.DataFrame({"v_bus": [13.5, np.nan, 13.8]})
    r_nan = validate_12v_automotive_profile(nan_df)
    assert r_nan["n_samples"] == 3
    assert r_nan["nan_count"] == 1
    assert r_nan["all_bounded"] is False
    assert r_nan["profile_pass"] is False
    assert np.isclose(r_nan["mean_voltage_v"], 13.65)

    # DataFrame with all NaNs
    all_nan_df = pd.DataFrame({"v_bus": [np.nan, np.nan]})
    r_all_nan = validate_12v_automotive_profile(all_nan_df)
    assert r_all_nan["n_samples"] == 2
    assert r_all_nan["nan_count"] == 2
    assert r_all_nan["all_bounded"] is False
    assert r_all_nan["profile_pass"] is False
    assert np.isnan(r_all_nan["mean_voltage_v"])


def test_standalone_impute_missing_voltages_raw_telemetry():
    """Verify standalone impute_missing_voltages reconstructs voltages from raw telemetry columns."""
    # S04 telemetry: power ~ 6.1325 W, ina_i ~ 461.8677 mA -> V = 6.1325 / 0.4618677 = 13.2776 V
    raw_df = pd.DataFrame({
        "id": ["S04"],
        "v mean": [np.nan],
        "ina i mean mA": [461.8677],
        "power mean W": [6.1325],
        "csm1 mean A": [10.0],
    })
    imputed = impute_missing_voltages(raw_df)
    expected_v = 6.1325 / (461.8677 / 1000.0)
    assert np.isclose(imputed["v_bus"].iloc[0], expected_v, atol=1e-3)
    assert not np.isclose(imputed["v_bus"].iloc[0], NOMINAL_VOLTAGE_12V, atol=1e-2)

    # Secondary Ohm's law fallback on raw columns: CSM1 * R
    raw_tier2 = pd.DataFrame({
        "id": ["S05"],
        "v mean": [np.nan],
        "ina i mean mA": [0.0],
        "power mean W": [0.0],
        "csm1 mean A": [10.0],
        "R median ohm": [1.35],
    })
    imputed_tier2 = impute_missing_voltages(raw_tier2)
    assert np.isclose(imputed_tier2["v_bus"].iloc[0], 13.5, atol=1e-3)
