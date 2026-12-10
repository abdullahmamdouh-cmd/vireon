"""
Vireon Ingestion & Physics-Based Telemetry Imputation Module.
Refactored for Hyundai Verna 2007 12V Automotive Wiring Harness Architecture.

This module provides data loading, flexible timestamp resolution, sequential chronological
sorting, physics-based voltage reconstruction (V = P / I_INA) with Ohm's law fallback,
multi-sensor current cross-checks, and 12V automotive profile validation.
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

# Canonical output column names guaranteed non-null
CANONICAL_COLUMNS: List[str] = [
    "id",
    "timestamp_s",
    "v_bus",
    "csm1",
    "csm2",
    "csm_ratio",
    "ina_i",
    "temp_c",
    "power_w",
    "dropout_frac",
]

# Supported candidate names for timestamp columns (ordered by priority)
TIMESTAMP_CANDIDATES: List[str] = [
    "timestamp",
    "time",
    "Time",
    "Timestamp",
    "time_s",
    "timestamp_s",
    "t",
    "datetime",
    "DateTime",
    "Date_Time",
    "ts",
]

# Supported candidate names for run identifier columns
ID_CANDIDATES: List[str] = [
    "id",
    "run_id",
    "run",
    "session_id",
    "session",
    "Run",
    "Session",
    "id_col",
]

# Supported candidate names for INA219 current channel (ordered by priority)
INA_I_CANDIDATES: List[str] = [
    "ina_i",
    "ina_i_a",
    "ina i mean mA",
    "ina_i_mA",
    "ina_current",
    "ina_current_a",
]

# Supported candidate names for INA219 power channel (ordered by priority)
POWER_CANDIDATES: List[str] = [
    "power_w",
    "power mean W",
    "power_mean_w",
    "power_mw",
    "power",
    "p_ina",
    "p_w",
]

# Supported candidate names for CSM1 branch current
CSM1_CANDIDATES: List[str] = [
    "csm1",
    "csm1 mean A",
    "csm1_mean_a",
    "csm1_a",
    "i_csm1",
    "current_csm1",
]

# Supported candidate names for voltage channels
VOLTAGE_CANDIDATES: List[str] = [
    "v_bus",
    "v mean",
    "v_mean",
    "voltage",
    "bus_voltage",
    "v",
]

# Supported candidate names for load resistance
RESISTANCE_CANDIDATES: List[str] = [
    "R median ohm",
    "r_median_ohm",
    "r_load",
    "R",
    "resistance",
]

# 12V Hyundai Verna electrical profile constants
NOMINAL_VOLTAGE_12V: float = 13.6649      # Empirical mean from Verna 2007 dataset
VOLTAGE_MIN_BOUND: float = 9.0            # Absolute lower physical plausibility bound
VOLTAGE_MAX_BOUND: float = 16.0           # Absolute upper physical plausibility bound
VOLTAGE_NORMAL_LOW: float = 10.8          # Normal automotive operating minimum (cranking sag)
VOLTAGE_NORMAL_HIGH: float = 15.2         # Normal automotive operating maximum (alternator surge)

DEFAULT_DT: float = 0.1                   # Default synthetic sampling interval (10 Hz)
DEFAULT_V_STD: float = 0.1509             # Mean standard deviation across valid Verna rows


def _find_column(df: pd.DataFrame, candidates: List[str]) -> Optional[Any]:
    """Find the first matching column name from a list of candidates (case-insensitive)."""
    cols_lower = {str(col).lower().strip(): col for col in df.columns}
    for cand in candidates:
        if cand in df.columns:
            return cand
        cand_lower = str(cand).lower().strip()
        if cand_lower in cols_lower:
            return cols_lower[cand_lower]
    return None


def resolve_id_column(df: pd.DataFrame, default_id: str = "S01") -> Tuple[pd.DataFrame, str]:
    """
    Ensure a run identifier column exists and is named 'id'.

    Parameters
    ----------
    df : pd.DataFrame
        Input telemetry dataframe.
    default_id : str, default="S01"
        Fallback identifier if no run id column is detected.

    Returns
    -------
    Tuple[pd.DataFrame, str]
        Updated dataframe and the resolved identifier column name ('id').
    """
    df = df.copy()
    sid_col = _find_column(df, ["sample id", "sample_id"])
    if sid_col is not None:
        df["sample_id"] = df[sid_col].astype(str)

    id_col = _find_column(df, ID_CANDIDATES)
    if id_col is not None:
        if id_col != "id":
            df["id"] = df[id_col].astype(str)
        else:
            df["id"] = df["id"].astype(str)
    elif sid_col is not None:
        # Group consecutive pre-aggregated windows into deterministic run blocks of size 1200
        parsed_num = (
            pd.to_numeric(
                df["sample_id"].str.replace(r"^[^0-9]+", "", regex=True),
                errors="coerce",
            )
            - 1
        )
        if not parsed_num.isna().any() and (parsed_num >= 0).all():
            run_nums = (parsed_num.to_numpy(dtype=np.int64) // 1200) + 1
        else:
            run_nums = (np.arange(len(df), dtype=np.int64) // 1200) + 1
        df["id"] = [f"RUN_{r:03d}" for r in run_nums]
    else:
        df["id"] = default_id
    return df, "id"


def resolve_timestamp_column(
    df: pd.DataFrame,
    default_dt: float = DEFAULT_DT,
    id_col: str = "id",
) -> Tuple[pd.DataFrame, str]:
    """
    Auto-detect timestamp column across variations or generate causal synthetic timestamps.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe with 'id' column already resolved.
    default_dt : float, default=0.1
        Sampling period in seconds for synthetic timestamp generation.
    id_col : str, default="id"
        Run identifier column name.

    Returns
    -------
    Tuple[pd.DataFrame, str]
        Updated dataframe with a numeric float64 'timestamp_s' column and its column name.
    """
    df = df.copy()
    ts_col = _find_column(df, TIMESTAMP_CANDIDATES)

    if ts_col is not None:
        try:
            # If already numeric (float or int), preserve directly as float64
            if df[ts_col].dtype.kind in "iuf":
                df["timestamp_s"] = df[ts_col].astype(np.float64)
            else:
                # Check if it is a datetime64 dtype or string/object representation
                is_dt = pd.api.types.is_datetime64_any_dtype(df[ts_col])
                numeric_ts = None if is_dt else pd.to_numeric(df[ts_col], errors="coerce")
                if numeric_ts is not None and not numeric_ts.isna().all():
                    df["timestamp_s"] = numeric_ts.astype(np.float64)
                else:
                    # Parse as datetime (handles ISO strings, pd.Timestamp, datetime64)
                    dt_ts = pd.to_datetime(df[ts_col], errors="coerce", format="mixed")
                    if not dt_ts.isna().all():
                        # Calculate elapsed seconds from first timestamp per run (index-aligned)
                        df["timestamp_s"] = np.nan
                        for _, group in df.groupby(id_col, sort=False):
                            grp_dt = dt_ts.loc[group.index]
                            min_dt = grp_dt.dropna().min() if not grp_dt.dropna().empty else pd.Timestamp(0)
                            elapsed = (grp_dt - min_dt).dt.total_seconds().fillna(0.0)
                            df.loc[group.index, "timestamp_s"] = elapsed
                    else:
                        if "timestamp_s" in df.columns:
                            df["timestamp_s"] = np.nan
                        ts_col = None
        except Exception:
            if "timestamp_s" in df.columns:
                df["timestamp_s"] = np.nan
            ts_col = None

    if "timestamp_s" not in df.columns or df["timestamp_s"].isna().all():
        # Generate causal synthetic timestamps t = index * default_dt per run id
        df["timestamp_s"] = (
            df.groupby(id_col, sort=False).cumcount().to_numpy(dtype=np.float64) * default_dt
        )

    # Ensure float64 and fill any residual NaNs within timestamp_s
    if df["timestamp_s"].isna().any():
        t_fallback = pd.Series(
            df.groupby(id_col, sort=False).cumcount().to_numpy(dtype=np.float64) * default_dt,
            index=df.index,
        )
        df["timestamp_s"] = df["timestamp_s"].fillna(t_fallback)

    df["timestamp_s"] = df["timestamp_s"].astype(np.float64)
    return df, "timestamp_s"


def _extract_channel_series(
    df: pd.DataFrame,
    candidates: List[str],
    default_val: float,
    is_milliamps: bool = False,
    is_milliwatts: bool = False,
) -> pd.Series:
    """Extract a channel series with candidate name matching and optional unit scaling."""
    col = _find_column(df, candidates)
    if col is not None:
        series = pd.to_numeric(df[col], errors="coerce")
        # Check if unit conversion is needed from column name or values
        col_lower = str(col).lower().strip()
        has_ma_tag = bool(
            re.search(r"\bma\b", col_lower)
            or re.search(r"(?:^|[\s_])ma(?:[\s_]|$)", col_lower)
            or col_lower.endswith("_ma")
            or "mean ma" in col_lower
            or re.search(r"\b(milliamp|milliamps)\b", col_lower)
        )
        has_mw_tag = bool(
            re.search(r"\bmw\b", col_lower)
            or re.search(r"(?:^|[\s_])mw(?:[\s_]|$)", col_lower)
            or col_lower.endswith("_mw")
            or "mean mw" in col_lower
            or re.search(r"\b(milliwatt|milliwatts)\b", col_lower)
        )
        valid_s = series.dropna()
        mean_val = float(valid_s.mean()) if not valid_s.empty else 0.0

        if is_milliamps or has_ma_tag:
            if has_ma_tag or (mean_val > 50.0):
                series = series / 1000.0
        elif is_milliwatts or has_mw_tag:
            if has_mw_tag or (mean_val > 500.0):
                series = series / 1000.0
        return series
    return pd.Series(default_val, index=df.index, dtype=np.float64)


def impute_missing_voltages(
    df: pd.DataFrame,
    id_col: str = "id",
) -> pd.DataFrame:
    """
    Impute missing bus voltages using physics sensor relationships without dropping rows.

    Hierarchy:
    1. Primary: V = P_ina / I_ina_A (when I_ina > 0.010 A and P > 0)
    2. Secondary Fallback: Ohm's law via CSM1: V = I_csm1 * R_load (when I_csm1 > 0.1 A and R > 0.01 ohm)
    3. Tertiary Fallback: Run-level median forward/backward fill
    4. Vehicle Global Default: 13.6649 V (Hyundai Verna nominal 12V profile)
    5. Bounds: Plausibility clipping to [9.0 V, 16.0 V]

    Also reconstructs secondary voltage statistics ('v min', 'v max', 'v std') if present.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe with canonical channels partially mapped.
    id_col : str, default="id"
        Run identifier column name.

    Returns
    -------
    pd.DataFrame
        Dataframe with imputed and bounded 'v_bus'.
    """
    df = df.copy()

    # Identify existing voltage series or initialize with numeric type safety
    if "v_bus" in df.columns:
        v_series = pd.to_numeric(df["v_bus"], errors="coerce")
    else:
        v_series = pd.Series(np.nan, index=df.index, dtype=np.float64)

    orig_v_col = _find_column(df, VOLTAGE_CANDIDATES[1:])
    if orig_v_col is not None and v_series.isna().all():
        v_series = pd.to_numeric(df[orig_v_col], errors="coerce")

    # Extract supporting telemetry channels using channel series extractor
    ina_i_a = _extract_channel_series(df, INA_I_CANDIDATES, default_val=0.0, is_milliamps=True)
    power_w = _extract_channel_series(df, POWER_CANDIDATES, default_val=0.0, is_milliwatts=True)
    csm1_a = _extract_channel_series(df, CSM1_CANDIDATES, default_val=0.0)

    # Load resistance for Ohm's law fallback
    r_col = _find_column(df, RESISTANCE_CANDIDATES)
    if r_col is not None:
        r_raw = pd.to_numeric(df[r_col], errors="coerce")
        sentinel_r = r_raw >= 900.0
        if sentinel_r.any():
            r_raw = r_raw.mask(sentinel_r, np.nan)
            df[r_col] = r_raw
            if "dropout_frac" in df.columns:
                df.loc[sentinel_r, "dropout_frac"] = 1.0
            if "dropout frac" in df.columns:
                df.loc[sentinel_r, "dropout frac"] = 1.0
        r_load = r_raw.fillna(0.0)
    else:
        r_load = pd.Series(0.0, index=df.index, dtype=np.float64)

    # Convert series to fast numpy arrays to avoid pandas indexing overhead in loop
    v_arr = v_series.to_numpy(dtype=np.float64, copy=True)
    p_arr = power_w.to_numpy(dtype=np.float64)
    i_ina_arr = ina_i_a.to_numpy(dtype=np.float64)
    i_csm1_arr = csm1_a.to_numpy(dtype=np.float64)
    r_arr = r_load.to_numpy(dtype=np.float64)

    # Detect rows where voltage is missing, NaN, or non-positive
    missing_mask = np.isnan(v_arr) | (v_arr <= 0.0)

    # Precompute group medians once before the loop (O(N) operation instead of O(N*M))
    resolved_id = id_col if id_col in df.columns else _find_column(df, ID_CANDIDATES)
    run_medians: Dict[Any, float] = {}
    if resolved_id is not None and resolved_id in df.columns:
        valid_mask = ~missing_mask
        if np.any(valid_mask):
            valid_df = pd.DataFrame({resolved_id: df[resolved_id].values[valid_mask], "v": v_arr[valid_mask]})
            run_medians = valid_df.groupby(resolved_id)["v"].median().to_dict()

    id_vals = df[resolved_id].values if (resolved_id is not None and resolved_id in df.columns) else None
    missing_indices = np.where(missing_mask)[0]

    for idx in missing_indices:
        p_val = p_arr[idx]
        i_ina_val = i_ina_arr[idx]
        i_csm1_val = i_csm1_arr[idx]
        r_val = r_arr[idx]

        v_val = np.nan

        # 1. Primary: Physics power-current formula V = P / I_INA
        if i_ina_val > 0.010 and p_val > 0.0:
            v_val = p_val / i_ina_val
        # 2. Secondary Fallback: Ohm's law V = I_CSM1 * R_load
        elif i_csm1_val > 0.100 and r_val > 0.010:
            v_val = i_csm1_val * r_val
        else:
            # 3. Tertiary Fallback: Precomputed group median within run id
            run_id = id_vals[idx] if id_vals is not None else None
            v_val = run_medians.get(run_id, NOMINAL_VOLTAGE_12V)

        # Physical plausibility clipping [9.0 V, 16.0 V]
        if v_val < VOLTAGE_MIN_BOUND:
            v_val = VOLTAGE_MIN_BOUND
        elif v_val > VOLTAGE_MAX_BOUND:
            v_val = VOLTAGE_MAX_BOUND
        v_arr[idx] = v_val

    # Ensure all remaining values (even previously non-missing) are within physical bounds
    v_arr = np.nan_to_num(v_arr, nan=NOMINAL_VOLTAGE_12V)
    v_arr = np.clip(v_arr, VOLTAGE_MIN_BOUND, VOLTAGE_MAX_BOUND)
    df["v_bus"] = v_arr.astype(np.float64)

    # Sync back to original voltage column if present
    if orig_v_col is not None:
        df[orig_v_col] = df["v_bus"]

    # Reconstruct secondary voltage statistics if present in source dataframe
    if "v std" in df.columns:
        df["v std"] = pd.to_numeric(df["v std"], errors="coerce").fillna(DEFAULT_V_STD)
    v_std_series = (
        pd.to_numeric(df["v std"], errors="coerce").fillna(DEFAULT_V_STD)
        if "v std" in df.columns
        else pd.Series(DEFAULT_V_STD, index=df.index, dtype=np.float64)
    )
    v_min_est = pd.Series(
        np.clip(
            df["v_bus"].to_numpy(dtype=np.float64) - 2.5 * v_std_series.to_numpy(dtype=np.float64),
            VOLTAGE_MIN_BOUND,
            VOLTAGE_MAX_BOUND,
        ),
        index=df.index,
    )
    for vmin_col in ("v min", "vmin"):
        if vmin_col in df.columns:
            df[vmin_col] = pd.to_numeric(df[vmin_col], errors="coerce").fillna(v_min_est)
    if "v max" in df.columns:
        v_max_est = pd.Series(
            np.clip(
                df["v_bus"].to_numpy(dtype=np.float64) + 2.5 * v_std_series.to_numpy(dtype=np.float64),
                VOLTAGE_MIN_BOUND,
                VOLTAGE_MAX_BOUND,
            ),
            index=df.index,
        )
        df["v max"] = pd.to_numeric(df["v max"], errors="coerce").fillna(v_max_est)

    return df


def cross_check_currents(df: pd.DataFrame, id_col: str = "id") -> pd.DataFrame:
    """
    Cross-check current measurements across INA219, CSM1, and CSM2 channels.
    Compute branch ratio 'csm_ratio' and normalized branch imbalance index 'csm_imbalance'.

    Parameters
    ----------
    df : pd.DataFrame
        Dataframe containing current channels.
    id_col : str, default="id"
        Run identifier column name.

    Returns
    -------
    pd.DataFrame
        Dataframe with validated currents, 'csm_ratio', and 'csm_imbalance'.
    """
    df = df.copy()

    # Fill any missing values in current channels using run-level medians or physics defaults
    for col, default_val in [("csm1", 10.0), ("csm2", 6.0), ("ina_i", 0.52), ("power_w", 7.0)]:
        if col in df.columns:
            if df[col].isna().any():
                grp_med = df.groupby(id_col)[col].transform("median")
                df[col] = df[col].fillna(grp_med).fillna(default_val)
        else:
            df[col] = default_val
        df[col] = df[col].astype(np.float64)

    # Compute or verify branch ratio csm_ratio = csm2 / max(csm1, 0.01)
    csm1_clamped = np.maximum(df["csm1"].values, 0.01)
    computed_ratio = df["csm2"].values / csm1_clamped
    # When both branches carry negligible idle current (< 0.01 A), branch ratio is balanced (1.0)
    both_idle = (np.abs(df["csm1"].values) < 0.01) & (np.abs(df["csm2"].values) < 0.01)
    computed_ratio = np.where(both_idle, 1.0, computed_ratio)

    if "csm_ratio" in df.columns and not df["csm_ratio"].isna().all():
        df["csm_ratio"] = df["csm_ratio"].fillna(pd.Series(computed_ratio, index=df.index))
    else:
        orig_ratio_col = _find_column(df, ["csm ratio", "csm_ratio", "ratio"])
        if orig_ratio_col is not None:
            existing = pd.to_numeric(df[orig_ratio_col], errors="coerce")
            df["csm_ratio"] = existing.fillna(pd.Series(computed_ratio, index=df.index))
        else:
            df["csm_ratio"] = computed_ratio

    df["csm_ratio"] = df["csm_ratio"].astype(np.float64)

    # Also sync original column name if present
    if "csm ratio" in df.columns:
        df["csm ratio"] = df["csm_ratio"]

    # Compute normalized branch imbalance index: |I1 - I2| / max(|I1| + |I2|, 0.01)
    # Robust denominator clamping prevents division-by-zero, NaN, and Inf under negative sensor drift
    csm1_val = df["csm1"].values
    csm2_val = df["csm2"].values
    denom = np.maximum(np.abs(csm1_val) + np.abs(csm2_val), 0.01)
    imbalance = (np.abs(csm1_val - csm2_val) / denom).astype(np.float64)
    df["csm_imbalance"] = imbalance

    return df


def validate_12v_automotive_profile(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Validate telemetry data against 12V Hyundai Verna automotive operating profile.

    Parameters
    ----------
    df : pd.DataFrame
        Telemetry dataframe with 'v_bus'.

    Returns
    -------
    Dict[str, Any]
        Dictionary of profile statistics and validation pass/fail flags.
    """
    if "v_bus" not in df.columns:
        raise ValueError("DataFrame must contain 'v_bus' column for 12V profile validation.")

    v = pd.to_numeric(df["v_bus"], errors="coerce").to_numpy(dtype=np.float64)
    n_samples = len(v)

    if n_samples == 0:
        return {
            "n_samples": 0,
            "mean_voltage_v": np.nan,
            "min_voltage_v": np.nan,
            "max_voltage_v": np.nan,
            "nominal_target_v": NOMINAL_VOLTAGE_12V,
            "in_normal_range_frac": 0.0,
            "undervoltage_count": 0,
            "overvoltage_count": 0,
            "out_of_bounds_count": 0,
            "nan_count": 0,
            "all_bounded": True,
            "profile_pass": False,
        }

    nan_mask = np.isnan(v)
    nan_count = int(np.sum(nan_mask))
    has_nan = nan_count > 0
    valid_v = v[~nan_mask]

    if len(valid_v) > 0:
        mean_v = float(np.mean(valid_v))
        min_v = float(np.min(valid_v))
        max_v = float(np.max(valid_v))
        in_normal = (valid_v >= VOLTAGE_NORMAL_LOW) & (valid_v <= VOLTAGE_NORMAL_HIGH)
        normal_frac = float(np.mean(in_normal))
        undervoltage_count = int(np.sum(valid_v < VOLTAGE_NORMAL_LOW))
        overvoltage_count = int(np.sum(valid_v > VOLTAGE_NORMAL_HIGH))
        out_of_bounds_count = int(np.sum((valid_v < VOLTAGE_MIN_BOUND) | (valid_v > VOLTAGE_MAX_BOUND)))
    else:
        mean_v = np.nan
        min_v = np.nan
        max_v = np.nan
        normal_frac = 0.0
        undervoltage_count = 0
        overvoltage_count = 0
        out_of_bounds_count = 0

    all_bounded = bool((out_of_bounds_count == 0) and not has_nan)
    profile_pass = bool(all_bounded and (not np.isnan(mean_v)) and (12.0 <= mean_v <= 15.0))

    return {
        "n_samples": n_samples,
        "mean_voltage_v": mean_v,
        "min_voltage_v": min_v,
        "max_voltage_v": max_v,
        "nominal_target_v": NOMINAL_VOLTAGE_12V,
        "in_normal_range_frac": normal_frac,
        "undervoltage_count": undervoltage_count,
        "overvoltage_count": overvoltage_count,
        "out_of_bounds_count": out_of_bounds_count,
        "nan_count": nan_count,
        "all_bounded": all_bounded,
        "profile_pass": profile_pass,
    }


def load_and_impute_verna_telemetry(
    data: Union[str, Path, pd.DataFrame],
    dt: float = DEFAULT_DT,
) -> pd.DataFrame:
    """
    Load raw or summary Hyundai Verna 2007 telemetry, resolve timestamps, group and sort
    chronologically by run id, reconstruct missing voltages via physical sensor laws (V = P / I_INA),
    cross-check current branches, and output standardized non-null canonical channels.

    Parameters
    ----------
    data : Union[str, Path, pd.DataFrame]
        File path to CSV or pre-loaded pandas DataFrame.
    dt : float, default=0.1
        Sampling time step in seconds used for synthetic timestamp synthesis when missing.

    Returns
    -------
    pd.DataFrame
        Standardized dataframe containing all canonical columns guaranteed non-null,
        with original columns preserved and missing sensor data imputed.
    """
    # 1. Load data from file path or dataframe
    if isinstance(data, (str, Path)):
        file_path = Path(data)
        if not file_path.exists():
            # Check for whitespace variations ("verna 2007.csv" vs "verna2007.csv")
            name = file_path.name
            if "verna 2007" in name:
                alt = file_path.with_name(name.replace("verna 2007", "verna2007"))
                if alt.exists():
                    file_path = alt
            elif "verna2007" in name:
                alt = file_path.with_name(name.replace("verna2007", "verna 2007"))
                if alt.exists():
                    file_path = alt

        if not file_path.exists():
            raise FileNotFoundError(f"Telemetry file not found: {data}")
        df = pd.read_csv(file_path)
    elif isinstance(data, pd.DataFrame):
        df = data.copy()
    else:
        raise TypeError(
            f"Unsupported data type: {type(data)}. Expected str, Path, or pd.DataFrame."
        )

    if df.empty:
        # Return empty dataframe with canonical columns
        return pd.DataFrame(columns=CANONICAL_COLUMNS)

    # 2. Resolve run identifier column
    has_sample_id = _find_column(df, ["sample id", "sample_id"]) is not None
    has_explicit_id = _find_column(df, ID_CANDIDATES) is not None
    df, id_col = resolve_id_column(df)

    # 3. Resolve timestamp column and sort chronologically per run
    effective_dt = 4.0 if (has_sample_id and not has_explicit_id and dt == DEFAULT_DT) else dt
    df, ts_col = resolve_timestamp_column(df, default_dt=effective_dt, id_col=id_col)
    df = df.sort_values(by=[id_col, ts_col]).reset_index(drop=True)

    # Pre-check sentinel full-packet dropout rows (R median ohm >= 900.0)
    r_col_init = _find_column(df, RESISTANCE_CANDIDATES)
    sentinel_mask = pd.Series(False, index=df.index)
    if r_col_init is not None:
        r_vals_init = pd.to_numeric(df[r_col_init], errors="coerce")
        sentinel_mask = r_vals_init >= 900.0
        if sentinel_mask.any():
            df.loc[sentinel_mask, r_col_init] = np.nan
            if "dropout frac" in df.columns:
                df.loc[sentinel_mask, "dropout frac"] = 1.0
            if "dropout_frac" in df.columns:
                df.loc[sentinel_mask, "dropout_frac"] = 1.0

    # 4. Map canonical telemetry channels from source columns
    # CSM1
    if "csm1" not in df.columns:
        df["csm1"] = _extract_channel_series(
            df, CSM1_CANDIDATES, 10.0
        )
    # CSM2
    if "csm2" not in df.columns:
        df["csm2"] = _extract_channel_series(
            df, ["csm2", "csm2 mean A", "csm2_mean_a", "csm2_a", "i_csm2", "current_csm2"], 6.0
        )
    # INA219 current (converted to Amperes)
    if "ina_i" not in df.columns:
        df["ina_i"] = _extract_channel_series(
            df,
            INA_I_CANDIDATES,
            0.5239,
            is_milliamps=True,
        )
    # INA219 power (Watts)
    if "power_w" not in df.columns:
        df["power_w"] = _extract_channel_series(
            df,
            POWER_CANDIDATES,
            7.0,
            is_milliwatts=True,
        )
    # Temperature (Celsius)
    if "temp_c" not in df.columns:
        df["temp_c"] = _extract_channel_series(
            df, ["temp_c", "temp mean C", "temp_mean_c", "temp", "temperature", "temp_mean"], 50.0
        )
    # Dropout fraction
    if "dropout_frac" not in df.columns:
        df["dropout_frac"] = _extract_channel_series(
            df, ["dropout_frac", "dropout frac", "missing_frac", "missing frac"], 0.0
        )
    if sentinel_mask.any():
        df.loc[sentinel_mask, "dropout_frac"] = 1.0

    # 5. Physics-based voltage imputation (V = P / I_INA) with Ohm's law fallback
    df = impute_missing_voltages(df, id_col=id_col)

    # 6. Current cross-checks, branch ratio, and normalized imbalance
    df = cross_check_currents(df, id_col=id_col)

    # 7. Final validation and formatting of canonical columns
    for col in CANONICAL_COLUMNS:
        if col not in df.columns:
            raise KeyError(f"Failed to produce required canonical column: '{col}'")

    # Fill any remaining NaNs in canonical columns
    if df["temp_c"].isna().any():
        grp_temp = df.groupby(id_col)["temp_c"].transform("median")
        df["temp_c"] = df["temp_c"].fillna(grp_temp)
    df["temp_c"] = df["temp_c"].fillna(50.0).astype(np.float64)
    df["dropout_frac"] = df["dropout_frac"].fillna(0.0).astype(np.float64)
    df["power_w"] = df["power_w"].fillna(df["v_bus"] * df["ina_i"]).astype(np.float64)

    # Sync and impute remaining pre-aggregated window statistics if present in df
    preagg_sync_map = {
        "v mean": df["v_bus"],
        "csm1 mean A": df["csm1"],
        "csm1 median A": df["csm1"],
        "csm2 mean A": df["csm2"],
        "csm ratio": df["csm_ratio"],
        "ina i mean mA": df["ina_i"] * 1000.0,
        "temp mean C": df["temp_c"],
        "dropout frac": df["dropout_frac"],
        "power mean W": df["power_w"],
        "R median ohm": pd.Series(
            df["v_bus"].to_numpy(dtype=np.float64) / np.maximum(df["csm1"].to_numpy(dtype=np.float64), 0.1),
            index=df.index,
        ),
    }
    for raw_col, fallback_series in preagg_sync_map.items():
        if raw_col in df.columns:
            s_num = pd.to_numeric(df[raw_col], errors="coerce")
            if s_num.isna().any():
                df[raw_col] = s_num.fillna(fallback_series).astype(np.float64)

    preagg_defaults = [
        ("ina i std mA", 26.593),
        ("csm1 std A", 0.6513),
        ("csm1 max A", 10.4545),
        ("csm1 rms A", 8.7521),
        ("csm1 mad A", 0.3297),
        ("csm1 outlier frac", 0.0),
        ("csm1 sat frac", 0.0),
        ("csm1 adc mean", 2540.408),
        ("missing frac", 0.0),
        ("csm2 std A", 0.5697),
        ("temp max C", 48.7741),
        ("temp slope C per s", 0.0),
        ("didt peak", 10.6227),
        ("didt std", 2.818),
    ]
    for raw_col, def_val in preagg_defaults:
        if raw_col in df.columns:
            s_num = pd.to_numeric(df[raw_col], errors="coerce")
            if s_num.isna().any():
                grp_med = df.groupby(id_col)[raw_col].transform("median")
                df[raw_col] = s_num.fillna(grp_med).fillna(def_val).astype(np.float64)

    # Ensure canonical types
    df["id"] = df["id"].astype(str)
    for col in CANONICAL_COLUMNS[1:]:
        df[col] = df[col].astype(np.float64)

    # Guarantee zero nulls across canonical columns
    assert not df[CANONICAL_COLUMNS].isna().any().any(), (
        f"Null values detected in canonical columns: {df[CANONICAL_COLUMNS].isna().sum().to_dict()}"
    )

    return df
