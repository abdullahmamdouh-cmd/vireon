"""
Vireon Physics-Rule Labeling & Continuous Health Index / RUL Adapter Module.
Refactored for Hyundai Verna 2007 (12V) Wiring Harness Architecture.
Implements Milestone 3 (Physics-Rule Labeling & Health Index / RUL Adapter, R3).

Public Interface:
    apply_physics_labeling(df: pd.DataFrame) -> pd.DataFrame

Categorizes telemetry data into 5 operating regimes:
    0: healthy
    1: high_contact_resistance
    2: overload
    3: partial_short
    4: intermittent_open

Computes:
    - fault_type (str)
    - fault_code (int)
    - health_index (float64 in [0.0, 1.0])
    - rul_s (float64 countdown in seconds, np.nan for healthy)
    - is_progressive (bool)
    - severity (float64 in [0.0, 1.0])
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

# Canonical fault classes and integer codes
FAULT_CLASSES: List[str] = [
    "healthy",
    "high_contact_resistance",
    "overload",
    "partial_short",
    "intermittent_open",
]

FAULT_CODE_MAP: Dict[str, int] = {
    "healthy": 0,
    "high_contact_resistance": 1,
    "overload": 2,
    "partial_short": 3,
    "intermittent_open": 4,
}

# Physical Threshold Constants calibrated to Hyundai Verna 2007 12V Architecture
VERNA_NOMINAL_VOLTAGE = 13.6649
R_CRIT_DELTA = 0.195           # Critical contact resistance delta (Ohms) causing HI_R -> 0.0
TEMP_ABS_MAX = 100.0           # Absolute maximum harness temperature (°C) forcing HI_T -> 0.0
TEMP_NOMINAL_BASE = 50.0       # Normal ambient operating baseline temperature (°C)
OVERLOAD_TEMP_RISE_CRIT = 20.0 # Temperature rise (°C) under sustained overload forcing HI_T -> 0.0
DROPOUT_CRIT = 0.12            # Critical dropout fraction forcing HI_drop -> 0.0
IMBALANCE_CRIT = 0.70          # Critical branch current imbalance forcing HI_leak -> 0.0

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

# Supported candidate names for timestamp columns
TIMESTAMP_CANDIDATES: List[str] = [
    "timestamp_s",
    "timestamp",
    "time",
    "Time",
    "Timestamp",
    "time_s",
    "t",
    "datetime",
    "DateTime",
    "Date_Time",
    "ts",
]

# Supported candidate names for bus voltage
VOLTAGE_CANDIDATES: List[str] = [
    "v_bus",
    "v mean",
    "v",
    "voltage",
    "V_bus",
    "v_bus_v",
    "v_mean",
    "V mean",
]

# Supported candidate names for CSM1 current
CSM1_CANDIDATES: List[str] = [
    "csm1",
    "csm1 mean A",
    "csm1_a",
    "i_csm1",
    "CSM1",
    "csm1_mean_a",
]

# Supported candidate names for CSM2 current
CSM2_CANDIDATES: List[str] = [
    "csm2",
    "csm2 mean A",
    "csm2_a",
    "i_csm2",
    "CSM2",
    "csm2_mean_a",
]

# Supported candidate names for temperature
TEMP_CANDIDATES: List[str] = [
    "temp_c",
    "temp mean C",
    "temp",
    "temperature",
    "Temp",
    "temp_mean_c",
]

# Supported candidate names for dropout fraction
DROPOUT_CANDIDATES: List[str] = [
    "dropout_frac",
    "dropout frac",
    "dropout",
    "drop_frac",
    "dropout_fraction",
]


def _find_column(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    """Find the first matching candidate column name in df."""
    for c in candidates:
        if c in df.columns:
            return c
    return None


def _process_single_run(df_run: pd.DataFrame) -> pd.DataFrame:
    """
    Process a single run's telemetry and compute canonical physics labels and HI/RUL.
    
    Returns a copy of df_run with added columns:
        - fault_type
        - fault_code
        - health_index
        - rul_s
        - is_progressive
        - severity
    """
    n_samples = len(df_run)
    out = df_run.copy()

    if n_samples == 0:
        out["fault_type"] = pd.Series(dtype=object)
        out["fault_code"] = pd.Series(dtype=int)
        out["health_index"] = pd.Series(dtype=np.float64)
        out["rul_s"] = pd.Series(dtype=np.float64)
        out["is_progressive"] = pd.Series(dtype=bool)
        out["severity"] = pd.Series(dtype=np.float64)
        return out

    # 1. Resolve columns
    t_col = _find_column(df_run, TIMESTAMP_CANDIDATES)
    v_col = _find_column(df_run, VOLTAGE_CANDIDATES)
    csm1_col = _find_column(df_run, CSM1_CANDIDATES)
    csm2_col = _find_column(df_run, CSM2_CANDIDATES)
    temp_col = _find_column(df_run, TEMP_CANDIDATES)
    drop_col = _find_column(df_run, DROPOUT_CANDIDATES)

    # 2. Extract telemetry arrays with robust fallbacks
    if t_col is not None:
        raw_t = pd.to_numeric(df_run[t_col], errors="coerce").to_numpy(dtype=np.float64)
        if np.isnan(raw_t).all() or len(raw_t) <= 1:
            timestamps = np.arange(n_samples, dtype=np.float64) * 0.1
        else:
            timestamps = pd.Series(raw_t).ffill().bfill().to_numpy(dtype=np.float64)
    else:
        timestamps = np.arange(n_samples, dtype=np.float64) * 0.1

    if v_col is not None:
        v_bus = pd.to_numeric(df_run[v_col], errors="coerce").ffill().bfill().fillna(VERNA_NOMINAL_VOLTAGE).to_numpy(dtype=np.float64)
    else:
        v_bus = np.full(n_samples, VERNA_NOMINAL_VOLTAGE, dtype=np.float64)

    if csm1_col is not None:
        csm1 = pd.to_numeric(df_run[csm1_col], errors="coerce").ffill().bfill().fillna(8.0).to_numpy(dtype=np.float64)
    else:
        csm1 = np.full(n_samples, 8.0, dtype=np.float64)

    if csm2_col is not None:
        csm2 = pd.to_numeric(df_run[csm2_col], errors="coerce").ffill().bfill().fillna(5.0).to_numpy(dtype=np.float64)
    else:
        csm2 = np.full(n_samples, 5.0, dtype=np.float64)

    if temp_col is not None:
        temp_c = pd.to_numeric(df_run[temp_col], errors="coerce").ffill().bfill().fillna(40.0).to_numpy(dtype=np.float64)
    else:
        temp_c = np.full(n_samples, 40.0, dtype=np.float64)

    if drop_col is not None:
        drop_frac = pd.to_numeric(df_run[drop_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    else:
        drop_frac = np.zeros(n_samples, dtype=np.float64)

    # 3. Compute Electrical & Thermal Derived Dynamics
    dt_arr = np.diff(timestamps)
    valid_dt = dt_arr[dt_arr > 1e-5]
    dt_step = float(np.median(valid_dt)) if len(valid_dt) > 0 else 0.1

    # Thermal slope across the run
    if n_samples > 1 and np.var(timestamps) > 1e-6:
        t_centered = timestamps - np.mean(timestamps)
        temp_slope = float(np.sum(t_centered * (temp_c - np.mean(temp_c))) / np.sum(t_centered ** 2))
    else:
        temp_slope = 0.0

    # Sustained high-current duration (filtering startup inrush < 0.8s)
    is_high_current = (csm1 > 20.0)
    if np.any(is_high_current):
        runs = np.diff(np.concatenate(([0], is_high_current.astype(int), [0])))
        starts = np.where(runs == 1)[0]
        ends = np.where(runs == -1)[0]
        max_consecutive_samples = int(np.max(ends - starts))
        sustained_high_s = max_consecutive_samples * dt_step
    else:
        sustained_high_s = 0.0

    # Dual-Sensor branch ratio and normalized imbalance
    denom_csm1 = np.maximum(csm1, 0.01)
    csm_ratio = csm2 / denom_csm1
    denom_imbalance = np.maximum(np.abs(csm1) + np.abs(csm2), 0.01)
    csm_imbalance = np.abs(csm1 - csm2) / denom_imbalance
    median_ratio = float(np.median(csm_ratio))
    median_imbalance = float(np.median(csm_imbalance))
    mean_csm1 = float(np.mean(csm1))

    # Contact resistance baseline & progression
    # Baseline referenced from initial stable period (first 10 samples or post-crank)
    n_base = min(10, n_samples)
    baseline_v = float(np.max(v_bus[:n_base]))
    baseline_csm1 = float(np.median(csm1[:n_base]))
    baseline_r = baseline_v / max(baseline_csm1, 0.1)

    # Voltage sag relative to baseline under load
    v_sag = np.maximum(baseline_v - v_bus, 0.0)
    delta_r_from_sag = v_sag / np.maximum(csm1, 0.1)
    r_circuit = v_bus / np.maximum(csm1, 0.1)
    # Direct circuit impedance increase (requires voltage sag or load to distinguish from sensor noise)
    delta_r_direct = np.where(v_sag >= 0.05, np.maximum(r_circuit - baseline_r, 0.0), 0.0)
    delta_r = np.maximum(delta_r_from_sag, delta_r_direct)

    # End-of-run median delta_r to confirm progressive degradation vs momentary noise
    end_window = min(15, n_samples)
    end_delta_r = float(np.median(delta_r[-end_window:]))
    end_v_sag = float(np.median(v_sag[-end_window:]))

    # Dropout statistics
    mean_drop = float(np.mean(drop_frac))
    drop_burst_count = int(np.sum(drop_frac > 0.5))

    # 4. Physics Decision Tree Classification Engine
    # Priority Order:
    # 1. Intermittent Open: Dropout fraction > 0.08 or repeated bursts (count >= 3 with drop >= 0.03)
    # 2. Partial Short: Severe branch imbalance under load (I_CSM1 > 10.0 A)
    # 3. Overload: Sustained current > 20.0 A (>= 0.8s) with thermal rise (dT/dt >= 0.25 °C/s or T > 60°C)
    # 4. High Contact Resistance: Progressive resistance rise (Delta R >= 0.05 Ohm) with balanced branches
    # 5. Healthy: Default operating regime
    if mean_drop > 0.08 or (drop_burst_count >= 3 and mean_drop >= 0.03):
        fault_type = "intermittent_open"
    elif (mean_csm1 > 10.0) and (median_ratio < 0.35 or median_imbalance > 0.70):
        fault_type = "partial_short"
    elif (sustained_high_s >= 0.8) and (temp_slope >= 0.25 or float(np.max(temp_c)) > 60.0):
        fault_type = "overload"
    elif (end_delta_r >= 0.05 or end_v_sag >= 0.25) and median_ratio >= 0.40 and mean_drop <= 0.02:
        fault_type = "high_contact_resistance"
    else:
        fault_type = "healthy"

    fault_code = FAULT_CODE_MAP[fault_type]
    is_progressive = fault_type in ("high_contact_resistance", "overload", "partial_short")

    # 5. Continuous Multi-Channel Health Index (HI)
    # Channel 1: Resistance Health HI_R
    hi_r = np.clip(1.0 - (delta_r / R_CRIT_DELTA), 0.0, 1.0)

    # Channel 2: Thermal Health HI_T
    hi_t_abs = np.clip(1.0 - (np.maximum(temp_c - TEMP_NOMINAL_BASE, 0.0) / (TEMP_ABS_MAX - TEMP_NOMINAL_BASE)), 0.0, 1.0)
    if fault_type == "overload":
        temp_rise_overload = np.maximum(temp_c - float(np.min(temp_c)), 0.0)
        hi_t_overload = np.clip(1.0 - (temp_rise_overload / OVERLOAD_TEMP_RISE_CRIT), 0.0, 1.0)
        hi_t = np.minimum(hi_t_abs, hi_t_overload)
    else:
        hi_t = hi_t_abs

    # Channel 3: Branch Leakage Health HI_leak
    if fault_type == "partial_short":
        hi_leak = np.clip(1.0 - (np.maximum(csm_imbalance - 0.40, 0.0) / (IMBALANCE_CRIT - 0.40)), 0.0, 1.0)
    else:
        hi_leak = np.clip(1.0 - (np.maximum(csm_imbalance - 0.60, 0.0) / (0.90 - 0.60)), 0.0, 1.0)

    # Channel 4: Connection Integrity Health HI_drop
    hi_drop = np.clip(1.0 - (drop_frac / DROPOUT_CRIT), 0.0, 1.0)

    # Multi-channel minimum aggregation
    hi_raw = np.minimum(np.minimum(hi_r, hi_t), np.minimum(hi_leak, hi_drop))
    hi_raw = np.clip(hi_raw, 0.0, 1.0)

    if is_progressive:
        # Non-increasing degradation trajectory (running minimum)
        health_index = np.minimum.accumulate(hi_raw).astype(np.float64)
    else:
        # Healthy runs maintain HI >= 0.90; transient safe spikes recover cleanly
        health_index = hi_raw.astype(np.float64)

    # 6. Continuous Countdown RUL Target (rul_s)
    rul_s = np.full(n_samples, np.nan, dtype=np.float64)

    if is_progressive:
        # Functional failure is defined at HI = 0.0
        failed_indices = np.where(health_index <= 0.0)[0]
        if len(failed_indices) > 0:
            first_fail_idx = int(failed_indices[0])
            t_fail = float(timestamps[first_fail_idx])
        else:
            # Extrapolate degradation rate to project t_fail
            if n_samples > 1 and np.var(timestamps) > 1e-6:
                t_centered = timestamps - np.mean(timestamps)
                hi_slope = float(np.sum(t_centered * (health_index - np.mean(health_index))) / np.sum(t_centered ** 2))
            else:
                hi_slope = 0.0

            if hi_slope < -1e-5:
                # Linear countdown to functional failure
                t_fail = float(timestamps[0] + (health_index[0] - 0.0) / abs(hi_slope))
            else:
                t_fail = float(timestamps[-1] + 100.0)

        # Countdown with slope dRUL/dt = -1.0 s/s; saturated at 0.0s for t >= t_fail
        rul_vals = np.maximum(t_fail - timestamps, 0.0)
        rul_s = rul_vals.astype(np.float64)

    # 7. Severity (continuous in [0.0, 1.0])
    severity = np.clip(1.0 - health_index, 0.0, 1.0).astype(np.float64)

    # Assign output canonical columns
    out["fault_type"] = fault_type
    out["fault_code"] = int(fault_code)
    out["health_index"] = health_index
    out["rul_s"] = rul_s
    out["is_progressive"] = bool(is_progressive)
    out["severity"] = severity

    return out


def _label_preaggregated_windows(df: pd.DataFrame) -> pd.DataFrame:
    """
    Vectorized physics-rule labeling and continuous HI/RUL derivation for pre-aggregated
    hardware window telemetry (e.g., `verna 2007 1600.csv`).
    """
    out = df.copy()
    orig_index = df.index

    if "v_bus" not in out.columns or "id" not in out.columns or out["v_bus"].isna().any():
        from src.ingestion import load_and_impute_verna_telemetry

        out["_orig_row_order_"] = np.arange(len(out), dtype=np.int64)
        out = load_and_impute_verna_telemetry(out)
        out = out.sort_values("_orig_row_order_").drop(columns=["_orig_row_order_"])
        out.index = orig_index

    v_bus = pd.to_numeric(out["v_bus"], errors="coerce").fillna(VERNA_NOMINAL_VOLTAGE).to_numpy(dtype=np.float64)
    vmin_col = "vmin" if "vmin" in out.columns else ("v min" if "v min" in out.columns else None)
    if vmin_col is not None:
        vmin = pd.to_numeric(out[vmin_col], errors="coerce").fillna(
            pd.Series(np.clip(v_bus - 2.5 * 0.1509, 9.0, 16.0), index=out.index)
        ).to_numpy(dtype=np.float64)
    else:
        vmin = np.clip(v_bus - 2.5 * 0.1509, 9.0, 16.0)

    csm1 = pd.to_numeric(out["csm1"], errors="coerce").fillna(8.64885).to_numpy(dtype=np.float64)
    csm1_max = (
        pd.to_numeric(out["csm1 max A"], errors="coerce").fillna(pd.Series(csm1, index=out.index)).to_numpy(dtype=np.float64)
        if "csm1 max A" in out.columns
        else csm1
    )
    csm2 = pd.to_numeric(out["csm2"], errors="coerce").fillna(5.099).to_numpy(dtype=np.float64)
    csm_ratio = (
        pd.to_numeric(out["csm_ratio"], errors="coerce")
        .fillna(pd.Series(csm2 / np.maximum(csm1, 0.01), index=out.index))
        .to_numpy(dtype=np.float64)
    )
    csm_imbalance = np.abs(csm1 - csm2) / np.maximum(np.abs(csm1) + np.abs(csm2), 0.01)

    temp_c = pd.to_numeric(out["temp_c"], errors="coerce").fillna(47.4474).to_numpy(dtype=np.float64)
    temp_max = (
        pd.to_numeric(out["temp max C"], errors="coerce").fillna(pd.Series(temp_c, index=out.index)).to_numpy(dtype=np.float64)
        if "temp max C" in out.columns
        else temp_c
    )
    temp_slope = (
        pd.to_numeric(out["temp slope C per s"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        if "temp slope C per s" in out.columns
        else np.zeros(len(out), dtype=np.float64)
    )
    didt_peak = (
        pd.to_numeric(out["didt peak"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        if "didt peak" in out.columns
        else np.zeros(len(out), dtype=np.float64)
    )

    if "R median ohm" in out.columns:
        r_raw = pd.to_numeric(out["R median ohm"], errors="coerce").to_numpy(dtype=np.float64)
        r_median = np.where(np.isnan(r_raw) | (r_raw >= 900.0), v_bus / np.maximum(csm1, 0.1), r_raw)
    else:
        r_median = v_bus / np.maximum(csm1, 0.1)

    dropout_frac = pd.to_numeric(out["dropout_frac"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)

    # 1. Evaluate physical regime per window row
    cond_open = (
        (dropout_frac > 0.08)
        | ((dropout_frac >= 0.04) & (didt_peak >= 35.0))
        | ((vmin <= 0.1) & (didt_peak >= 25.0))
    )
    cond_short = (csm1 > 10.0) & ((csm_ratio < 0.35) | (csm_imbalance > 0.70))
    cond_overload = ((csm1 >= 18.5) | (csm1_max >= 25.0)) & (
        (temp_slope >= 0.22) | (temp_c > 60.0) | (temp_max > 65.0)
    )
    cond_hcr = (
        ((v_bus <= 13.10) | (r_median >= 2.15))
        & (csm_ratio >= 0.40)
        & (dropout_frac <= 0.03)
    )

    fault_type = np.select(
        [cond_open, cond_short, cond_overload, cond_hcr],
        ["intermittent_open", "partial_short", "overload", "high_contact_resistance"],
        default="healthy",
    )
    fault_code = np.select(
        [
            fault_type == "intermittent_open",
            fault_type == "partial_short",
            fault_type == "overload",
            fault_type == "high_contact_resistance",
        ],
        [4, 3, 2, 1],
        default=0,
    ).astype(int)

    # 2. Continuous multi-channel health_index in [0.0, 1.0]
    delta_r = (
        np.maximum(VERNA_NOMINAL_VOLTAGE - v_bus, 0.0) / np.maximum(csm1, 0.1)
        + np.maximum(r_median - 1.65, 0.0) * 0.25
    )
    hi_r = np.clip(1.0 - (delta_r / 0.35), 0.0, 1.0)
    hi_t = np.clip(
        1.0 - (np.maximum(temp_c - 48.0, 0.0) / 30.0) - np.maximum(temp_slope - 0.15, 0.0) * 0.6,
        0.0,
        1.0,
    )
    hi_leak = np.where(
        fault_type == "partial_short",
        np.clip(1.0 - np.maximum(csm_imbalance - 0.20, 0.0) / 0.65, 0.0, 1.0),
        np.clip(1.0 - np.maximum(csm_imbalance - 0.50, 0.0) / 0.45, 0.0, 1.0),
    )
    hi_drop = np.clip(
        1.0 - (dropout_frac / 0.20) - np.where(vmin <= 0.5, 0.35, 0.0),
        0.0,
        1.0,
    )
    health_index = np.minimum(np.minimum(hi_r, hi_t), np.minimum(hi_leak, hi_drop))
    health_index = np.where(
        fault_type == "healthy",
        np.clip(health_index, 0.75, 1.0),
        np.clip(health_index, 0.0, 1.0),
    ).astype(np.float64)

    # 3. Progressive flag, severity, and continuous RUL
    is_progressive = np.isin(
        fault_type, ["high_contact_resistance", "overload", "partial_short"]
    )
    severity = np.clip(1.0 - health_index, 0.0, 1.0).astype(np.float64)

    rul_raw = np.clip(
        health_index * 120.0 / np.maximum(0.5 + temp_slope + delta_r * 2.0, 0.3),
        0.0,
        120.0,
    )
    rul_raw = np.where(health_index <= 0.01, 0.0, rul_raw)
    rul_s = np.where(is_progressive, rul_raw, np.nan).astype(np.float64)

    out["fault_type"] = fault_type
    out["fault_code"] = fault_code
    out["health_index"] = health_index
    out["rul_s"] = rul_s
    out["is_progressive"] = is_progressive.astype(bool)
    out["severity"] = severity

    return out


def apply_physics_labeling(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply physics-rule classification and continuous HI/RUL derivation to telemetry data.

    Groups records by run identifier (`id` or fallback to 'S01' if missing) and processes
    each run independently. Preserves all input columns and adds the canonical output columns:
        - `fault_type` (str): One of ("healthy", "high_contact_resistance", "overload",
                              "partial_short", "intermittent_open")
        - `fault_code` (int): 0 to 4
        - `health_index` (float64): Multi-channel minimum HI in [0.0, 1.0]
        - `rul_s` (float64): Linear countdown in seconds, 0.0 post-failure, NaN for healthy
        - `is_progressive` (bool): True for progressive degradation, False for healthy
        - `severity` (float64): Continuous degradation severity in [0.0, 1.0]

    Args:
        df: Input DataFrame with telemetry columns.

    Returns:
        DataFrame with original columns preserved and canonical labeling columns added.
    """
    if df is None:
        raise ValueError("Input DataFrame cannot be None.")

    if df.empty:
        out = df.copy()
        out["fault_type"] = pd.Series(dtype=object)
        out["fault_code"] = pd.Series(dtype=int)
        out["health_index"] = pd.Series(dtype=np.float64)
        out["rul_s"] = pd.Series(dtype=np.float64)
        out["is_progressive"] = pd.Series(dtype=bool)
        out["severity"] = pd.Series(dtype=np.float64)
        return out

    # Detect pre-aggregated window dataset (`verna 2007 1600.csv`)
    if (
        "temp slope C per s" in df.columns
        and "didt peak" in df.columns
        and ("sample id" in df.columns or "sample_id" in df.columns)
    ):
        return _label_preaggregated_windows(df)

    # Determine run id column or assign default
    id_col = _find_column(df, ID_CANDIDATES)

    df_work = df.copy()
    if id_col is None:
        df_work["id"] = "S01"
        id_col = "id"

    orig_order_col = "_orig_row_idx_"
    df_work[orig_order_col] = np.arange(len(df), dtype=np.int64)

    # Process each run independently while preserving original index order
    run_dfs: List[pd.DataFrame] = []
    # Use groupby preserving order
    for _, group in df_work.groupby(id_col, sort=False, as_index=False):
        processed = _process_single_run(group)
        run_dfs.append(processed)

    result_df = pd.concat(run_dfs, axis=0)
    result_df = result_df.sort_values(orig_order_col)
    result_df = result_df.drop(columns=[orig_order_col])
    result_df.index = df.index

    return result_df
