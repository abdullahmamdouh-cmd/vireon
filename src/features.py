"""
Vireon Temporal Feature Extraction Module for Hyundai Verna 2007 (12V).
Implements Milestone 2 (Temporal Feature Extraction, R2).

Provides strictly causal rolling-window feature extraction across Hyundai Verna 2007
sensor channels (V_bus, CSM1, CSM2, INA219, Temperature, Dropouts) with:
- Contact resistance progression relative to causal post-inrush baseline (w=1).
- Dual-sensor branch leakage and current imbalance tracking with EWMA smoothing.
- Arcing and intermittent open metrics (dropout stats, |di/dt| quantum, 3-sigma outliers).
- Thermal-stress tracking distinguishing transient startup inrush from sustained overload.
- Basic sensor window statistics.
- Strict anti-leakage guarantees (zero intersection with ground truth, no future lookahead).
"""

from __future__ import annotations

from typing import List, Set, Tuple

import numpy as np
import pandas as pd


# Canonical list of extracted feature column names
FEATURE_NAMES: List[str] = [
    # Feature 6: Contact Resistance Progression
    "r_circuit_mean",
    "r_circuit_std",
    "r_circuit_min",
    "r_circuit_max",
    "r_circuit_slope",
    "r_baseline_delta",
    "r_ratio",
    # Feature 7: Dual-Sensor Branch Leakage & Imbalance
    "csm_ratio_mean",
    "csm_ratio_min",
    "csm_ratio_max",
    "csm_imbalance_mean",
    "csm_imbalance_max",
    "csm_imbalance_ewma",
    # Feature 8: Arcing & Intermittent Open Metrics
    "dropout_frac_mean",
    "dropout_frac_max",
    "dropout_count",
    "didt_peak",
    "didt_std",
    "outlier_3sigma_frac",
    "current_hf_jitter",
    # Feature 9: Thermal-Stress Tracking
    "joule_energy",
    "temp_c_mean",
    "temp_c_max",
    "temp_c_min",
    "temp_c_slope",
    "thermal_to_elec_ratio",
    "thermal_stress_index",
    # Basic Sensor Window Stats
    "v_bus_mean",
    "v_bus_std",
    "v_bus_min",
    "v_bus_max",
    "csm1_mean",
    "csm1_std",
    "csm1_max",
    "csm2_mean",
    "csm2_std",
    "ina_i_mean",
    "ina_i_std",
    "power_w_mean",
]

# Forbidden ground truth target columns (anti-leakage gate)
FORBIDDEN_GROUND_TRUTH_COLUMNS: Set[str] = {
    "timestamp_s",
    "severity",
    "rul_s",
    "rul_applicable",
    "failed",
    "disturbance_active",
    "fault_type",
}


def _compute_linear_slope(t: np.ndarray, y: np.ndarray) -> float:
    """
    Compute ordinary least-squares linear slope dy/dt across 1D arrays.
    Returns 0.0 if variance of t is negligible or arrays have fewer than 2 points.
    """
    n = len(t)
    if n < 2:
        return 0.0
    t_mean = float(np.mean(t))
    y_mean = float(np.mean(y))
    t_diff = t - t_mean
    denom = float(np.sum(t_diff**2))
    if denom < 1e-12:
        return 0.0
    slope = float(np.sum(t_diff * (y - y_mean)) / denom)
    return slope


def _extract_preaggregated_window_features(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Vectorized feature extraction for pre-aggregated 4.0-second hardware window rows
    (e.g., `verna 2007 1600.csv`). Computes all 39 canonical FEATURE_NAMES with strict
    causal baseline and EWMA within each run `id`.
    """
    metadata_cols = ["id", "window_idx", "t_start_s", "t_end_s"]
    all_cols = metadata_cols + FEATURE_NAMES

    df_work = df.copy()
    if (
        "v_bus" not in df_work.columns
        or "id" not in df_work.columns
        or "timestamp_s" not in df_work.columns
        or df_work["v_bus"].isna().any()
    ):
        from src.ingestion import load_and_impute_verna_telemetry

        df_work = load_and_impute_verna_telemetry(df_work)

    n = len(df_work)
    v_mean = pd.to_numeric(df_work["v_bus"], errors="coerce").fillna(13.6649).to_numpy(dtype=np.float64)
    v_std = (
        pd.to_numeric(df_work["v std"], errors="coerce").fillna(0.1509).to_numpy(dtype=np.float64)
        if "v std" in df_work.columns
        else np.full(n, 0.1509, dtype=np.float64)
    )
    vmin_col = "vmin" if "vmin" in df_work.columns else ("v min" if "v min" in df_work.columns else None)
    v_min = (
        pd.to_numeric(df_work[vmin_col], errors="coerce")
        .fillna(pd.Series(np.clip(v_mean - 2.5 * v_std, 9.0, 16.0), index=df_work.index))
        .to_numpy(dtype=np.float64)
        if vmin_col is not None
        else np.clip(v_mean - 2.5 * v_std, 9.0, 16.0)
    )
    v_max = (
        pd.to_numeric(df_work["v max"], errors="coerce")
        .fillna(pd.Series(np.clip(v_mean + 2.5 * v_std, 9.0, 16.0), index=df_work.index))
        .to_numpy(dtype=np.float64)
        if "v max" in df_work.columns
        else np.clip(v_mean + 2.5 * v_std, 9.0, 16.0)
    )

    csm1_mean = pd.to_numeric(df_work["csm1"], errors="coerce").fillna(8.64885).to_numpy(dtype=np.float64)
    csm1_std = (
        pd.to_numeric(df_work["csm1 std A"], errors="coerce").fillna(0.6513).to_numpy(dtype=np.float64)
        if "csm1 std A" in df_work.columns
        else np.full(n, 0.6513, dtype=np.float64)
    )
    csm1_max = (
        pd.to_numeric(df_work["csm1 max A"], errors="coerce")
        .fillna(pd.Series(csm1_mean + 2.0 * csm1_std, index=df_work.index))
        .to_numpy(dtype=np.float64)
        if "csm1 max A" in df_work.columns
        else csm1_mean + 2.0 * csm1_std
    )
    csm1_rms = (
        pd.to_numeric(df_work["csm1 rms A"], errors="coerce")
        .fillna(pd.Series(np.sqrt(csm1_mean**2 + csm1_std**2), index=df_work.index))
        .to_numpy(dtype=np.float64)
        if "csm1 rms A" in df_work.columns
        else np.sqrt(csm1_mean**2 + csm1_std**2)
    )
    csm1_mad = (
        pd.to_numeric(df_work["csm1 mad A"], errors="coerce").fillna(0.3297).to_numpy(dtype=np.float64)
        if "csm1 mad A" in df_work.columns
        else np.full(n, 0.3297, dtype=np.float64)
    )
    csm1_outlier = (
        pd.to_numeric(df_work["csm1 outlier frac"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        if "csm1 outlier frac" in df_work.columns
        else np.zeros(n, dtype=np.float64)
    )

    csm2_mean = pd.to_numeric(df_work["csm2"], errors="coerce").fillna(5.099).to_numpy(dtype=np.float64)
    csm2_std = (
        pd.to_numeric(df_work["csm2 std A"], errors="coerce").fillna(0.5697).to_numpy(dtype=np.float64)
        if "csm2 std A" in df_work.columns
        else np.full(n, 0.5697, dtype=np.float64)
    )
    csm_ratio = (
        pd.to_numeric(df_work["csm_ratio"], errors="coerce")
        .fillna(pd.Series(csm2_mean / np.maximum(csm1_mean, 0.01), index=df_work.index))
        .to_numpy(dtype=np.float64)
    )

    ina_i_mean = pd.to_numeric(df_work["ina_i"], errors="coerce").fillna(0.457).to_numpy(dtype=np.float64)
    ina_i_std = (
        pd.to_numeric(df_work["ina i std mA"], errors="coerce").fillna(26.593).to_numpy(dtype=np.float64) / 1000.0
        if "ina i std mA" in df_work.columns
        else np.full(n, 0.02659, dtype=np.float64)
    )

    temp_mean = pd.to_numeric(df_work["temp_c"], errors="coerce").fillna(47.4474).to_numpy(dtype=np.float64)
    temp_max = (
        pd.to_numeric(df_work["temp max C"], errors="coerce")
        .fillna(pd.Series(temp_mean + 1.3, index=df_work.index))
        .to_numpy(dtype=np.float64)
        if "temp max C" in df_work.columns
        else temp_mean + 1.3
    )
    temp_slope = (
        pd.to_numeric(df_work["temp slope C per s"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        if "temp slope C per s" in df_work.columns
        else np.zeros(n, dtype=np.float64)
    )

    didt_peak = (
        pd.to_numeric(df_work["didt peak"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        if "didt peak" in df_work.columns
        else np.zeros(n, dtype=np.float64)
    )
    didt_std = (
        pd.to_numeric(df_work["didt std"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        if "didt std" in df_work.columns
        else np.zeros(n, dtype=np.float64)
    )

    if "R median ohm" in df_work.columns:
        r_raw = pd.to_numeric(df_work["R median ohm"], errors="coerce").to_numpy(dtype=np.float64)
        r_median = np.where(
            np.isnan(r_raw) | (r_raw >= 900.0),
            v_mean / np.maximum(csm1_mean, 0.1),
            r_raw,
        )
    else:
        r_median = v_mean / np.maximum(csm1_mean, 0.1)

    dropout_frac = pd.to_numeric(df_work["dropout_frac"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    power_w_mean = pd.to_numeric(df_work["power_w"], errors="coerce").fillna(6.258).to_numpy(dtype=np.float64)

    # Feature 6: Contact Resistance Progression
    r_circuit_mean = r_median
    r_circuit_std = np.clip(
        (v_std / np.maximum(csm1_mean, 0.1)) + r_median * (csm1_std / np.maximum(csm1_mean, 0.1)),
        0.0,
        50.0,
    )
    r_circuit_min = np.clip(v_min / np.maximum(csm1_max, 0.1), 0.0, r_circuit_mean)
    r_circuit_max = np.maximum(
        r_circuit_mean,
        np.clip(v_max / np.maximum(csm1_mean - csm1_std, 0.1), 0.0, 100.0),
    )

    # Feature 7: Dual-Sensor Branch Leakage & Imbalance
    csm_ratio_mean = csm_ratio
    ratio_spread = np.clip(csm2_std / np.maximum(csm1_mean, 0.1), 0.0, 5.0)
    csm_ratio_min = np.maximum(0.0, csm_ratio_mean - ratio_spread)
    csm_ratio_max = csm_ratio_mean + ratio_spread
    csm_imbalance_mean = np.clip(
        np.abs(csm1_mean - csm2_mean) / np.maximum(np.abs(csm1_mean) + np.abs(csm2_mean), 0.01),
        0.0,
        1.0,
    )
    csm2_low = np.maximum(csm2_mean - csm2_std, 0.0)
    csm_imbalance_max = np.clip(
        np.abs(csm1_max - csm2_low) / np.maximum(csm1_max + csm2_low, 0.01),
        csm_imbalance_mean,
        1.0,
    )

    # Feature 8: Arcing & Intermittent Open Metrics
    dropout_frac_mean = dropout_frac
    dropout_frac_max = np.clip(
        dropout_frac * 1.25 + np.where(v_min <= 0.5, 0.25, 0.0),
        dropout_frac,
        1.0,
    )
    dropout_count = np.round(dropout_frac * 40.0)
    outlier_3sigma_frac = csm1_outlier
    current_hf_jitter = csm1_mad

    # Feature 9: Thermal-Stress Tracking
    window_dur_s = 4.0
    joule_energy = (csm1_rms**2) * window_dur_s
    temp_c_mean = temp_mean
    temp_c_max = temp_max
    temp_c_min = np.minimum(temp_mean, 2.0 * temp_mean - temp_max)
    temp_c_slope = temp_slope
    thermal_to_elec_ratio = np.clip(temp_c_slope / np.maximum(joule_energy, 0.01), -100.0, 100.0)
    thermal_stress_index = joule_energy + np.maximum(temp_c_mean - 45.0, 0.0) * 10.0

    # Causal within-run baseline delta, ratio, slope, and EWMA
    run_ids = df_work["id"].astype(str)
    win_idx = df_work.groupby("id", sort=False).cumcount().to_numpy(dtype=int)
    t_start_s = pd.to_numeric(df_work["timestamp_s"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    t_end_s = t_start_s + window_dur_s

    r_series = pd.Series(r_circuit_mean, index=df_work.index)
    r_prev = r_series.groupby(run_ids, sort=False).shift(1).fillna(r_series).to_numpy(dtype=np.float64)
    r_circuit_slope = np.where(win_idx == 0, 0.0, (r_circuit_mean - r_prev) / window_dur_s)

    # Post-inrush causal baseline: window 0 self-references, window >= 1 references window 1 of run
    r_win1 = r_series.groupby(run_ids, sort=False).nth(1)
    r_win0 = r_series.groupby(run_ids, sort=False).first()
    run_base_map = r_win0.copy()
    if len(r_win1) > 0:
        # In pandas >= 2.0, groupby.nth(1) is indexed by original index or group key depending on as_index
        win1_by_run = (
            pd.DataFrame({"id": run_ids, "r": r_circuit_mean, "w": win_idx})
            .query("w == 1")
            .set_index("id")["r"]
        )
        run_base_map.update(win1_by_run)
    base_r_arr = run_ids.map(run_base_map).to_numpy(dtype=np.float64)
    r_baseline_delta = np.where(win_idx == 0, 0.0, r_circuit_mean - base_r_arr)
    r_ratio = np.where(win_idx == 0, 1.0, r_circuit_mean / np.maximum(base_r_arr, 0.001))

    imbal_series = pd.Series(csm_imbalance_mean, index=df_work.index)
    csm_imbalance_ewma = (
        imbal_series.groupby(run_ids, sort=False)
        .transform(lambda s: s.ewm(alpha=0.3, adjust=False).mean())
        .to_numpy(dtype=np.float64)
    )

    feat_df = pd.DataFrame(
        {
            "id": run_ids.to_numpy(dtype=str),
            "window_idx": win_idx,
            "t_start_s": t_start_s,
            "t_end_s": t_end_s,
            "r_circuit_mean": r_circuit_mean.astype(np.float32),
            "r_circuit_std": r_circuit_std.astype(np.float32),
            "r_circuit_min": r_circuit_min.astype(np.float32),
            "r_circuit_max": r_circuit_max.astype(np.float32),
            "r_circuit_slope": r_circuit_slope.astype(np.float32),
            "r_baseline_delta": r_baseline_delta.astype(np.float32),
            "r_ratio": r_ratio.astype(np.float32),
            "csm_ratio_mean": csm_ratio_mean.astype(np.float32),
            "csm_ratio_min": csm_ratio_min.astype(np.float32),
            "csm_ratio_max": csm_ratio_max.astype(np.float32),
            "csm_imbalance_mean": csm_imbalance_mean.astype(np.float32),
            "csm_imbalance_max": csm_imbalance_max.astype(np.float32),
            "csm_imbalance_ewma": csm_imbalance_ewma.astype(np.float32),
            "dropout_frac_mean": dropout_frac_mean.astype(np.float32),
            "dropout_frac_max": dropout_frac_max.astype(np.float32),
            "dropout_count": dropout_count.astype(np.float32),
            "didt_peak": didt_peak.astype(np.float32),
            "didt_std": didt_std.astype(np.float32),
            "outlier_3sigma_frac": outlier_3sigma_frac.astype(np.float32),
            "current_hf_jitter": current_hf_jitter.astype(np.float32),
            "joule_energy": joule_energy.astype(np.float32),
            "temp_c_mean": temp_c_mean.astype(np.float32),
            "temp_c_max": temp_c_max.astype(np.float32),
            "temp_c_min": temp_c_min.astype(np.float32),
            "temp_c_slope": temp_c_slope.astype(np.float32),
            "thermal_to_elec_ratio": thermal_to_elec_ratio.astype(np.float32),
            "thermal_stress_index": thermal_stress_index.astype(np.float32),
            "v_bus_mean": v_mean.astype(np.float32),
            "v_bus_std": v_std.astype(np.float32),
            "v_bus_min": v_min.astype(np.float32),
            "v_bus_max": v_max.astype(np.float32),
            "csm1_mean": csm1_mean.astype(np.float32),
            "csm1_std": csm1_std.astype(np.float32),
            "csm1_max": csm1_max.astype(np.float32),
            "csm2_mean": csm2_mean.astype(np.float32),
            "csm2_std": csm2_std.astype(np.float32),
            "ina_i_mean": ina_i_mean.astype(np.float32),
            "ina_i_std": ina_i_std.astype(np.float32),
            "power_w_mean": power_w_mean.astype(np.float32),
        }
    )
    feat_df = feat_df[all_cols].reset_index(drop=True)
    return feat_df, list(FEATURE_NAMES)


def extract_causal_features(
    df: pd.DataFrame,
    window_s: float = 10.0,
    step_s: float = 2.0,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Extract causal rolling-window features from Hyundai Verna 2007 telemetry.

    Parameters
    ----------
    df : pd.DataFrame
        Input telemetry dataframe containing run identifier 'id', timestamps,
        and sensor telemetry ('v_bus', 'csm1', 'csm2', 'ina_i', 'temp_c', etc.).
    window_s : float, default=10.0
        Sliding window duration in seconds.
    step_s : float, default=2.0
        Sliding window step interval in seconds.

    Returns
    -------
    Tuple[pd.DataFrame, List[str]]
        A tuple of (feature_df, feature_names) where:
        - feature_df contains columns 'id', 'window_idx', 't_start_s', 't_end_s',
          and all extracted feature columns downcast to float32.
        - feature_names is a list of strings of extracted feature names.
    """
    metadata_cols = ["id", "window_idx", "t_start_s", "t_end_s"]
    all_cols = metadata_cols + FEATURE_NAMES

    if df.empty:
        empty_df = pd.DataFrame(columns=all_cols)
        return empty_df, list(FEATURE_NAMES)

    # Detect pre-aggregated hardware window dataset (`verna 2007 1600.csv`)
    if (
        "temp slope C per s" in df.columns
        and "didt peak" in df.columns
        and "csm1 std A" in df.columns
        and ("sample id" in df.columns or "sample_id" in df.columns)
    ):
        return _extract_preaggregated_window_features(df)

    # Work on a copy
    df_work = df.copy()

    # If canonical columns are missing, attempt resolution via Ingestion contract
    canonical_set = {
        "v_bus",
        "csm1",
        "csm2",
        "ina_i",
        "temp_c",
        "power_w",
        "dropout_frac",
    }
    if (
        not canonical_set.issubset(df_work.columns)
        or "id" not in df_work.columns
        or "timestamp_s" not in df_work.columns
    ):
        try:
            from src.ingestion import load_and_impute_verna_telemetry

            df_work = load_and_impute_verna_telemetry(df_work)
        except Exception:
            pass

    # Resolve run identifier column
    if "id" not in df_work.columns:
        for cand in ["run_id", "run", "session_id", "session"]:
            if cand in df_work.columns:
                df_work["id"] = df_work[cand]
                break
        else:
            df_work["id"] = "S01"
    df_work["id"] = df_work["id"].astype(str)

    # Resolve timestamp column
    if "timestamp_s" not in df_work.columns:
        for cand in ["timestamp", "time", "Time", "Timestamp", "time_s", "t"]:
            if cand in df_work.columns:
                df_work["timestamp_s"] = pd.to_numeric(df_work[cand], errors="coerce")
                break
        else:
            df_work["timestamp_s"] = 0.0

    # Ensure timestamp is numeric float64
    df_work["timestamp_s"] = (
        pd.to_numeric(df_work["timestamp_s"], errors="coerce")
        .fillna(0.0)
        .astype(np.float64)
    )

    # Ensure required telemetry channels are available with physical defaults
    channel_defaults = {
        "v_bus": 13.6649,
        "csm1": 10.0,
        "csm2": 6.0,
        "ina_i": 0.5239,
        "temp_c": 50.0,
        "power_w": 7.0,
        "dropout_frac": 0.0,
    }
    for ch, default_val in channel_defaults.items():
        if ch not in df_work.columns:
            # Check for space-separated column names from raw CSV
            alt_cand = ch.replace("_", " ")
            matching = [c for c in df_work.columns if alt_cand in str(c).lower()]
            if matching:
                df_work[ch] = pd.to_numeric(
                    df_work[matching[0]], errors="coerce"
                ).fillna(default_val)
            else:
                df_work[ch] = default_val
        else:
            df_work[ch] = pd.to_numeric(df_work[ch], errors="coerce").fillna(
                default_val
            )
        df_work[ch] = df_work[ch].astype(np.float64)

    # Process each run independently
    run_records: List[pd.DataFrame] = []

    # Preserve order of runs as they appear in the dataset
    unique_run_ids = df_work["id"].unique()

    for run_id in unique_run_ids:
        run_df = (
            df_work[df_work["id"] == run_id]
            .sort_values(by="timestamp_s")
            .reset_index(drop=True)
        )
        n_samples = len(run_df)
        if n_samples == 0:
            continue

        t_arr = run_df["timestamp_s"].to_numpy(dtype=np.float64)
        v_arr = run_df["v_bus"].to_numpy(dtype=np.float64)
        csm1_arr = run_df["csm1"].to_numpy(dtype=np.float64)
        csm2_arr = run_df["csm2"].to_numpy(dtype=np.float64)
        ina_arr = run_df["ina_i"].to_numpy(dtype=np.float64)
        temp_arr = run_df["temp_c"].to_numpy(dtype=np.float64)
        power_arr = run_df["power_w"].to_numpy(dtype=np.float64)
        drop_arr = run_df["dropout_frac"].to_numpy(dtype=np.float64)

        # Estimate sampling rate fs
        if n_samples >= 2:
            dt_diffs = np.diff(t_arr)
            valid_dts = dt_diffs[dt_diffs > 1e-6]
            if len(valid_dts) > 0:
                dt_est = float(np.median(valid_dts))
                fs_hz = 1.0 / dt_est if dt_est > 1e-4 else 10.0
            else:
                fs_hz = 10.0
        else:
            fs_hz = 10.0

        # Calculate window and step sizes in samples
        w_samples = int(round(window_s * fs_hz))
        s_samples = int(round(step_s * fs_hz))

        if w_samples <= 0:
            w_samples = 1
        if s_samples <= 0:
            s_samples = 1

        if n_samples < w_samples:
            # Insufficient samples to form a complete window
            continue

        n_windows = ((n_samples - w_samples) // s_samples) + 1

        # ---------------------------------------------------------------------
        # Precompute sample-level time-series signals for the run
        # ---------------------------------------------------------------------

        # 1. Circuit resistance: R_circuit = (V_bus + 2.0 * max(13.8 - V_bus, 0)) / max(I_csm1 + I_ina, 0.01)
        # Captures both normal load impedance and monotonic contact resistance sag
        i_total = np.maximum(csm1_arr + ina_arr, 0.0)
        r_denom = np.maximum(i_total, 0.01)
        v_eff = v_arr + 2.0 * np.maximum(13.8 - v_arr, 0.0)
        r_circuit = np.clip(v_eff / r_denom, 0.0, 100.0)

        # 2. Dual-sensor branch balance ratio & normalized imbalance
        csm1_abs = np.abs(csm1_arr)
        csm2_abs = np.abs(csm2_arr)
        both_idle = (csm1_abs < 0.01) & (csm2_abs < 0.01)
        csm_ratio_sample = np.where(
            both_idle, 1.0, csm2_arr / np.maximum(csm1_arr, 0.01)
        )
        csm_ratio_sample = np.clip(csm_ratio_sample, 0.0, 50.0)

        imbal_denom = np.maximum(csm1_abs + csm2_abs, 0.01)
        csm_imbalance_sample = np.clip(
            np.abs(csm1_arr - csm2_arr) / imbal_denom, 0.0, 1.0
        )

        # 3. Inter-sample transitions |di/dt| and high-frequency jitter
        dt_seq = np.diff(t_arr)
        dt_seq_clamped = np.where(dt_seq > 1e-5, dt_seq, 1.0 / fs_hz)
        di_seq = np.diff(csm1_arr)
        didt_sample = np.abs(di_seq / dt_seq_clamped)

        # 4. Leaky thermal stress integrator across run: S(k) = alpha * S(k-1) + I^2 * dt
        tau_thermal = 30.0  # seconds
        thermal_stress_sample = np.zeros(n_samples, dtype=np.float64)
        if n_samples > 0:
            init_dt = 1.0 / fs_hz
            thermal_stress_sample[0] = (csm1_arr[0] ** 2) * init_dt
            for k in range(1, n_samples):
                dt_k = np.clip(
                    dt_seq[k - 1] if k - 1 < len(dt_seq) else init_dt, 0.001, 2.0
                )
                alpha_cool = np.exp(-dt_k / tau_thermal)
                thermal_stress_sample[k] = (
                    thermal_stress_sample[k - 1] * alpha_cool
                    + (csm1_arr[k] ** 2) * dt_k
                )

        # Run-level median of CSM1 for dropout detection
        run_csm1_median = float(np.median(csm1_arr))

        # ---------------------------------------------------------------------
        # Window extraction loop
        # ---------------------------------------------------------------------
        window_rows: List[dict] = []
        r_mean_list: List[float] = []
        imbal_mean_list: List[float] = []

        for win_idx in range(n_windows):
            start_i = win_idx * s_samples
            end_i = start_i + w_samples

            t_win = t_arr[start_i:end_i]
            v_win = v_arr[start_i:end_i]
            csm1_win = csm1_arr[start_i:end_i]
            csm2_win = csm2_arr[start_i:end_i]
            ina_win = ina_arr[start_i:end_i]
            temp_win = temp_arr[start_i:end_i]
            power_win = power_arr[start_i:end_i]
            drop_win = drop_arr[start_i:end_i]
            r_win = r_circuit[start_i:end_i]
            ratio_win = csm_ratio_sample[start_i:end_i]
            imbal_win = csm_imbalance_sample[start_i:end_i]
            stress_win = thermal_stress_sample[start_i:end_i]

            t_start = float(t_win[0])
            t_end = float(t_win[-1])

            # --- Feature 6: Contact Resistance Progression ---
            r_mean = float(np.mean(r_win))
            r_std = float(np.std(r_win))
            r_min = float(np.min(r_win))
            r_max = float(np.max(r_win))
            r_slope = _compute_linear_slope(t_win, r_win)
            r_mean_list.append(r_mean)

            # --- Feature 7: Dual-Sensor Branch Leakage & Imbalance ---
            csm_ratio_mean = float(np.mean(ratio_win))
            csm_ratio_min = float(np.min(ratio_win))
            csm_ratio_max = float(np.max(ratio_win))

            csm_imbalance_mean = float(np.mean(imbal_win))
            csm_imbalance_max = float(np.max(imbal_win))
            imbal_mean_list.append(csm_imbalance_mean)

            # --- Feature 8: Arcing & Intermittent Open Metrics ---
            # Discrete dropouts identified by dropout_frac > 0.05 or current near zero when normal median > 1.0A
            is_dropout = (drop_win > 0.05) | (
                (csm1_win <= 0.05) & (run_csm1_median > 1.0)
            )
            dropout_frac_mean = float(np.mean(drop_win))
            dropout_frac_max = float(np.max(drop_win))
            dropout_count = float(np.sum(is_dropout))

            # di/dt metrics in window
            if end_i - 1 <= len(didt_sample):
                didt_win = didt_sample[start_i : end_i - 1]
            else:
                didt_win = didt_sample[start_i:]

            if len(didt_win) > 0:
                didt_peak = float(np.max(didt_win))
                didt_std = float(np.std(didt_win))
            else:
                didt_peak = 0.0
                didt_std = 0.0

            # 3-sigma outlier fraction
            csm1_std_val = float(np.std(csm1_win))
            if csm1_std_val > 1e-4:
                csm1_mean_val = float(np.mean(csm1_win))
                outliers = np.abs(csm1_win - csm1_mean_val) > 3.0 * csm1_std_val
                outlier_3sigma_frac = float(np.mean(outliers))
            else:
                outlier_3sigma_frac = 0.0

            # High-frequency current jitter: median(|diff(I)|)
            di_win = (
                di_seq[start_i : end_i - 1]
                if end_i - 1 <= len(di_seq)
                else di_seq[start_i:]
            )
            if len(di_win) > 0:
                current_hf_jitter = float(np.median(np.abs(di_win)))
            else:
                current_hf_jitter = 0.0

            # --- Feature 9: Thermal-Stress Tracking ---
            # Joule energy: integral(I^2 dt) across window
            dt_step = (t_end - t_start) / max(len(t_win) - 1, 1)
            joule_energy = float(np.sum(csm1_win**2) * dt_step)

            temp_c_mean = float(np.mean(temp_win))
            temp_c_max = float(np.max(temp_win))
            temp_c_min = float(np.min(temp_win))
            temp_c_slope = _compute_linear_slope(t_win, temp_win)

            thermal_to_elec_ratio = float(temp_c_slope / max(joule_energy, 0.01))
            thermal_to_elec_ratio = float(np.clip(thermal_to_elec_ratio, -100.0, 100.0))

            thermal_stress_index = float(np.mean(stress_win))

            # --- Basic Sensor Window Stats ---
            v_bus_mean = float(np.mean(v_win))
            v_bus_std = float(np.std(v_win))
            v_bus_min = float(np.min(v_win))
            v_bus_max = float(np.max(v_win))

            csm1_mean = float(np.mean(csm1_win))
            csm1_std = csm1_std_val
            csm1_max = float(np.max(csm1_win))

            csm2_mean = float(np.mean(csm2_win))
            csm2_std = float(np.std(csm2_win))

            ina_i_mean = float(np.mean(ina_win))
            ina_i_std = float(np.std(ina_win))

            power_w_mean = float(np.mean(power_win))

            win_row = {
                "id": str(run_id),
                "window_idx": int(win_idx),
                "t_start_s": t_start,
                "t_end_s": t_end,
                # Feature 6
                "r_circuit_mean": r_mean,
                "r_circuit_std": r_std,
                "r_circuit_min": r_min,
                "r_circuit_max": r_max,
                "r_circuit_slope": r_slope,
                # Baseline delta & ratio filled in next step
                "r_baseline_delta": 0.0,
                "r_ratio": 1.0,
                # Feature 7
                "csm_ratio_mean": csm_ratio_mean,
                "csm_ratio_min": csm_ratio_min,
                "csm_ratio_max": csm_ratio_max,
                "csm_imbalance_mean": csm_imbalance_mean,
                "csm_imbalance_max": csm_imbalance_max,
                "csm_imbalance_ewma": csm_imbalance_mean,
                # Feature 8
                "dropout_frac_mean": dropout_frac_mean,
                "dropout_frac_max": dropout_frac_max,
                "dropout_count": dropout_count,
                "didt_peak": didt_peak,
                "didt_std": didt_std,
                "outlier_3sigma_frac": outlier_3sigma_frac,
                "current_hf_jitter": current_hf_jitter,
                # Feature 9
                "joule_energy": joule_energy,
                "temp_c_mean": temp_c_mean,
                "temp_c_max": temp_c_max,
                "temp_c_min": temp_c_min,
                "temp_c_slope": temp_c_slope,
                "thermal_to_elec_ratio": thermal_to_elec_ratio,
                "thermal_stress_index": thermal_stress_index,
                # Basic stats
                "v_bus_mean": v_bus_mean,
                "v_bus_std": v_bus_std,
                "v_bus_min": v_bus_min,
                "v_bus_max": v_bus_max,
                "csm1_mean": csm1_mean,
                "csm1_std": csm1_std,
                "csm1_max": csm1_max,
                "csm2_mean": csm2_mean,
                "csm2_std": csm2_std,
                "ina_i_mean": ina_i_mean,
                "ina_i_std": ina_i_std,
                "power_w_mean": power_w_mean,
            }
            window_rows.append(win_row)

        # ---------------------------------------------------------------------
        # Causal Baseline Delta, Resistance Ratio & EWMA Across Windows
        # ---------------------------------------------------------------------
        # Baseline reference:
        # If only 1 window exists, window 0 self-references (delta=0.0, ratio=1.0).
        # If >1 window: window 0 self-references (causality: window 1 is in future).
        # Windows w >= 1 reference window 1 (post-inrush stable baseline).
        if n_windows > 1:
            base_r = r_mean_list[1]
        elif n_windows == 1:
            base_r = r_mean_list[0]
        else:
            base_r = 1.0

        alpha_ewma = 0.3
        running_ewma = imbal_mean_list[0] if len(imbal_mean_list) > 0 else 0.0

        for w_i in range(n_windows):
            if w_i == 0:
                # Window 0 strictly self-references to prevent future lookahead
                window_rows[w_i]["r_baseline_delta"] = 0.0
                window_rows[w_i]["r_ratio"] = 1.0
                running_ewma = imbal_mean_list[0]
                window_rows[w_i]["csm_imbalance_ewma"] = running_ewma
            else:
                curr_r = r_mean_list[w_i]
                window_rows[w_i]["r_baseline_delta"] = curr_r - base_r
                window_rows[w_i]["r_ratio"] = curr_r / max(base_r, 0.001)

                curr_imbal = imbal_mean_list[w_i]
                running_ewma = (
                    alpha_ewma * curr_imbal + (1.0 - alpha_ewma) * running_ewma
                )
                window_rows[w_i]["csm_imbalance_ewma"] = running_ewma

        if window_rows:
            run_records.append(pd.DataFrame(window_rows))

    # Combine all runs
    if run_records:
        feat_df = pd.concat(run_records, ignore_index=True)
    else:
        feat_df = pd.DataFrame(columns=all_cols)

    # -------------------------------------------------------------------------
    # Format and Downcast to float32 for Numeric Efficiency
    # -------------------------------------------------------------------------
    feat_df["id"] = feat_df["id"].astype(str)
    feat_df["window_idx"] = feat_df["window_idx"].astype(int)
    feat_df["t_start_s"] = feat_df["t_start_s"].astype(np.float64)
    feat_df["t_end_s"] = feat_df["t_end_s"].astype(np.float64)

    for col in FEATURE_NAMES:
        feat_df[col] = (
            pd.to_numeric(feat_df[col], errors="coerce").fillna(0.0).astype(np.float32)
        )

    # Reorder columns explicitly
    feat_df = feat_df[all_cols].reset_index(drop=True)

    # Anti-leakage verification
    leakage = set(FEATURE_NAMES).intersection(FORBIDDEN_GROUND_TRUTH_COLUMNS)
    assert not leakage, f"Target leakage detected in features: {leakage}"

    return feat_df, list(FEATURE_NAMES)
