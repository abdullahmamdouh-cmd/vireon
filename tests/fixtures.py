"""
Test Fixtures and Synthetic Generators for Hyundai Verna 2007 Diagnostic Pipeline.

Provides deterministic telemetry dataframes, physical constant references,
and oracle calculation functions for opaque-box testing.
"""

import os
import math
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union

# Physical & Electrical Constants for Hyundai Verna 2007 (12V)
VERNA_NOMINAL_VOLTAGE = 13.6649
VERNA_MIN_NORMAL_V = 10.8360
VERNA_MAX_NORMAL_V = 15.2320
VERNA_HARD_LOWER_V = 9.0
VERNA_HARD_UPPER_V = 16.0

# Hardware sensor constants (Arduino Uno + ACS712 + INA219)
ACS712_SENSITIVITY = 0.066       # 66 mV/A
VOLTAGE_DIVIDER_RATIO = 20.0 / 30.0  # 10k & 20k resistors -> 2/3
ADC_REF_VOLTAGE = 5.0
ADC_MAX_COUNTS = 1023.0

# Canonical guaranteed output schema columns from Ingestion
GUARANTEED_INGESTION_COLUMNS = [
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

# 5 Defined Fault Classes
FAULT_CLASSES = [
    "healthy",
    "high_contact_resistance",
    "overload",
    "partial_short",
    "intermittent_open",
]

# Physical Dropouts recorded in verna 2007.csv
KNOWN_DROPOUT_RUN_IDS = ["S04", "S10", "S14", "S16"]

# Paths to external benchmark resources
SAMPLE_VERNA_CSV_PATH = r"C:\Users\abdel\Downloads\verna 2007.csv"
SAMPLE_MESSAGE_TXT_PATH = r"C:\Users\abdel\Downloads\message.txt"


def adc_to_csm_current(raw_adc: float) -> float:
    """Hardware formula from message.txt: ADC -> CSM current in Amperes."""
    v_measured = (raw_adc / ADC_MAX_COUNTS) * ADC_REF_VOLTAGE
    v_sensor_out = v_measured / VOLTAGE_DIVIDER_RATIO
    current = (v_sensor_out - 2.50) / ACS712_SENSITIVITY
    return float(current)


def calculate_imputed_voltage_ina(power_w: float, ina_i_ma: float) -> float:
    """Physics formula: V = P / I_INA (converted from mA to A)."""
    i_a = ina_i_ma / 1000.0
    if abs(i_a) < 1e-6:
        return VERNA_NOMINAL_VOLTAGE
    v = power_w / i_a
    return float(np.clip(v, VERNA_HARD_LOWER_V, VERNA_HARD_UPPER_V))


def calculate_imputed_voltage_ohms(csm1_a: float, r_load: float) -> float:
    """Ohm's law fallback: V = I_csm1 * R_load."""
    v = csm1_a * r_load
    return float(np.clip(v, VERNA_HARD_LOWER_V, VERNA_HARD_UPPER_V))


def create_synthetic_raw_verna_df(
    run_id: str = "S01",
    n_samples: int = 50,
    fs_hz: float = 10.0,
    include_dropouts: bool = False,
    voltage_mean: float = 13.66,
    csm1_mean: float = 8.5,
    csm2_mean: float = 5.5,
    temp_initial: float = 40.0,
    temp_slope: float = 0.15,
    time_col_name: str = "timestamp_s",
) -> pd.DataFrame:
    """Generate raw un-imputed synthetic Verna telemetry dataframe."""
    np.random.seed(42 + hash(run_id) % 1000)
    timestamps = np.arange(n_samples, dtype=np.float64) / fs_hz
    
    # Voltage with small ripple
    v = voltage_mean + np.random.normal(0, 0.05, n_samples)
    
    # Currents
    csm1 = csm1_mean + np.random.normal(0, 0.2, n_samples)
    csm2 = csm2_mean + np.random.normal(0, 0.15, n_samples)
    ina_ma = (csm1 * 40.0) + np.random.normal(0, 5.0, n_samples)
    power_w = v * (ina_ma / 1000.0)
    
    # Temperature with steady rise
    temp = temp_initial + temp_slope * timestamps + np.random.normal(0, 0.1, n_samples)
    
    dropout_frac = np.zeros(n_samples)
    if include_dropouts:
        drop_indices = np.random.choice(n_samples, size=max(1, int(n_samples * 0.1)), replace=False)
        v[drop_indices] = np.nan
        dropout_frac[drop_indices] = 1.0

    df = pd.DataFrame({
        "id": run_id,
        time_col_name: timestamps,
        "v mean": v,
        "csm1 mean A": csm1,
        "csm2 mean A": csm2,
        "csm ratio": csm2 / np.maximum(csm1, 0.001),
        "ina i mean mA": ina_ma,
        "temp mean C": temp,
        "power mean W": power_w,
        "dropout frac": dropout_frac,
    })
    return df


def create_scenario_telemetry(scenario_name: str, duration_s: float = 30.0, fs_hz: float = 10.0) -> pd.DataFrame:
    """
    Generate synthetic telemetry for Tier 4 Real-World Scenarios:
    1. cold_start: deep cranking sag to 9.2V for 0.8s, then 14.4V alternator charging.
    2. intermittent_arcing: sporadic dropouts to 0A with di/dt spikes > 60 A/s.
    3. heavy_overload: sustained 25A current with severe temperature rise > 0.35 °C/s.
    4. partial_short: heavy branch current imbalance (CSM1 = 18A, CSM2 = 3A).
    5. contact_oxidation: progressive increase in R_circuit from 1.2 to 2.5 Ohm.
    """
    n_samples = int(duration_s * fs_hz)
    t = np.arange(n_samples, dtype=np.float64) / fs_hz
    np.random.seed(101)

    if scenario_name == "cold_start":
        # First 0.8s cranking sag, then charging
        v = np.full(n_samples, 14.2)
        crank_mask = t < 0.8
        v[crank_mask] = 9.2 + np.random.normal(0, 0.1, crank_mask.sum())
        v[~crank_mask] += 0.15 * np.sin(2 * np.pi * 30 * t[~crank_mask])  # alternator ripple
        csm1 = np.where(crank_mask, 28.0, 8.0)
        csm2 = np.where(crank_mask, 14.0, 5.0)
        ina_ma = csm1 * 35.0
        power_w = v * (ina_ma / 1000.0)
        temp = 25.0 + 0.05 * t
        drop_frac = np.zeros(n_samples)

    elif scenario_name == "intermittent_arcing":
        v = 13.8 + np.random.normal(0, 0.05, n_samples)
        csm1 = np.full(n_samples, 9.0)
        # Dropouts every 2 seconds for 0.2 seconds
        arc_mask = ((t % 2.0) < 0.2)
        csm1[arc_mask] = 0.0
        csm2 = csm1 * 0.65
        ina_ma = csm1 * 40.0
        power_w = v * (ina_ma / 1000.0)
        temp = 42.0 + 0.08 * t
        drop_frac = np.where(arc_mask, 1.0, 0.0)

    elif scenario_name == "heavy_overload":
        v = 12.8 + np.random.normal(0, 0.05, n_samples)
        csm1 = 25.0 + np.random.normal(0, 0.5, n_samples)
        csm2 = 16.0 + np.random.normal(0, 0.4, n_samples)
        ina_ma = 1200.0 + np.random.normal(0, 20.0, n_samples)
        power_w = v * (ina_ma / 1000.0)
        # Fast thermal runaway
        temp = 40.0 + 0.85 * t
        drop_frac = np.zeros(n_samples)

    elif scenario_name == "partial_short":
        v = 13.0 + np.random.normal(0, 0.08, n_samples)
        csm1 = 18.0 + np.random.normal(0, 0.3, n_samples)
        csm2 = 2.5 + np.random.normal(0, 0.1, n_samples)  # Severe leakage imbalance
        ina_ma = 950.0 + np.random.normal(0, 15.0, n_samples)
        power_w = v * (ina_ma / 1000.0)
        temp = 55.0 + 0.30 * t
        drop_frac = np.zeros(n_samples)

    elif scenario_name == "contact_oxidation":
        # Progressively dropping voltage, rising resistance
        r_prog = 1.2 + (1.3 / duration_s) * t
        csm1 = 10.0 + np.random.normal(0, 0.2, n_samples)
        csm2 = 6.5 + np.random.normal(0, 0.15, n_samples)
        v = np.clip(14.0 - 0.08 * (t / duration_s) * 15.0, 10.5, 14.5)
        ina_ma = 450.0 + np.random.normal(0, 10.0, n_samples)
        power_w = v * (ina_ma / 1000.0)
        temp = 45.0 + 0.22 * t
        drop_frac = np.zeros(n_samples)

    else:
        raise ValueError(f"Unknown scenario: {scenario_name}")

    df = pd.DataFrame({
        "id": f"SCEN_{scenario_name.upper()}",
        "timestamp_s": t,
        "v_bus": v,
        "csm1": csm1,
        "csm2": csm2,
        "csm_ratio": csm2 / np.maximum(csm1, 0.001),
        "ina_i": ina_ma / 1000.0,
        "temp_c": temp,
        "power_w": power_w,
        "dropout_frac": drop_frac,
    })
    return df
