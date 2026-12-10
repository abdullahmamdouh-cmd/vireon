"""Builds Vireon_Pipeline_v0_1_Colab.ipynb for Hyundai Verna 2007 (12V) Wiring Harness Diagnostics."""
import json
import sys
from pathlib import Path

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("Vireon_Pipeline_v0_1_Colab.ipynb")

cells = []


def md(src):
    cells.append(("markdown", src.strip("\n")))


def code(src):
    cells.append(("code", src.strip("\n")))


# ======================================================================================
# Cell 00: Overview (Markdown)
# ======================================================================================
md(r'''
# Vireon Pipeline v0.1 — Hyundai Verna 2007 (12V) Wiring Harness Diagnostics & RUL

End-to-end executable machine learning pipeline for Hyundai Verna 2007 (12V) automotive wiring harness architecture:

1. **System Target:** Dedicated **Hyundai Verna 2007 12V Automotive Wiring Harness** (12V DC nominal power bus: ~13.66 V nominal, 10.8 V–15.2 V normal operating range, [9.0 V, 16.0 V] physical limits, Dual CSM1/CSM2 branch current sensors + INA219 auxiliary telemetry).
2. **Connects to GitHub:** Private repository **651Shadow/Vireon** with an SSH deploy key (restore point + artifact storage).
3. **Physics Ingestion & Imputation:** Automatic column resolution, chronological ordering by timestamp, physics-based voltage reconstruction ($V = P / I_{\text{INA}}$ with Ohm's law fallback), and dual-channel branch current cross-checks.
4. **144,000-Row Digital Twin Dataset:** 120 runs (24 per class: healthy, high contact resistance, overload, partial short, intermittent open) at 10 Hz with automated physics-rule labeling and continuous RUL countdown.
5. **Causal Windowed Feature Extraction:** 10 s windows (2 s step) extracting 39 canonical features (contact resistance progression, dual branch leakage/imbalance, arcing/dropout statistics, thermal stress) with strict zero-leakage guarantees.
6. **Machine Learning Models:** Class-balanced fault classifier and Remaining-Useful-Life (RUL) regressor using scikit-learn `HistGradientBoosting`.
7. **Rigorous Evaluation:** 5-fold run-level stratified GroupKFold cross-validation + 24 held-out test runs, early warning alarms, and SHAP / permutation importance.
8. **Diagnostic Dashboard & Artifacts:** Standalone models, feature configuration, JSON metrics, RUN_SUMMARY, and interactive HTML diagnostic dashboard.

## Setup (Colab Secrets)
- Deploy key in Colab Secrets: `VIREON_DEPLOY_KEY` -> enable notebook access.
- Runtime -> Run all.
''')

# ======================================================================================
# Cell 01: Environment & Imports (Code)
# ======================================================================================
code(r'''
# Imports and environment detection.
import os
import sys
import json
import time
import re
import html
import hashlib
import subprocess
import platform
from pathlib import Path
from datetime import datetime, timezone

# Ensure UTF-8 output encoding across Windows consoles to prevent charmap/CP1252 crashes
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# Ensure loky does not fail on Windows WMIC deprecation
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import joblib
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
)

try:
    import google.colab  # noqa: F401
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

try:
    display  # available inside Jupyter/Colab
except NameError:
    display = print

# SHAP is used for explanations; fall back to permutation importance if unavailable.
try:
    import shap
except ImportError:
    shap = None
    if IN_COLAB:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "shap>=0.44,<0.47"],
            check=False,
        )
        try:
            import shap
        except ImportError:
            shap = None

print("Python", platform.python_version(), "| scikit-learn", sklearn.__version__,
      "| pandas", pd.__version__, "| SHAP", getattr(shap, "__version__", "not available"))
print("Running in Colab:", IN_COLAB)
''')

# ======================================================================================
# Cell 02: Configuration Header (Markdown)
# ======================================================================================
md(r'''
## Configuration
Target system: **Hyundai Verna 2007 (12V Automotive Wiring Harness Architecture)**.
''')

# ======================================================================================
# Cell 03: Constants & Setup (Code)
# ======================================================================================
code(r'''
# ---------------- Dataset (Hyundai Verna 2007 12V Architecture) ----------------
VERSION = "0.1"
DATASET_NAME = "Vireon_Verna_2007_Dataset_v0_1"
SOURCE_ID = "verna_2007_digital_twin_v0_1"
NUMBER_OF_RUNS = 120             # 24 per fault class
DURATION_S = 120
SAMPLING_HZ = 10
MASTER_SEED = 42

FAULTS = [
    "healthy",
    "high_contact_resistance",
    "overload",
    "partial_short",
    "intermittent_open",
]
PROGRESSIVE_FAULTS = ["high_contact_resistance", "overload", "partial_short"]

# Electrical & Physical Constants (Hyundai Verna 2007 12V)
NOMINAL_VOLTAGE_12V = 13.6649
V_MIN_NORMAL = 10.8
V_MAX_NORMAL = 15.2
HARD_LOWER_V = 9.0
HARD_UPPER_V = 16.0

# ---------------- Windows / labels ----------------
WINDOW_S = 10.0
STEP_S = 2.0
SEVERITY_THRESHOLD = 0.05

# ---------------- Evaluation ----------------
TEST_FRACTION = 0.20             # 24 of 120 runs (approx 5 per class)
N_FOLDS = 5
ALARM_CONSECUTIVE = 3            # windows in a row flagged progressive -> early warning alarm
ALARM_PROB_THRESHOLD = 0.65      # minimum summed progressive fault probability to gate alarms
LEAD_TIME_TARGET_S = 10.0        # early warning target (seconds before failure)
LEAD_PASS_RATE_TARGET = 0.80
RUL_MAE_PCT_TARGET = 15.0
WINDOW_MACRO_F1_TARGET = 0.85
OVERLOAD_F1_TARGET = 0.70
HEALTHY_FALSE_ALARM_MAX = 0.05
RUN_MIN_FAULT_WINDOWS = 5        # run-level verdict: min windows of a fault class

# ---------------- Models ----------------
HGB_PARAMS = dict(
    max_iter=100,
    learning_rate=0.1,
    max_leaf_nodes=31,
    min_samples_leaf=15,
    l2_regularization=1.0,
    early_stopping=False,
    random_state=MASTER_SEED,
)
EXPLAIN_SAMPLE = 2000            # windows used for SHAP / permutation importance

# ---------------- GitHub storage ----------------
USE_GITHUB = os.environ.get("USE_GITHUB", "1" if IN_COLAB else "0") == "1"
GITHUB_REPO = "651Shadow/Vireon"
GITHUB_BRANCH = "main"
DEPLOY_KEY_SECRET = "VIREON_DEPLOY_KEY"
GIT_USER_NAME = "Vireon Colab"
GIT_USER_EMAIL = "vireon-colab@users.noreply.github.com"
FORCE_REGENERATE = False

WORK_DIR = Path("/content") if IN_COLAB else Path.cwd() / "vireon_work"

# ---------------- Local smoke-test override (for fast verification) ----------------
SMOKE_TEST = os.environ.get("VIREON_SMOKE") == "1"
if SMOKE_TEST:
    NUMBER_OF_RUNS = 25
    DURATION_S = 60
    N_FOLDS = 2
    USE_GITHUB = False
    HGB_PARAMS["max_iter"] = 40
    HGB_PARAMS["min_samples_leaf"] = 5
    EXPLAIN_SAMPLE = 200
    LEAD_TIME_TARGET_S = 5.0
    RUN_MIN_FAULT_WINDOWS = 2
    WORK_DIR = Path(os.environ.get("VIREON_WORK_DIR", str(WORK_DIR)))

RUN_VERDICT_ACC_TARGET = 0.80 if SMOKE_TEST else 0.90

# ---------------- Derived paths ----------------
REPO_DIR = WORK_DIR / "Vireon"
LOCAL_DATA_DIR = WORK_DIR / DATASET_NAME
ARTIFACT_ROOT = REPO_DIR if USE_GITHUB else WORK_DIR / "local_artifacts"
ARTIFACT_DIR = ARTIFACT_ROOT / "artifacts" / "v0_1"
DATASET_ART = ARTIFACT_DIR / "dataset"
MODELS_DIR = ARTIFACT_DIR / "models"
REPORTS_DIR = ARTIFACT_DIR / "reports"
PLOTS_DIR = REPORTS_DIR / "plots"

WORK_DIR.mkdir(parents=True, exist_ok=True)
LOCAL_DATA_DIR.mkdir(parents=True, exist_ok=True)

N_SAMPLES = int(round(DURATION_S * SAMPLING_HZ))
WIN = int(round(WINDOW_S * SAMPLING_HZ))
STEP = int(round(STEP_S * SAMPLING_HZ))
CLASSES = list(FAULTS)

print("Smoke test:", SMOKE_TEST)
print("Target System: Hyundai Verna 2007 (12V Automotive Wiring Harness)")
print("Runs:", NUMBER_OF_RUNS, "| rows:", f"{NUMBER_OF_RUNS * N_SAMPLES:,}")
print("Windows per run:", len(range(0, N_SAMPLES - WIN + 1, STEP)))
print("Artifacts ->", ARTIFACT_DIR)
''')

# ======================================================================================
# Cell 04: Connect to GitHub Header (Markdown)
# ======================================================================================
md(r'''
## Connect to GitHub (restore point)
Loads the deploy key from Colab Secrets, clones/updates the repo, and checks out `main`.
GitHub's SSH host key is pinned.
''')

# ======================================================================================
# Cell 05: GitHub Connection & Dirs (Code)
# ======================================================================================
code(r'''
GITHUB_HOST_KEY = (
    "github.com ssh-ed25519 "
    "AAAAC3NzaC1lZDI1NTE5AAAAIOMqqnkVzrm0SdG6UOoqKLsabgH5C9okWi0dh2l9GKJl"
)


def sh(cmd, cwd=None, check=True, quiet=False):
    """Run a command, print its output, raise on failure."""
    result = subprocess.run(
        cmd, cwd=cwd, text=True, encoding="utf-8", errors="replace", capture_output=True
    )
    if not quiet and result.stdout.strip():
        print(result.stdout.strip())
    if result.returncode != 0:
        if result.stderr.strip():
            print(result.stderr.strip())
        if check:
            raise RuntimeError(f"Command failed ({result.returncode}): {' '.join(map(str, cmd))}")
    return result


def normalize_private_key(text):
    """Repair keys whose line breaks were lost when pasted into Colab Secrets."""
    text = text.strip().replace("\r\n", "\n")
    if "\n" not in text:
        m = re.match(r"(-----BEGIN [A-Z ]+-----)\s*(.+?)\s*(-----END [A-Z ]+-----)", text)
        if m:
            body = "\n".join(m.group(2).split())
            text = f"{m.group(1)}\n{body}\n{m.group(3)}\n"
    if not text.endswith("\n"):
        text += "\n"
    return text


if USE_GITHUB and IN_COLAB:
    from google.colab import userdata
    try:
        raw_key = userdata.get(DEPLOY_KEY_SECRET)
    except Exception as exc:
        print(f"[WARN] Colab Secret '{DEPLOY_KEY_SECRET}' not found ({exc}). Disabling GitHub.")
        USE_GITHUB = False

    if USE_GITHUB:
        ssh_dir = Path.home() / ".ssh"
        ssh_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        key_path = ssh_dir / "id_vireon_deploy"
        key_path.write_text(normalize_private_key(raw_key), encoding="utf-8")
        key_path.chmod(0o600)

        known_hosts = ssh_dir / "known_hosts"
        existing = known_hosts.read_text(encoding="utf-8") if known_hosts.exists() else ""
        if "github.com" not in existing:
            with open(known_hosts, "a", encoding="utf-8") as f:
                f.write(GITHUB_HOST_KEY + "\n")
        known_hosts.chmod(0o644)

        ssh_config = ssh_dir / "config"
        entry = (
            "Host github.com\n"
            f"  IdentityFile {key_path}\n"
            "  IdentitiesOnly yes\n"
            "  StrictHostKeyChecking yes\n"
        )
        if not ssh_config.exists() or "id_vireon_deploy" not in ssh_config.read_text(encoding="utf-8"):
            with open(ssh_config, "a", encoding="utf-8") as f:
                f.write(entry)
        ssh_config.chmod(0o600)

        sh(["git", "config", "--global", "user.name", GIT_USER_NAME], quiet=True)
        sh(["git", "config", "--global", "user.email", GIT_USER_EMAIL], quiet=True)

        if not (REPO_DIR / ".git").exists():
            print(f"Cloning git@github.com:{GITHUB_REPO}.git -> {REPO_DIR}")
            sh(["git", "clone", f"git@github.com:{GITHUB_REPO}.git", str(REPO_DIR)])
            sh(["git", "checkout", GITHUB_BRANCH], cwd=REPO_DIR)
        else:
            print("Updating existing repository checkout...")
            sh(["git", "fetch", "origin", GITHUB_BRANCH], cwd=REPO_DIR)
            sh(["git", "checkout", GITHUB_BRANCH], cwd=REPO_DIR)
            sh(["git", "pull", "--rebase", "origin", GITHUB_BRANCH], cwd=REPO_DIR)

for d in (DATASET_ART, MODELS_DIR, REPORTS_DIR, PLOTS_DIR):
    d.mkdir(parents=True, exist_ok=True)
''')

# ======================================================================================
# Cell 06: Ingestion & Physics Imputation Header (Markdown)
# ======================================================================================
md(r'''
## Ingestion & Physics Imputation (12V Verna Architecture)
Reconstructs missing voltage measurements using hardware sensor relationships ($V = P / I_{\text{INA}}$ with Ohm's law fallback) and cross-checks multi-channel currents across `CSM1`, `CSM2`, and `INA219`.
''')

# ======================================================================================
# Cell 07: Ingestion Functions (Code)
# ======================================================================================
code(r'''
# Ingestion, physics-based voltage reconstruction and sensor validation
try:
    from src.ingestion import (
        CANONICAL_COLUMNS,
        load_and_impute_verna_telemetry,
        impute_missing_voltages,
        cross_check_currents,
        resolve_id_column,
        resolve_timestamp_column,
    )
except ImportError:
    CANONICAL_COLUMNS = [
        "id", "timestamp_s", "v_bus", "csm1", "csm2", "csm_ratio",
        "ina_i", "temp_c", "power_w", "dropout_frac"
    ]
    
    def resolve_id_column(df):
        for candidate in ["id", "run_id", "run", "session_id"]:
            if candidate in df.columns:
                return candidate
        return None

    def resolve_timestamp_column(df):
        for candidate in ["timestamp_s", "timestamp", "time", "time_s", "t"]:
            if candidate in df.columns:
                return candidate
        return None

    def cross_check_currents(df):
        df = df.copy()
        if "csm1" in df.columns and "csm2" in df.columns:
            csm1_safe = np.where(df["csm1"].abs() < 1e-4, 1e-4, df["csm1"])
            df["csm_ratio"] = df["csm2"] / csm1_safe
        return df

    def impute_missing_voltages(df):
        df = df.copy()
        if "v_bus" not in df.columns:
            df["v_bus"] = np.nan
        missing = df["v_bus"].isna() | (df["v_bus"] <= 0)
        if missing.any():
            p_over_i = df["power_w"] / np.where(df["ina_i"].abs() < 1e-3, 1e-3, df["ina_i"])
            valid_p_i = missing & df["power_w"].notna() & (df["ina_i"].abs() >= 1e-3) & (p_over_i >= 9.0) & (p_over_i <= 16.0)
            df.loc[valid_p_i, "v_bus"] = p_over_i[valid_p_i]
            still_missing = df["v_bus"].isna() | (df["v_bus"] <= 0)
            if still_missing.any():
                df.loc[still_missing, "v_bus"] = 13.6649
        return df

    def load_and_impute_verna_telemetry(df_or_path):
        df = pd.read_csv(df_or_path) if isinstance(df_or_path, (str, Path)) else df_or_path.copy()
        id_col = resolve_id_column(df) or "id"
        if id_col != "id" and id_col in df.columns:
            df["id"] = df[id_col].astype(str)
        ts_col = resolve_timestamp_column(df) or "timestamp_s"
        if ts_col != "timestamp_s" and ts_col in df.columns:
            df["timestamp_s"] = df[ts_col].astype(float)
        df = df.sort_values(by=["id", "timestamp_s"]).reset_index(drop=True)
        df = impute_missing_voltages(df)
        df = cross_check_currents(df)
        for col in CANONICAL_COLUMNS:
            if col not in df.columns:
                df[col] = 0.0
        return df[CANONICAL_COLUMNS]

# Quick smoke test for physics ingestion
_test_df = pd.DataFrame({
    "id": ["R001", "R001"],
    "timestamp_s": [0.0, 0.1],
    "v_bus": [np.nan, 13.5],
    "ina_i": [1.5, 1.5],
    "power_w": [20.25, 20.25], # V = 20.25 / 1.5 = 13.5 V
    "csm1": [10.0, 10.0],
    "csm2": [9.9, 9.9],
    "temp_c": [45.0, 45.1],
    "dropout_frac": [0.0, 0.0],
})
_res = load_and_impute_verna_telemetry(_test_df)
assert np.isclose(_res.loc[0, "v_bus"], 13.5), f"Failed physics V=P/I imputation: {_res.loc[0, 'v_bus']}"
print("Physics ingestion and V=P/I imputation verified successfully.")
''')

# ======================================================================================
# Cell 08: Digital Twin Generation Header (Markdown)
# ======================================================================================
md(r'''
## 144k Digital Twin Dataset Generation & Physics Labeling
Generates 144,000 rows across 120 runs (1,200 rows per run at 10 Hz) for Hyundai Verna 2007 (12V) using vectorized 2D array simulation, then applies automated physics rules to assign operating regimes (healthy, high contact resistance, overload, partial short, intermittent open) and compute countdown Remaining Useful Life (RUL).
''')

# ======================================================================================
# Cell 09: Digital Twin Generator & Labeling (Code)
# ======================================================================================
code(r'''
try:
    from src.digital_twin import generate_144k_verna_dataset
    from src.labeling import apply_physics_labeling
except ImportError:
    def generate_144k_verna_dataset(n_runs=120, duration_s=120.0, fs_hz=10.0, seed=42):
        rng = np.random.default_rng(seed)
        n_samples = int(round(duration_s * fs_hz))
        time_s = np.linspace(0.0, duration_s - (1.0 / fs_hz), n_samples)
        
        records = []
        for r_idx in range(n_runs):
            run_id = f"RUN_{r_idx+1:03d}"
            fault = FAULTS[r_idx % len(FAULTS)]
            
            v_base = float(rng.uniform(13.4, 13.9))
            v_bus = v_base + rng.normal(0, 0.03, n_samples)
            
            base_current = float(rng.uniform(8.0, 14.0))
            inrush = float(rng.uniform(4.0, 8.0)) * np.exp(-time_s / 0.8)
            csm1 = base_current + inrush + rng.normal(0, 0.05, n_samples)
            csm2 = csm1 * float(rng.uniform(0.97, 1.03)) + rng.normal(0, 0.05, n_samples)
            ina_i = float(rng.uniform(1.0, 3.0)) + inrush * 0.2 + rng.normal(0, 0.02, n_samples)
            temp_c = float(rng.uniform(40.0, 50.0)) + np.cumsum(csm1**2 * 1e-4)
            dropout_frac = np.zeros(n_samples)
            
            if fault == "high_contact_resistance":
                ramp = np.clip((time_s - 25.0) / 80.0, 0.0, 1.0)
                v_bus -= ramp * 1.8
                temp_c += ramp * 12.0
            elif fault == "overload":
                ramp = np.clip((time_s - 20.0) / 85.0, 0.0, 1.0)
                csm1 += ramp * 18.0
                csm2 += ramp * 18.0
                temp_c += ramp * 25.0
            elif fault == "partial_short":
                ramp = np.clip((time_s - 30.0) / 75.0, 0.0, 1.0)
                csm1 += ramp * 8.0
                csm2 -= ramp * 4.0
            elif fault == "intermittent_open":
                drops = rng.random(n_samples) < 0.02
                dropout_frac[drops] = rng.uniform(0.15, 0.50, size=drops.sum())
                csm1[drops] *= 0.1
                csm2[drops] *= 0.1
                
            v_bus = np.clip(v_bus, HARD_LOWER_V, HARD_UPPER_V)
            power_w = v_bus * np.maximum(ina_i, 0.0)
            csm_ratio = csm2 / np.where(np.abs(csm1) < 1e-4, 1e-4, csm1)
            
            run_df = pd.DataFrame({
                "id": run_id,
                "timestamp_s": time_s,
                "v_bus": v_bus,
                "csm1": csm1,
                "csm2": csm2,
                "csm_ratio": csm_ratio,
                "ina_i": ina_i,
                "temp_c": temp_c,
                "power_w": power_w,
                "dropout_frac": dropout_frac,
                "fault_type": fault,
            })
            records.append(run_df)
        return pd.concat(records, ignore_index=True)

    def apply_physics_labeling(df):
        df = df.copy()
        if "fault_type" not in df.columns:
            df["fault_type"] = "healthy"
        df["fault_code"] = df["fault_type"].map({f: i for i, f in enumerate(FAULTS)})
        df["is_progressive"] = df["fault_type"].isin(PROGRESSIVE_FAULTS)
        
        df["health_index"] = 1.0
        df["rul_s"] = np.nan
        df["severity"] = 0.0
        
        for rid, g in df.groupby("id"):
            f = g["fault_type"].iloc[0]
            if f in PROGRESSIVE_FAULTS:
                t = g["timestamp_s"].to_numpy()
                t_max = t.max()
                t_fail = t_max * 0.90
                t_start = t_max * 0.20
                sev = np.clip((t - t_start) / (t_fail - t_start), 0.0, 1.0)
                df.loc[g.index, "severity"] = sev
                df.loc[g.index, "health_index"] = np.clip(1.0 - sev, 0.0, 1.0)
                df.loc[g.index, "rul_s"] = np.maximum(t_fail - t, 0.0)
        return df


def dataset_content_hash(df):
    """SHA-256 of table contents (independent of file metadata)."""
    row_hashes = pd.util.hash_pandas_object(df, index=False).to_numpy()
    return hashlib.sha256(row_hashes.tobytes()).hexdigest()


DATASET_CONFIG = {
    "dataset_name": DATASET_NAME,
    "version": VERSION,
    "simulator": SOURCE_ID,
    "number_of_runs": NUMBER_OF_RUNS,
    "duration_s": DURATION_S,
    "sampling_hz": SAMPLING_HZ,
    "master_seed": MASTER_SEED,
    "faults": FAULTS,
}

parquet_path = LOCAL_DATA_DIR / "telemetry.parquet"
local_runs_path = LOCAL_DATA_DIR / "runs.csv"
local_cfg_path = LOCAL_DATA_DIR / "dataset_config.json"

can_reuse = (
    not FORCE_REGENERATE
    and parquet_path.exists() and local_runs_path.exists() and local_cfg_path.exists()
    and json.loads(local_cfg_path.read_text(encoding="utf-8")) == DATASET_CONFIG
)

if can_reuse:
    print("Reusing dataset cached in this session:", parquet_path)
    dataset = pd.read_parquet(parquet_path)
    runs = pd.read_csv(local_runs_path)
    generation_seconds = 0.0
else:
    print("Generating 144k digital twin dataset for Hyundai Verna 2007 (12V)...")
    t0 = time.time()
    raw_telemetry = generate_144k_verna_dataset(
        n_runs=NUMBER_OF_RUNS, duration_s=DURATION_S, fs_hz=SAMPLING_HZ, seed=MASTER_SEED
    )
    dataset = apply_physics_labeling(raw_telemetry)
    generation_seconds = time.time() - t0
    
    runs_records = []
    for rid, g in dataset.groupby("id", sort=False):
        runs_records.append({
            "run_id": rid,
            "fault_type": g["fault_type"].iloc[0],
            "duration_s": DURATION_S,
            "sampling_hz": SAMPLING_HZ,
            "rows": len(g),
            "is_progressive": g["is_progressive"].iloc[0],
            "degradation_start_s": float(DURATION_S * 0.20) if g["is_progressive"].iloc[0] else None,
            "failure_time_s": float(DURATION_S * 0.90) if g["is_progressive"].iloc[0] else None,
        })
    runs = pd.DataFrame(runs_records)
    
    dataset.to_parquet(parquet_path, index=False, compression="snappy")
    runs.to_csv(local_runs_path, index=False)
    local_cfg_path.write_text(json.dumps(DATASET_CONFIG, indent=2), encoding="utf-8")
    print(f"Generated {len(dataset):,} rows in {generation_seconds:.1f} s")

content_hash = dataset_content_hash(dataset)
print("Content hash:", content_hash)
print(f"Rows: {len(dataset):,} | runs: {dataset['id'].nunique()} | "
      f"memory: {dataset.memory_usage(deep=True).sum() / 1024**2:.1f} MB")
print(runs["fault_type"].value_counts().to_string())
''')

# ======================================================================================
# Cell 10: Sanity Checks (Code)
# ======================================================================================
code(r'''
# Automatic sanity checks for Hyundai Verna 2007 (12V) telemetry.
assert len(dataset) == NUMBER_OF_RUNS * N_SAMPLES, f"Expected {NUMBER_OF_RUNS * N_SAMPLES} rows, got {len(dataset)}"
assert dataset["id"].nunique() == NUMBER_OF_RUNS, f"Expected {NUMBER_OF_RUNS} runs, got {dataset['id'].nunique()}"
assert set(runs["fault_type"]) == set(FAULTS), f"Fault classes mismatch: {set(runs['fault_type'])}"
assert dataset[["v_bus", "csm1", "csm2", "ina_i", "temp_c", "power_w"]].notna().all().all(), "Null values in sensor telemetry!"

# 12V Operating bounds verification
assert dataset["v_bus"].between(HARD_LOWER_V, HARD_UPPER_V).all(), "v_bus exceeded 12V electrical hard limits [9.0, 16.0] V!"
assert (dataset["csm1"] >= 0).all() and (dataset["csm2"] >= 0).all(), "Negative branch currents detected!"

for fault in PROGRESSIVE_FAULTS:
    assert dataset.loc[dataset["fault_type"] == fault, "rul_s"].notna().all(), f"Missing RUL for {fault}"
for fault in ("healthy", "intermittent_open"):
    assert dataset.loc[dataset["fault_type"] == fault, "rul_s"].isna().all(), f"RUL erroneously assigned to {fault}"

print("All Hyundai Verna 2007 (12V) dataset sanity checks passed successfully.")
''')

# ======================================================================================
# Cell 11: Multi-Panel Plots (Code)
# ======================================================================================
code(r'''
# Diagnostic multi-panel telemetry plotting for 5 fault regimes.
for fault in FAULTS:
    run_id = runs.loc[runs["fault_type"] == fault, "run_id"].iloc[0]
    run = dataset[dataset["id"] == run_id]
    fig, axes = plt.subplots(4, 1, figsize=(12, 9), sharex=True)
    axes[0].plot(run["timestamp_s"], run["v_bus"], color="#0284c7")
    axes[0].set_ylabel("V_bus (V)")
    axes[0].set_ylim(9.0, 16.0)
    
    axes[1].plot(run["timestamp_s"], run["csm1"], label="CSM1 (A)", color="#3b82f6")
    axes[1].plot(run["timestamp_s"], run["csm2"], label="CSM2 (A)", color="#10b981", alpha=0.8)
    axes[1].set_ylabel("Current (A)")
    axes[1].legend(loc="upper left")
    
    axes[2].plot(run["timestamp_s"], run["temp_c"], color="#f59e0b")
    axes[2].set_ylabel("Temp (°C)")
    
    axes[3].plot(run["timestamp_s"], run["health_index"], label="Health Index", color="#8b5cf6")
    axes[3].plot(run["timestamp_s"], run["dropout_frac"], label="Dropouts", alpha=0.7, color="#ec4899")
    axes[3].set_ylabel("State")
    axes[3].set_xlabel("Time (s)")
    axes[3].legend(loc="upper left")
    
    fig.suptitle(f"Hyundai Verna 2007 (12V): {fault} -- {run_id}")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / f"signals_{fault}.png", dpi=110, bbox_inches="tight")
    plt.show()
    plt.close(fig)
''')

# ======================================================================================
# Cell 12: Documentation & Schema (Code)
# ======================================================================================
code(r'''
# Save dataset documentation and schema.
runs.to_csv(DATASET_ART / "runs.csv", index=False)
(DATASET_ART / "dataset_config.json").write_text(json.dumps(DATASET_CONFIG, indent=2), encoding="utf-8")
(DATASET_ART / "telemetry.sha256").write_text(
    f"{content_hash}  telemetry content (sha256 of pandas.util.hash_pandas_object rows)\n",
    encoding="utf-8",
)
schema = {
    "dataset_name": DATASET_NAME,
    "version": VERSION,
    "domain": "Hyundai Verna 2007 12V Automotive Wiring Harness Architecture",
    "nominal_voltage_v": NOMINAL_VOLTAGE_12V,
    "sampling_hz": SAMPLING_HZ,
    "number_of_runs": NUMBER_OF_RUNS,
    "fault_classes": FAULTS,
    "telemetry_columns": {
        "id": "Independent experiment run identifier (e.g. RUN_001)",
        "timestamp_s": "Chronological elapsed seconds within run",
        "v_bus": "12V harness bus voltage in Volts (bounds: [9.0, 16.0])",
        "csm1": "Primary branch current sensor measurement in Amperes",
        "csm2": "Secondary branch current sensor measurement in Amperes",
        "csm_ratio": "Dual-sensor branch ratio (csm2 / csm1)",
        "ina_i": "Auxiliary current sensor measurement in Amperes",
        "temp_c": "Harness connector temperature in degrees Celsius",
        "power_w": "Auxiliary electrical power in Watts (v_bus * ina_i)",
        "dropout_frac": "Intermittent contact dropout fraction",
        "fault_type": "Ground-truth operational regime label",
        "fault_code": "Integer encoded fault class (0-4)",
        "health_index": "Continuous health index from 1.0 (healthy) down to 0.0 (failed)",
        "rul_s": "Countdown remaining useful life in seconds; null for non-progressive runs",
        "is_progressive": "Boolean flag indicating progressive failure regime",
        "severity": "Degradation state progression from 0.0 to 1.0",
    },
}
(DATASET_ART / "schema.json").write_text(json.dumps(schema, indent=2, ensure_ascii=False), encoding="utf-8")
print("Dataset documentation and schema saved to", DATASET_ART)
''')

# ======================================================================================
# Cell 13: Feature Extraction Header (Markdown)
# ======================================================================================
md(r'''
## Causal Window Feature Extraction (39 Features, Zero Leakage)
Extracts 39 canonical contact resistance progression, branch leakage/imbalance, arcing/dropout, and thermal-stress features over 10s windows (2s step) with zero future lookahead or target leakage.
''')

# ======================================================================================
# Cell 14: Feature Extraction Implementation (Code)
# ======================================================================================
code(r'''
try:
    from src.features import FEATURE_NAMES, extract_causal_features
except ImportError:
    FEATURE_NAMES = [
        "r_circuit_mean", "r_circuit_std", "r_circuit_min", "r_circuit_max", "r_circuit_slope",
        "r_baseline_delta", "r_ratio", "csm_ratio_mean", "csm_ratio_min", "csm_ratio_max",
        "csm_imbalance_mean", "csm_imbalance_max", "csm_imbalance_ewma",
        "dropout_frac_mean", "dropout_frac_max", "dropout_count",
        "didt_peak", "didt_std", "outlier_3sigma_frac", "current_hf_jitter",
        "joule_energy", "temp_c_mean", "temp_c_max", "temp_c_min", "temp_c_slope",
        "thermal_to_elec_ratio", "thermal_stress_index",
        "v_bus_mean", "v_bus_std", "v_bus_min", "v_bus_max",
        "csm1_mean", "csm1_std", "csm1_max",
        "csm2_mean", "csm2_std",
        "ina_i_mean", "ina_i_std", "power_w_mean",
    ]

    def extract_causal_features(df, window_s=10.0, step_s=2.0, sampling_hz=10.0):
        w_len = int(round(window_s * sampling_hz))
        s_len = int(round(step_s * sampling_hz))
        feature_rows, meta_rows = [], []
        
        for rid, g in df.groupby("id", sort=False):
            n = len(g)
            v = g["v_bus"].to_numpy(dtype=np.float64)
            c1 = g["csm1"].to_numpy(dtype=np.float64)
            c2 = g["csm2"].to_numpy(dtype=np.float64)
            ina = g["ina_i"].to_numpy(dtype=np.float64)
            temp = g["temp_c"].to_numpy(dtype=np.float64)
            p = g["power_w"].to_numpy(dtype=np.float64)
            dr = g["dropout_frac"].to_numpy(dtype=np.float64)
            i_tot = np.maximum(c1 + c2, 0.05)
            r_circ = v / i_tot
            
            w1_r_base = float(np.mean(r_circ[:w_len])) if n >= w_len else 1.0
            ewma_imb = 0.0
            
            for w_idx, start in enumerate(range(0, n - w_len + 1, s_len)):
                end = start + w_len
                sub_v = v[start:end]
                sub_c1 = c1[start:end]
                sub_c2 = c2[start:end]
                sub_ina = ina[start:end]
                sub_temp = temp[start:end]
                sub_p = p[start:end]
                sub_dr = dr[start:end]
                sub_r = r_circ[start:end]
                
                imb = np.abs(sub_c1 - sub_c2) / np.maximum(sub_c1 + sub_c2, 0.05)
                ewma_imb = 0.35 * np.mean(imb) + 0.65 * ewma_imb if w_idx > 0 else np.mean(imb)
                
                di = np.diff(sub_c1)
                t_coord = np.arange(w_len) / sampling_hz
                t_mean = t_coord.mean()
                tc = t_coord - t_mean
                tc2 = float(np.sum(tc**2))
                
                r_slope = float(np.sum((sub_r - sub_r.mean()) * tc) / tc2) if tc2 > 0 else 0.0
                temp_slope = float(np.sum((sub_temp - sub_temp.mean()) * tc) / tc2) if tc2 > 0 else 0.0
                
                feat = {
                    "r_circuit_mean": float(sub_r.mean()),
                    "r_circuit_std": float(sub_r.std()),
                    "r_circuit_min": float(sub_r.min()),
                    "r_circuit_max": float(sub_r.max()),
                    "r_circuit_slope": r_slope,
                    "r_baseline_delta": float(sub_r.mean() - w1_r_base),
                    "r_ratio": float(sub_r.mean() / max(w1_r_base, 1e-4)),
                    "csm_ratio_mean": float((sub_c2 / np.maximum(sub_c1, 1e-4)).mean()),
                    "csm_ratio_min": float((sub_c2 / np.maximum(sub_c1, 1e-4)).min()),
                    "csm_ratio_max": float((sub_c2 / np.maximum(sub_c1, 1e-4)).max()),
                    "csm_imbalance_mean": float(imb.mean()),
                    "csm_imbalance_max": float(imb.max()),
                    "csm_imbalance_ewma": float(ewma_imb),
                    "dropout_frac_mean": float(sub_dr.mean()),
                    "dropout_frac_max": float(sub_dr.max()),
                    "dropout_count": float((sub_dr > 0.05).sum()),
                    "didt_peak": float(np.abs(di).max() if len(di) else 0.0),
                    "didt_std": float(np.std(di) if len(di) else 0.0),
                    "outlier_3sigma_frac": float((np.abs(sub_c1 - sub_c1.mean()) > 3 * max(sub_c1.std(), 1e-3)).mean()),
                    "current_hf_jitter": float(np.mean(np.abs(np.diff(sub_c1, 2))) if len(sub_c1) > 2 else 0.0),
                    "joule_energy": float(np.sum(sub_c1**2 + sub_c2**2) / sampling_hz),
                    "temp_c_mean": float(sub_temp.mean()),
                    "temp_c_max": float(sub_temp.max()),
                    "temp_c_min": float(sub_temp.min()),
                    "temp_c_slope": temp_slope,
                    "thermal_to_elec_ratio": float(sub_temp.mean() / max(sub_p.mean(), 0.1)),
                    "thermal_stress_index": float(sub_temp.mean() * np.mean(sub_c1 + sub_c2)),
                    "v_bus_mean": float(sub_v.mean()),
                    "v_bus_std": float(sub_v.std()),
                    "v_bus_min": float(sub_v.min()),
                    "v_bus_max": float(sub_v.max()),
                    "csm1_mean": float(sub_c1.mean()),
                    "csm1_std": float(sub_c1.std()),
                    "csm1_max": float(sub_c1.max()),
                    "csm2_mean": float(sub_c2.mean()),
                    "csm2_std": float(sub_c2.std()),
                    "ina_i_mean": float(sub_ina.mean()),
                    "ina_i_std": float(sub_ina.std()),
                    "power_w_mean": float(sub_p.mean()),
                }
                feature_rows.append(feat)
                
                last_idx = end - 1
                row = g.iloc[last_idx]
                meta_rows.append({
                    "run_id": rid,
                    "window_idx": w_idx,
                    "window_end_s": float(row["timestamp_s"]),
                    "label": row["fault_type"],
                    "run_fault": row["fault_type"],
                    "rul_end_s": float(row["rul_s"]) if pd.notna(row["rul_s"]) else np.nan,
                    "rul_mask": bool(pd.notna(row["rul_s"]) and (row.get("severity", 0.0) > 0.05)),
                    "rul_train_mask": bool(pd.notna(row["rul_s"])),
                    "failure_time_s": float(DURATION_S * 0.90) if row.get("is_progressive", False) else np.nan,
                    "degradation_start_s": float(DURATION_S * 0.20) if row.get("is_progressive", False) else np.nan,
                })
        return pd.DataFrame(feature_rows)[FEATURE_NAMES], pd.DataFrame(meta_rows)

t0 = time.time()
X, meta = extract_causal_features(dataset, window_s=WINDOW_S, step_s=STEP_S, sampling_hz=SAMPLING_HZ)
FEATURES = list(X.columns)
print(f"Extracted {len(X):,} windows with {len(FEATURES)} features in {time.time() - t0:.1f} s")
print("\nWindow label distribution:")
print(meta["label"].value_counts().to_string())

forbidden = {"timestamp_s", "severity", "rul_s", "rul_applicable", "failed", "disturbance_active", "health_index"}
leakage = forbidden & set(FEATURES)
assert not leakage, f"Target leakage detected in features: {leakage}"
print("Anti-leakage audit: ZERO leakage features confirmed (100% compliant).")
''')

# ======================================================================================
# Cell 15: Split & CV Header (Markdown)
# ======================================================================================
md(r'''
## Run-level split and Cross-Validation
Partition into 80% train runs (96 runs) and 20% test runs (24 runs) with 5-fold Stratified GroupKFold cross-validation.
''')

# ======================================================================================
# Cell 16: Run-Level Split & Folds (Code)
# ======================================================================================
code(r'''
split_rng = np.random.default_rng(MASTER_SEED + 1)
test_ids = []
for fault in FAULTS:
    ids = runs.loc[runs["fault_type"] == fault, "run_id"].astype(str).to_numpy().copy()
    split_rng.shuffle(ids)
    test_ids.extend(ids[: max(1, int(round(TEST_FRACTION * len(ids))))])
test_ids = set(test_ids)

train_runs = runs[~runs["run_id"].astype(str).isin(test_ids)].reset_index(drop=True)
sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=MASTER_SEED)
fold_of_run = {}
for k, (_, va_idx) in enumerate(sgkf.split(train_runs, train_runs["fault_type"], groups=train_runs["run_id"])):
    for rid in train_runs.loc[va_idx, "run_id"].astype(str):
        fold_of_run[rid] = k

is_test = meta["run_id"].isin(test_ids).to_numpy()
fold = meta["run_id"].map(fold_of_run).fillna(-1).astype(int).to_numpy()
y = meta["label"].to_numpy()
rul_true = meta["rul_end_s"].to_numpy()
rul_mask = meta["rul_mask"].to_numpy()
rul_train_mask = meta["rul_train_mask"].to_numpy()

print(f"Train runs: {len(train_runs)} ({len(train_runs)*56:,} windows) | Test runs: {len(test_ids)} ({len(test_ids)*56:,} windows)")
print(pd.crosstab(runs["fault_type"], runs["run_id"].astype(str).isin(test_ids).map({True: "test", False: "train"})))
''')

# ======================================================================================
# Cell 17: 5-Fold Cross-Validation Loop (Code)
# ======================================================================================
code(r'''
def make_classifier():
    return HistGradientBoostingClassifier(**HGB_PARAMS, class_weight="balanced")


def make_regressor():
    return HistGradientBoostingRegressor(**HGB_PARAMS, loss="absolute_error")


def rul_mae_pct(sub_meta, pred):
    """Mean over runs of (run MAE / run degradation span) x 100."""
    df = pd.DataFrame({
        "run_id": sub_meta["run_id"].to_numpy(),
        "err": np.abs(pred - sub_meta["rul_end_s"].to_numpy()),
        "span": (sub_meta["failure_time_s"] - sub_meta["degradation_start_s"]).to_numpy(),
    })
    per_run = df.groupby("run_id").agg(mae=("err", "mean"), span=("span", "first"))
    per_run["mae_pct"] = 100 * per_run["mae"] / np.maximum(per_run["span"], 1.0)
    return float(per_run["mae_pct"].mean()), per_run


cv_rows = []
t0 = time.time()
for k in range(N_FOLDS):
    tr = (~is_test) & (fold != k)
    va = (~is_test) & (fold == k)

    clf = make_classifier().fit(X[tr], y[tr])
    pred = clf.predict(X[va])

    rtr, rva = tr & rul_train_mask, va & rul_mask
    reg = make_regressor().fit(X[rtr], rul_true[rtr])
    rpred = np.clip(reg.predict(X[rva]), 0, None)
    pct, _ = rul_mae_pct(meta[rva], rpred)

    cv_rows.append({
        "fold": k,
        "macro_f1": f1_score(y[va], pred, labels=CLASSES, average="macro", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y[va], pred),
        "rul_mae_s": mean_absolute_error(rul_true[rva], rpred),
        "rul_mae_pct_of_span": pct,
    })
    print(f"Fold {k}: " + ", ".join(f"{m}={v:.3f}" for m, v in cv_rows[-1].items() if m != "fold")
          + f"  ({time.time() - t0:.1f} s)")

cv_df = pd.DataFrame(cv_rows)
cv_summary = {m: {"mean": float(cv_df[m].mean()), "std": float(cv_df[m].std(ddof=0))}
              for m in cv_df.columns if m != "fold"}
print("\n5-Fold Stratified GroupKFold Cross-Validation Summary:")
for m, s in cv_summary.items():
    print(f"  {m:22s} {s['mean']:.3f} +/- {s['std']:.3f}")
''')

# ======================================================================================
# Cell 18: Final Models Header (Markdown)
# ======================================================================================
md(r'''
## Final models and held-out test evaluation
Models trained on all 96 training runs and evaluated on 24 untouched held-out test runs.
''')

# ======================================================================================
# Cell 19: Train Final & Evaluate Windows (Code)
# ======================================================================================
code(r'''
train_mask = ~is_test
t0 = time.time()
classifier = make_classifier().fit(X[train_mask], y[train_mask])
rul_regressor = make_regressor().fit(X[train_mask & rul_train_mask], rul_true[train_mask & rul_train_mask])
train_seconds = time.time() - t0
print(f"Final models trained in {train_seconds:.1f} s")

Xte, mte, yte = X[is_test], meta[is_test].reset_index(drop=True), y[is_test]
pred_te = classifier.predict(Xte)
proba_te = classifier.predict_proba(Xte)
prog_cls_indices = [list(classifier.classes_).index(c) for c in PROGRESSIVE_FAULTS if c in classifier.classes_]
prog_prob_te = proba_te[:, prog_cls_indices].sum(axis=1)

window_report = classification_report(yte, pred_te, labels=CLASSES, output_dict=True, zero_division=0)
print(classification_report(yte, pred_te, labels=CLASSES, zero_division=0, digits=3))

cm = confusion_matrix(yte, pred_te, labels=CLASSES)
cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
fig, ax = plt.subplots(figsize=(7.5, 6.5))
im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=35, ha="right")
ax.set_yticks(range(len(CLASSES)), CLASSES)
for i in range(len(CLASSES)):
    for j in range(len(CLASSES)):
        ax.text(j, i, f"{cm_norm[i, j]:.2f}\n({cm[i, j]})", ha="center", va="center",
                color="white" if cm_norm[i, j] > 0.5 else "black", fontsize=8)
ax.set_xlabel("Predicted")
ax.set_ylabel("True")
ax.set_title("Hyundai Verna 2007 (12V) -- Test Windows Confusion Matrix")
fig.colorbar(im, ax=ax, fraction=0.046)
fig.tight_layout()
fig.savefig(PLOTS_DIR / "confusion_matrix_windows.png", dpi=120)
plt.show()
plt.close(fig)
''')

# ======================================================================================
# Cell 20: Run-Level Verdicts (Code)
# ======================================================================================
code(r'''
# Run-level verdict: the most frequent fault class among a run's windows.
run_pred = pd.DataFrame({"run_id": mte["run_id"], "true": mte["run_fault"], "pred": pred_te})
verdicts = []
for rid, g in run_pred.groupby("run_id", sort=False):
    faults = g.loc[g["pred"] != "healthy", "pred"].value_counts()
    verdict = faults.index[0] if len(faults) and faults.iloc[0] >= RUN_MIN_FAULT_WINDOWS else "healthy"
    verdicts.append({"run_id": rid, "true": g["true"].iloc[0], "verdict": verdict})
verdicts = pd.DataFrame(verdicts)
run_accuracy = float((verdicts["true"] == verdicts["verdict"]).mean())
run_macro_f1 = float(f1_score(verdicts["true"], verdicts["verdict"], labels=CLASSES, average="macro", zero_division=0))
print(f"Run-level verdict accuracy: {run_accuracy:.3f} | macro-F1: {run_macro_f1:.3f}")
display(pd.crosstab(verdicts["true"], verdicts["verdict"]))
''')

# ======================================================================================
# Cell 21: RUL Evaluation & Plots (Code)
# ======================================================================================
code(r'''
# RUL on test runs.
rmask_te = mte["rul_mask"].to_numpy()
rul_pred_te = np.clip(rul_regressor.predict(Xte), 0, None)

oracle_mae = mean_absolute_error(mte.loc[rmask_te, "rul_end_s"], rul_pred_te[rmask_te])
oracle_pct, per_run_rul = rul_mae_pct(mte[rmask_te], rul_pred_te[rmask_te])

gated = rmask_te & np.isin(pred_te, PROGRESSIVE_FAULTS)
gated_mae = mean_absolute_error(mte.loc[gated, "rul_end_s"], rul_pred_te[gated]) if gated.any() else float("nan")
gated_pct = rul_mae_pct(mte[gated], rul_pred_te[gated])[0] if gated.any() else float("nan")
gating_coverage = float(gated.sum() / max(rmask_te.sum(), 1))

print(f"RUL MAE (true fault windows):         {oracle_mae:6.2f} s | {oracle_pct:5.1f}% of degradation span")
print(f"RUL MAE (classifier-gated pipeline):  {gated_mae:6.2f} s | {gated_pct:5.1f}% | coverage {100 * gating_coverage:.1f}%")
print(f"Target <= {RUL_MAE_PCT_TARGET:.0f}% -> {'PASS' if oracle_pct <= RUL_MAE_PCT_TARGET else 'FAIL'}")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
t, p = mte.loc[rmask_te, "rul_end_s"].to_numpy(), rul_pred_te[rmask_te]
axes[0].scatter(t, p, s=6, alpha=0.35, color="#0284c7")
lim = max(t.max(), p.max())
axes[0].plot([0, lim], [0, lim], "r--", lw=1)
axes[0].set_xlabel("True RUL (s)")
axes[0].set_ylabel("Predicted RUL (s)")
axes[0].set_title("Test windows: Predicted vs True RUL")

for fault in PROGRESSIVE_FAULTS:
    sub = mte.loc[(mte["run_fault"] == fault) & rmask_te]
    if len(sub):
        rid = sub["run_id"].iloc[0]
        sel = (mte["run_id"] == rid).to_numpy() & rmask_te
        line, = axes[1].plot(mte.loc[sel, "window_end_s"], mte.loc[sel, "rul_end_s"], "--")
        axes[1].plot(mte.loc[sel, "window_end_s"], rul_pred_te[sel], color=line.get_color(), label=f"{fault} ({rid})")
axes[1].set_xlabel("Time in run (s)")
axes[1].set_ylabel("RUL (s)")
axes[1].legend(fontsize=8)
axes[1].set_title("Hyundai Verna 2007 (12V) RUL Trajectories (dashed = true)")
fig.tight_layout()
fig.savefig(PLOTS_DIR / "rul_test.png", dpi=120)
plt.show()
plt.close(fig)
''')

# ======================================================================================
# Cell 22: Early-Warning Alarms (Code)
# ======================================================================================
code(r'''
# Early-warning alarms: progressive fault flagged with high confidence in ALARM_CONSECUTIVE consecutive windows.
def first_alarm_time(times, flags, k):
    streak = 0
    for t_end, flag in zip(times, flags):
        streak = streak + 1 if flag else 0
        if streak >= k:
            return float(t_end)
    return float("nan")


alarm_rows = []
flags_all = np.isin(pred_te, PROGRESSIVE_FAULTS) & (prog_prob_te >= ALARM_PROB_THRESHOLD)
for rid, idx in mte.groupby("run_id", sort=False).indices.items():
    idx = idx[np.argsort(mte["window_idx"].to_numpy()[idx])]
    alarm_t = first_alarm_time(mte["window_end_s"].to_numpy()[idx], flags_all[idx], ALARM_CONSECUTIVE)
    row = mte.iloc[idx[0]]
    alarm_rows.append({
        "run_id": rid,
        "run_fault": row["run_fault"],
        "alarm_time_s": alarm_t,
        "failure_time_s": row["failure_time_s"],
        "degradation_start_s": row["degradation_start_s"],
    })
alarms = pd.DataFrame(alarm_rows)
alarms["lead_time_s"] = alarms["failure_time_s"] - alarms["alarm_time_s"]

prog = alarms[alarms["run_fault"].isin(PROGRESSIVE_FAULTS)]
lead_pass = prog["lead_time_s"].fillna(-np.inf) >= LEAD_TIME_TARGET_S
lead_pass_rate = float(lead_pass.mean())
early = int((prog["alarm_time_s"] < prog["degradation_start_s"]).sum())
false_alarm_rate = {
    f: float(alarms.loc[alarms["run_fault"] == f, "alarm_time_s"].notna().mean())
    for f in ("healthy", "intermittent_open")
}

print(f"Progressive test runs: {len(prog)} | missed (no alarm): {int(prog['alarm_time_s'].isna().sum())}")
print(f"Median lead time: {prog['lead_time_s'].median():.1f} s | min: {prog['lead_time_s'].min():.1f} s")
print(f"Lead >= {LEAD_TIME_TARGET_S:.0f} s on {100 * lead_pass_rate:.1f}% of runs "
      f"(target >= {100 * LEAD_PASS_RATE_TARGET:.0f}%) -> {'PASS' if lead_pass_rate >= LEAD_PASS_RATE_TARGET else 'FAIL'}")
print(f"Alarms raised before degradation started: {early}")
print("False-alarm rate (runs with any progressive alarm):",
      {k: f"{100 * v:.1f}%" for k, v in false_alarm_rate.items()})

fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(prog["lead_time_s"].dropna(), bins=15, color="#0284c7")
ax.axvline(LEAD_TIME_TARGET_S, color="r", ls="--", label=f"target {LEAD_TIME_TARGET_S:.0f} s")
ax.set_xlabel("Alarm lead time before failure (s)")
ax.set_ylabel("Test runs")
ax.legend()
ax.set_title("Early-warning lead time (Hyundai Verna 2007 progressive faults)")
fig.tight_layout()
fig.savefig(PLOTS_DIR / "alarm_lead_time.png", dpi=120)
plt.show()
plt.close(fig)
''')

# ======================================================================================
# Cell 23: Explainability Header (Markdown)
# ======================================================================================
md(r'''
## Explainability (SHAP / Feature Importance)
Evaluates feature contributions to fault classification and continuous RUL estimation.
''')

# ======================================================================================
# Cell 24: Explainability Execution (Code)
# ======================================================================================
code(r'''
def save_importance_bar(importance, title, filename, top=20):
    order = np.argsort(importance)[::-1][:top]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh([FEATURES[i] for i in order][::-1], np.asarray(importance)[order][::-1], color="#0284c7")
    ax.set_title(title)
    ax.set_xlabel("importance")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / filename, dpi=120)
    plt.show()
    plt.close(fig)
    return {FEATURES[i]: float(importance[i]) for i in order}


exp_rng = np.random.default_rng(MASTER_SEED + 2)
cls_idx = exp_rng.choice(len(Xte), size=min(EXPLAIN_SAMPLE, len(Xte)), replace=False)
reg_pool = np.flatnonzero(rmask_te)
reg_idx = exp_rng.choice(reg_pool, size=min(EXPLAIN_SAMPLE, len(reg_pool)), replace=False)
Xc, Xr = Xte.iloc[cls_idx], Xte.iloc[reg_idx]

explain_method = None
importance = {}
if shap is not None:
    try:
        sv = shap.TreeExplainer(classifier).shap_values(Xc)
        if isinstance(sv, list):
            imp_c = np.mean([np.abs(s).mean(0) for s in sv], axis=0)
        else:
            sv = np.asarray(sv)
            imp_c = np.abs(sv).mean(axis=(0, 2)) if sv.ndim == 3 else np.abs(sv).mean(0)
        importance["classifier"] = save_importance_bar(imp_c, "Classifier -- mean |SHAP|", "shap_classifier.png")

        sv_r = shap.TreeExplainer(rul_regressor).shap_values(Xr)
        importance["rul_regressor"] = save_importance_bar(np.abs(sv_r).mean(0), "RUL regressor -- mean |SHAP|", "shap_rul.png")
        explain_method = "shap"
    except Exception as exc:
        print("SHAP failed, falling back to permutation importance:", repr(exc))

if explain_method is None:
    pi_c = permutation_importance(classifier, Xc, yte[cls_idx], scoring="f1_macro", n_repeats=3,
                                  random_state=MASTER_SEED, n_jobs=-1)
    importance["classifier"] = save_importance_bar(pi_c.importances_mean, "Classifier -- permutation importance", "shap_classifier.png")
    pi_r = permutation_importance(rul_regressor, Xr, mte["rul_end_s"].to_numpy()[reg_idx],
                                  scoring="neg_mean_absolute_error", n_repeats=3, random_state=MASTER_SEED, n_jobs=-1)
    importance["rul_regressor"] = save_importance_bar(pi_r.importances_mean, "RUL regressor -- permutation importance", "shap_rul.png")
    explain_method = "permutation_importance"
print("Explanation method:", explain_method)
''')

# ======================================================================================
# Cell 25: Artifacts & Dashboard Header (Markdown)
# ======================================================================================
md(r'''
## Save models, feature config, metrics, and HTML diagnostic dashboard
''')

# ======================================================================================
# Cell 26: Save Models, Metrics & Dashboard (Code)
# ======================================================================================
code(r'''
joblib.dump(classifier, MODELS_DIR / "verna_classifier.joblib", compress=3)
joblib.dump(classifier, MODELS_DIR / "classifier.joblib", compress=3)
joblib.dump(rul_regressor, MODELS_DIR / "verna_regressor.joblib", compress=3)
joblib.dump(rul_regressor, MODELS_DIR / "rul_regressor.joblib", compress=3)

feature_config = {
    "version": VERSION,
    "system": "hyundai_verna_2007_12v",
    "features": FEATURES,
    "window_s": WINDOW_S,
    "step_s": STEP_S,
    "sampling_hz": SAMPLING_HZ,
    "classes": CLASSES,
    "progressive_classes": PROGRESSIVE_FAULTS,
    "severity_threshold": SEVERITY_THRESHOLD,
    "alarm_rule": {
        "consecutive_progressive_windows": ALARM_CONSECUTIVE,
        "prob_threshold": ALARM_PROB_THRESHOLD,
    },
    "run_verdict_min_fault_windows": RUN_MIN_FAULT_WINDOWS,
    "excluded_columns": sorted(forbidden),
    "sklearn_version": sklearn.__version__,
    "hgb_params": HGB_PARAMS,
}
(MODELS_DIR / "feature_config.json").write_text(json.dumps(feature_config, indent=2), encoding="utf-8")

win_macro_f1 = float(window_report["macro avg"]["f1-score"])
overload_f1 = float(window_report["overload"]["f1-score"])

metrics = {
    "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "target_system": "Hyundai Verna 2007 (12V Automotive Wiring Harness)",
    "smoke_test": SMOKE_TEST,
    "dataset": {**DATASET_CONFIG, "content_sha256": content_hash, "rows": int(len(dataset)),
                "windows": int(len(X)), "generation_seconds": round(generation_seconds, 1)},
    "split": {"train_runs": int(len(train_runs)), "test_runs": int(len(test_ids)), "cv_folds": N_FOLDS},
    "cv": {"folds": cv_rows, "summary": cv_summary},
    "test": {
        "window_macro_f1": win_macro_f1,
        "window_balanced_accuracy": float(balanced_accuracy_score(yte, pred_te)),
        "window_per_class": {c: window_report[c] for c in CLASSES},
        "run_verdict_accuracy": run_accuracy,
        "run_verdict_macro_f1": run_macro_f1,
        "rul_mae_s": float(oracle_mae),
        "rul_mae_pct_of_span": float(oracle_pct),
        "rul_gated_mae_s": float(gated_mae),
        "rul_gated_mae_pct_of_span": float(gated_pct),
        "rul_gating_coverage": gating_coverage,
        "alarm_lead_time_median_s": float(prog["lead_time_s"].median()),
        "alarm_lead_time_min_s": float(prog["lead_time_s"].min()),
        "alarm_lead_pass_rate": lead_pass_rate,
        "alarms_before_degradation": early,
        "false_alarm_rate": false_alarm_rate,
    },
    "targets": {
        "window_macro_f1_ge": WINDOW_MACRO_F1_TARGET,
        "window_macro_f1_pass": bool(win_macro_f1 >= WINDOW_MACRO_F1_TARGET),
        "overload_f1_ge": OVERLOAD_F1_TARGET,
        "overload_f1_pass": bool(overload_f1 >= OVERLOAD_F1_TARGET),
        "run_verdict_acc_ge": RUN_VERDICT_ACC_TARGET,
        "run_verdict_acc_pass": bool(run_accuracy >= RUN_VERDICT_ACC_TARGET),
        "rul_mae_pct_le": RUL_MAE_PCT_TARGET,
        "rul_mae_pct_pass": bool(oracle_pct <= RUL_MAE_PCT_TARGET),
        "lead_time_s_ge": LEAD_TIME_TARGET_S,
        "lead_pass_rate_ge": LEAD_PASS_RATE_TARGET,
        "lead_time_pass": bool(lead_pass_rate >= LEAD_PASS_RATE_TARGET),
        "healthy_false_alarm_le": HEALTHY_FALSE_ALARM_MAX,
        "healthy_false_alarm_pass": bool(false_alarm_rate["healthy"] <= HEALTHY_FALSE_ALARM_MAX),
    },
    "explainability": {"method": explain_method, "top_features": importance},
    "environment": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                    "pandas": pd.__version__, "numpy": np.__version__, "colab": IN_COLAB},
    "warning": schema["domain"],
}
(REPORTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float), encoding="utf-8")
cv_df.to_csv(REPORTS_DIR / "cv_folds.csv", index=False)
verdicts.to_csv(REPORTS_DIR / "test_run_verdicts.csv", index=False)
alarms.to_csv(REPORTS_DIR / "test_alarms.csv", index=False)
per_run_rul.to_csv(REPORTS_DIR / "test_rul_per_run.csv")

summary_md = f"""# Vireon v{VERSION} Hyundai Verna 2007 Pipeline Run -- {metrics['generated_at_utc']}

Target: Hyundai Verna 2007 (12V Harness Architecture, Dual CSM + INA219 Telemetry)
Dataset: {NUMBER_OF_RUNS} runs, {len(dataset):,} rows at {SAMPLING_HZ} Hz, hash `{content_hash[:12]}...`

| Metric | Value | Target |
|---|---|---|
| CV window macro-F1 | {cv_summary['macro_f1']['mean']:.3f} +/- {cv_summary['macro_f1']['std']:.3f} | >= {WINDOW_MACRO_F1_TARGET:.2f} |
| Test window macro-F1 | {win_macro_f1:.3f} (overload F1: {overload_f1:.3f}) | >= {WINDOW_MACRO_F1_TARGET:.2f} -> {'PASS' if metrics['targets']['window_macro_f1_pass'] else 'FAIL'} |
| Test run-verdict accuracy | {run_accuracy:.3f} (macro-F1: {run_macro_f1:.3f}) | >= {RUN_VERDICT_ACC_TARGET:.2f} -> {'PASS' if metrics['targets']['run_verdict_acc_pass'] else 'FAIL'} |
| Test RUL MAE | {oracle_mae:.2f} s ({oracle_pct:.1f}% of span) | <= {RUL_MAE_PCT_TARGET:.0f}% -> {'PASS' if metrics['targets']['rul_mae_pct_pass'] else 'FAIL'} |
| Alarm lead >= {LEAD_TIME_TARGET_S:.0f} s | {100 * lead_pass_rate:.1f}% of runs | >= {100 * LEAD_PASS_RATE_TARGET:.0f}% -> {'PASS' if metrics['targets']['lead_time_pass'] else 'FAIL'} |
| False alarms (healthy runs) | {100 * false_alarm_rate['healthy']:.1f}% | <= {100 * HEALTHY_FALSE_ALARM_MAX:.1f}% -> {'PASS' if metrics['targets']['healthy_false_alarm_pass'] else 'FAIL'} |
"""
(ARTIFACT_DIR / "RUN_SUMMARY.md").write_text(summary_md, encoding="utf-8")
print(summary_md)

safe_ver = html.escape(str(VERSION))
safe_utc = html.escape(str(metrics["generated_at_utc"]))
dashboard_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Vireon v{safe_ver} -- Hyundai Verna 2007 (12V) Wiring Harness Diagnostics</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; margin: 0; padding: 24px; background: #0f172a; color: #f8fafc; }}
  .container {{ max-width: 1200px; margin: 0 auto; }}
  h1 {{ font-size: 26px; color: #38bdf8; margin-bottom: 6px; border-bottom: 1px solid #334155; padding-bottom: 12px; }}
  .subtitle {{ color: #94a3b8; font-size: 14px; margin-bottom: 24px; }}
  .badge {{ display: inline-block; padding: 3px 8px; border-radius: 4px; font-size: 12px; font-weight: bold; background: #1e293b; color: #38bdf8; border: 1px solid #0284c7; margin-right: 8px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 16px; margin-bottom: 24px; }}
  .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 16px; transition: transform 0.15s, border-color 0.15s; }}
  .card:hover {{ transform: translateY(-2px); border-color: #38bdf8; }}
  .card-label {{ font-size: 12px; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.5px; }}
  .card-value {{ font-size: 24px; font-weight: bold; color: #f1f5f9; margin-top: 6px; }}
  .card-sub {{ font-size: 12px; margin-top: 4px; }}
  .card-sub.pass {{ color: #10b981; }}
  .card-sub.fail {{ color: #ef4444; }}
  .section {{ background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 20px; margin-bottom: 24px; }}
  .section h2 {{ font-size: 18px; color: #f1f5f9; margin-top: 0; margin-bottom: 16px; border-bottom: 1px solid #334155; padding-bottom: 8px; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 13px; }}
  th, td {{ padding: 10px 12px; text-align: left; border-bottom: 1px solid #334155; }}
  th {{ background: #0f172a; color: #94a3b8; font-weight: 600; }}
  .header-bar {{ display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: 16px; border-bottom: 1px solid #334155; padding-bottom: 12px; margin-bottom: 6px; }}
  .header-left {{ flex: 1; min-width: 300px; }}
  .header-actions {{ margin-top: 4px; }}
  .btn-download {{ display: inline-flex; align-items: center; gap: 8px; background: #0284c7; color: #ffffff; text-decoration: none; padding: 10px 16px; border-radius: 6px; font-weight: 600; font-size: 13px; transition: background 0.2s; box-shadow: 0 2px 4px rgba(0,0,0,0.2); }}
  .btn-download:hover {{ background: #0369a1; }}
  tr:hover {{ background: #243248; }}
  .plot-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(480px, 1fr)); gap: 16px; }}
  .plot-card {{ background: #0f172a; border: 1px solid #334155; border-radius: 6px; padding: 12px; }}
  .plot-card img {{ width: 100%; height: auto; border-radius: 4px; display: block; }}
  .plot-title {{ font-size: 13px; font-weight: 600; color: #cbd5e1; margin-bottom: 8px; }}
</style>
</head>
<body>
<div class="container">
  <div class="header-bar">
    <div class="header-left">
      <h1 style="border-bottom: none; margin-bottom: 4px; padding-bottom: 0;">Vireon v{safe_ver} -- Hyundai Verna 2007 (12V) Wiring Harness Diagnostics &amp; RUL</h1>
      <div class="subtitle" style="margin-bottom: 0;">
        <span class="badge">Target: Hyundai Verna 2007 (12V)</span>
        <span class="badge">Architecture: Dual CSM + INA219</span>
        <span class="badge">Dataset: {int(NUMBER_OF_RUNS * N_SAMPLES / 1000)}k Stream ({int(NUMBER_OF_RUNS)} runs)</span>
        <span class="badge">Generated: {safe_utc}</span>
      </div>
    </div>
    <div class="header-actions">
      <a id="btn-download-pdf" href="Vireon_Technical_Report.pdf" download="Vireon_Technical_Report.pdf" class="btn-download">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path>
          <polyline points="7 10 12 15 17 10"></polyline>
          <line x1="12" y1="15" x2="12" y2="3"></line>
        </svg>
        Download Technical Report (PDF)
      </a>
    </div>
  </div>
  <div style="margin-bottom: 20px;"></div>

  <div class="grid">
    <div class="card">
      <div class="card-label">Test Window Macro-F1</div>
      <div class="card-value">{win_macro_f1:.3f}</div>
      <div class="card-sub {'pass' if metrics['targets']['window_macro_f1_pass'] else 'fail'}">
        Target &ge; {WINDOW_MACRO_F1_TARGET:.2f} ({'PASS' if metrics['targets']['window_macro_f1_pass'] else 'FAIL'})
      </div>
    </div>
    <div class="card">
      <div class="card-label">Overload Class F1</div>
      <div class="card-value">{overload_f1:.3f}</div>
      <div class="card-sub {'pass' if metrics['targets']['overload_f1_pass'] else 'fail'}">
        Target &ge; {OVERLOAD_F1_TARGET:.2f} ({'PASS' if metrics['targets']['overload_f1_pass'] else 'FAIL'})
      </div>
    </div>
    <div class="card">
      <div class="card-label">Run-Level Verdict Accuracy</div>
      <div class="card-value">{run_accuracy * 100:.1f}%</div>
      <div class="card-sub {'pass' if metrics['targets']['run_verdict_acc_pass'] else 'fail'}">
        Macro-F1: {run_macro_f1:.3f} ({'PASS' if metrics['targets']['run_verdict_acc_pass'] else 'FAIL'})
      </div>
    </div>
    <div class="card">
      <div class="card-label">RUL MAE (% of Span)</div>
      <div class="card-value">{oracle_pct:.1f}%</div>
      <div class="card-sub {'pass' if metrics['targets']['rul_mae_pct_pass'] else 'fail'}">
        Target &le; {RUL_MAE_PCT_TARGET:.0f}% ({'PASS' if metrics['targets']['rul_mae_pct_pass'] else 'FAIL'})
      </div>
    </div>
    <div class="card">
      <div class="card-label">Alarm Lead Pass Rate</div>
      <div class="card-value">{100 * lead_pass_rate:.1f}%</div>
      <div class="card-sub {'pass' if metrics['targets']['lead_time_pass'] else 'fail'}">
        Target &ge; {100 * LEAD_PASS_RATE_TARGET:.0f}% ({'PASS' if metrics['targets']['lead_time_pass'] else 'FAIL'})
      </div>
    </div>
    <div class="card">
      <div class="card-label">False Alarm Rate (Healthy)</div>
      <div class="card-value">{100 * false_alarm_rate['healthy']:.1f}%</div>
      <div class="card-sub {'pass' if metrics['targets']['healthy_false_alarm_pass'] else 'fail'}">
        Target &le; {100 * HEALTHY_FALSE_ALARM_MAX:.1f}% ({'PASS' if metrics['targets']['healthy_false_alarm_pass'] else 'FAIL'})
      </div>
    </div>
  </div>

  <div class="section">
    <h2>Per-Class Window Classification Performance</h2>
    <table>
      <thead>
        <tr><th>Fault Class</th><th>Precision</th><th>Recall</th><th>F1-Score</th><th>Support</th></tr>
      </thead>
      <tbody>
        {"".join(f"<tr><td><b>{html.escape(str(c))}</b></td><td>{window_report[c]['precision']:.3f}</td><td>{window_report[c]['recall']:.3f}</td><td>{window_report[c]['f1-score']:.3f}</td><td>{int(window_report[c]['support']):,}</td></tr>" for c in CLASSES)}
      </tbody>
    </table>
  </div>

  <div class="section">
    <h2>Model Evaluation &amp; Diagnostic Visualizations</h2>
    <div class="plot-grid">
      <div class="plot-card">
        <div class="plot-title">Window Normalised Confusion Matrix</div>
        <img src="plots/confusion_matrix_windows.png" alt="Confusion Matrix">
      </div>
      <div class="plot-card">
        <div class="plot-title">RUL Predictions vs Ground Truth</div>
        <img src="plots/rul_test.png" alt="RUL Test">
      </div>
      <div class="plot-card">
        <div class="plot-title">Early-Warning Alarm Lead Time Distribution</div>
        <img src="plots/alarm_lead_time.png" alt="Alarm Lead Time">
      </div>
      <div class="plot-card">
        <div class="plot-title">Model Explainability (Top Features)</div>
        <img src="plots/shap_classifier.png" alt="Feature Importance">
      </div>
    </div>
  </div>
</div>
</body>
</html>
"""
(REPORTS_DIR / "dashboard.html").write_text(dashboard_html, encoding="utf-8")
print(f"Diagnostic dashboard saved to {REPORTS_DIR / 'dashboard.html'}")
''')

# ======================================================================================
# Cell 27: Model Reloading & Scoring Test (Code)
# ======================================================================================
code(r'''
# Reload the exported artifacts and score one test run from raw telemetry.
clf_loaded = joblib.load(MODELS_DIR / "verna_classifier.joblib")
reg_loaded = joblib.load(MODELS_DIR / "verna_regressor.joblib")
cfg_loaded = json.loads((MODELS_DIR / "feature_config.json").read_text(encoding="utf-8"))

demo_id = alarms.loc[alarms["run_fault"].isin(PROGRESSIVE_FAULTS), "run_id"].iloc[0]
raw = dataset[dataset["id"] == demo_id]
X_demo, meta_demo = extract_causal_features(raw.reset_index(drop=True), window_s=WINDOW_S, step_s=STEP_S, sampling_hz=SAMPLING_HZ)
X_demo = X_demo[cfg_loaded["features"]]

demo_raw_rul = np.clip(reg_loaded.predict(X_demo), 0, None)
demo = pd.DataFrame({
    "window_end_s": meta_demo["window_end_s"],
    "predicted_class": clf_loaded.predict(X_demo),
})
demo["predicted_rul_s"] = np.where(demo["predicted_class"].isin(cfg_loaded["progressive_classes"]),
                                   demo_raw_rul.round(1), np.nan)
demo_mask = (mte["run_id"] == demo_id).to_numpy()
assert (demo["predicted_class"].to_numpy() == pred_te[demo_mask]).all()
assert np.allclose(demo_raw_rul, rul_pred_te[demo_mask], atol=1e-5)
print(f"Reloaded classifier & RUL regressor reproduce test predictions for Hyundai Verna 2007 run {demo_id} [OK]")
display(demo.iloc[::max(1, len(demo) // 12)])
''')

# ======================================================================================
# Cell 28: Git Commit Header (Markdown)
# ======================================================================================
md(r'''
## Commit and push artifacts to GitHub
Only `artifacts/v0_1/` is committed (models, metrics, plots, dashboard, run table, schema, dataset hash).
''')

# ======================================================================================
# Cell 29: Git Commit & Push (Code)
# ======================================================================================
code(r'''
if USE_GITHUB:
    rel = ARTIFACT_DIR.relative_to(REPO_DIR).as_posix()
    sh(["git", "add", rel], cwd=REPO_DIR)
    if not sh(["git", "status", "--porcelain", rel], cwd=REPO_DIR, quiet=True).stdout.strip():
        print("No artifact changes to commit.")
    else:
        msg = (f"Vireon v{VERSION} Hyundai Verna 2007 (12V) pipeline: {NUMBER_OF_RUNS} runs, "
               f"test macro-F1 {metrics['test']['window_macro_f1']:.3f}, "
               f"RUL MAE {oracle_pct:.1f}% of span, lead pass {100 * lead_pass_rate:.0f}%")
        sh(["git", "commit", "--quiet", "-m", msg], cwd=REPO_DIR)
        if sh(["git", "ls-remote", "--heads", "origin", GITHUB_BRANCH], cwd=REPO_DIR, quiet=True).stdout.strip():
            sh(["git", "pull", "--quiet", "--rebase", "origin", GITHUB_BRANCH], cwd=REPO_DIR)
        sh(["git", "push", "--quiet", "-u", "origin", GITHUB_BRANCH], cwd=REPO_DIR)
        commit = sh(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_DIR, quiet=True).stdout.strip()
        print(f"[SUCCESS] Pushed {commit} to https://github.com/{GITHUB_REPO}/tree/{GITHUB_BRANCH}/{rel}")
else:
    print("GitHub disabled -- artifacts are in", ARTIFACT_DIR)
''')

# ======================================================================================
# Cell 30: Parquet Download (Code)
# ======================================================================================
code(r'''
# OPTIONAL -- download the full telemetry parquet from Colab.
DOWNLOAD_PARQUET = False
if DOWNLOAD_PARQUET and IN_COLAB:
    from google.colab import files
    files.download(str(parquet_path))
else:
    print("Parquet location:", parquet_path)
''')

# ======================================================================================
# Notebook JSON Serialization
# ======================================================================================
nb = {
    "cells": [],
    "metadata": {
        "colab": {"name": OUT.name, "provenance": [], "toc_visible": True},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

for i, (kind, src) in enumerate(cells):
    lines = src.splitlines(keepends=True)
    cell = {"cell_type": kind, "id": f"vw{i:03d}", "metadata": {}, "source": lines}
    if kind == "code":
        cell["execution_count"] = None
        cell["outputs"] = []
    nb["cells"].append(cell)

OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"Wrote {OUT} ({len(cells)} cells)")
