# Vireon Project Checkpoint — Real-Data 12V Hyundai Verna 2007 (1.6L) Pipeline & Proof-of-Concept Studio

> **Date & Time:** 2026-11-04 00:08 UTC+2  
> **Status:** Complete (100% Real-Data Trained & Verified on 144,000 Hardware Windows + Live Proof-of-Concept Visual Simulation + Publication-Grade 12V Technical Report)  
> **Target Vehicle & Architecture:** Hyundai Verna 2007 (1.6L / 1600 cc Alpha II DOHC) — 12V Automotive Electrical Bus (`13.62 V` Empirical Mean, `10.8 V–15.2 V` Normal Charging Window)

---

## 1. Summary of Completed Deliverables

1. **Synthetic Data & Legacy Simulation Archival ([`archived/`](file:///C:/Users/abdel/Desktop/Project-1/archived/))**:
   - All previously generated synthetic datasets (`vireon_work/`, `vireon_work_smoke/`), synthetic data generators (`src/digital_twin.py`, `Vireon_Synthetic_Dataset_v0_1_Colab.ipynb`), old 48V technical reports (`Vireon_Technical_Report_48V_archived.pdf`), and synthetic test suites have been cleanly moved into [`archived/`](file:///C:/Users/abdel/Desktop/Project-1/archived/) with zero synthetic dependencies remaining in the active codebase.

2. **Real-Data Ingestion, Labeling, Feature Engineering & Model Training ([`train_and_verify_real_model.py`](file:///C:/Users/abdel/Desktop/Project-1/train_and_verify_real_model.py))**:
   - Operates directly on the **144,000 real 4.0-second hardware telemetry windows** (`S000001`–`S144000`, 28 columns) in [`verna 2007 1600.csv`](file:///C:/Users/abdel/Desktop/Project-1/verna%202007%201600.csv).
   - Recovers all `1,080` sentinel full-packet dropout rows (`R median ohm == 999.0` with 25 missing sensor channels) with zero `NaN`s across all 144,000 rows (`profile_pass = True`).
   - Extracts **39 strictly causal physical features** (`src/features.py`) and classifies/regresses across all 5 real operating regimes (`src/labeling.py`, `src/train.py`):
     - `healthy`: `109,874` windows (`76.30%`)
     - `high_contact_resistance`: `15,960` windows (`11.08%`)
     - `partial_short`: `11,278` windows (`7.83%`)
     - `intermittent_open`: `5,431` windows (`3.77%`)
     - `overload`: `1,457` windows (`1.01%`)

3. **Real-Model Visual Proof-of-Concept Simulation & Pitch Studio ([`run_poc_simulation.py`](file:///C:/Users/abdel/Desktop/Project-1/run_poc_simulation.py))**:
   - Generates [`artifacts/v0_1/reports/poc_simulation.html`](file:///C:/Users/abdel/Desktop/Project-1/artifacts/v0_1/reports/poc_simulation.html) and [`artifacts/v0_1/reports/dashboard.html`](file:///C:/Users/abdel/Desktop/Project-1/artifacts/v0_1/reports/dashboard.html) and serves a live REST inference endpoint (`POST /api/predict`) backed by the real trained [`verna_classifier.joblib`](file:///C:/Users/abdel/Desktop/Project-1/artifacts/v0_1/verna_classifier.joblib) and [`verna_rul_regressor.joblib`](file:///C:/Users/abdel/Desktop/Project-1/artifacts/v0_1/verna_rul_regressor.joblib).
   - Includes 4 interactive views:
     - **Tab 1 — Live Visual Simulation & Digital Harness Replay:** Animated 12V Hyundai Verna 2007 circuit schematic, flowing current particles, fault visual effects (lug oxidation glow, chassis short arc, motor overload heat aura, connector micro-arcing sparks), 6 real-data replay scenarios from `verna 2007 1600.csv` (including a 100-frame Executive Pitch Auto-Tour), 5-class live model probability bars, Health Index gauge, RUL countdown, and 4 synchronized scrolling oscilloscopes.
     - **Tab 2 — Interactive What-If Hardware Fault Injection Lab:** 8 sensor sliders and 6 fault presets with real-time model inference.
     - **Tab 3 — Real-Data Model Verification & Benchmark Audit:** Complete 144,000-window holdout and 5-fold CV audit scorecard, confusion matrix, per-class metrics, top-10 permutation importance, and diagnostic plots.
     - **Tab 4 — Proposal & Executive Pitch Deck Mode:** Stakeholder/investor presentation cards covering the $1.2B warranty problem, <$8.50 BOM sensor architecture, real-data validation proof, and commercial ROI.

4. **Rebuilt 12V Technical Report PDF ([`Vireon_Technical_Report.pdf`](file:///C:/Users/abdel/Desktop/Project-1/Vireon_Technical_Report.pdf) & [`generate_pdf_report.py`](file:///C:/Users/abdel/Desktop/Project-1/generate_pdf_report.py))**:
   - 9-page publication-grade PDF report strictly documenting the **12V Hyundai Verna 2007 (1.6L) electrical system** (`13.6231 V` mean bus voltage, 12-bit 3.30V ADC + dual ACS712-30A + INA219 hardware reconstruction laws, 39 causal features, and real 144,000-window verification metrics) with **zero references to 48V or synthetic simulation**.

---

## 2. Objective Verification Results (`verna 2007 1600.csv`)

### Held-Out Disjoint Run Test Split (80/20: 96 Train Runs / 24 Unseen Test Runs = 28,800 Windows)
- **Held-Out Test Accuracy:** `99.90%` (`28,772 / 28,800` unseen windows)
- **Held-Out Test Macro-F1:** `0.9983` (Target $\ge 0.85$) → **PASS**
- **Held-Out Test Overload-F1:** `0.9969` (Target $\ge 0.70$) → **PASS**
- **Held-Out Multiclass ROC-AUC (OvR Macro):** `1.0000` → **PASS**
- **Held-Out RUL MAE:** `1.236 s` (`1.03%` of 120s span, Target $\le 15.0\%$) → **PASS**
- **Held-Out RUL RMSE / $R^2$:** `2.316 s` / `0.9946` → **PASS**

### 5-Fold StratifiedGroupKFold Cross-Validation (120 Runs / 144,000 Windows)
- **5-Fold CV Macro-F1:** `0.9982 ± 0.0004` → **PASS**
- **5-Fold CV Overload-F1:** `0.9962` → **PASS**
- **5-Fold CV Run Verdict Accuracy:** `100.00%` (`120 / 120` runs) → **PASS**
- **5-Fold CV RUL MAE:** `1.219 s` (`1.02%` of span) → **PASS**
