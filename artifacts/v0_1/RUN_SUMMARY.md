# Vireon Real-Data Model Verification Summary (`verna 2007 1600.csv`)

## 1. Dataset & Ingestion Integrity
- **Source File:** `verna 2007 1600.csv` (100% real pre-aggregated 4.0s hardware windows, **0% synthetic data**)
- **Total Windows Processed:** `144,000` rows across `120` deterministic run blocks (`RUN_001` .. `RUN_120`, 1,200 windows/run)
- **Full-Packet Dropout Sentinel Recovery:** `1,080` rows with `R median ohm == 999.0` and 25 missing sensor channels imputed with `dropout_frac = 1.0`, bounded 12V bus voltage, and **0 NaNs across all columns**
- **12V Automotive Profile Check:** `PASS` (Mean `v_bus` = `13.6231 V`, Bounds = `[9.2583 V, 15.1699 V]`)

## 2. Regime Distribution Across 144,000 Windows
| Fault Code | Operating Regime | Window Count | Share (%) |
| :--- | :--- | ---: | ---: |
| `0` | `healthy` | `109,874` | `76.30%` |
| `1` | `high_contact_resistance` | `15,960` | `11.08%` |
| `2` | `overload` | `1,457` | `1.01%` |
| `3` | `partial_short` | `11,278` | `7.83%` |
| `4` | `intermittent_open` | `5,431` | `3.77%` |

## 3. Held-Out Disjoint Run Test Metrics (80/20 Split: 96 Train Runs / 24 Test Runs)
- **Held-Out Test Accuracy:** `99.90%` (`28,800` unseen windows)
- **Held-Out Test Macro-F1:** `0.9983` (Target `>= 0.85`)
- **Held-Out Test Weighted-F1:** `0.9990`
- **Held-Out Test Overload-F1:** `0.9969` (Target `>= 0.70`)
- **Held-Out Multiclass ROC-AUC (OvR Macro):** `1.0000`
- **Held-Out RUL MAE:** `1.236 s` (`1.03%` of 120s span, Target `<= 15.0%`)
- **Held-Out RUL RMSE:** `2.316 s`
- **Held-Out RUL R² Score:** `0.9946`

### Per-Class Held-Out Test Performance
| Class | Precision | Recall | F1-Score | Support |
| :--- | ---: | ---: | ---: | ---: |
| `healthy` | `0.9992` | `0.9995` | `0.9994` | `21,962` |
| `high_contact_resistance` | `0.9984` | `0.9952` | `0.9968` | `3,147` |
| `intermittent_open` | `1.0000` | `1.0000` | `1.0000` | `1,106` |
| `overload` | `0.9938` | `1.0000` | `0.9969` | `319` |
| `partial_short` | `0.9982` | `0.9987` | `0.9985` | `2,266` |

## 4. 5-Fold StratifiedGroupKFold Cross-Validation (All 120 Runs / 144,000 Windows)
- **5-Fold CV Macro-F1:** `0.9982 ± 0.0004`
- **5-Fold CV Overload-F1:** `0.9962`
- **5-Fold CV Run Verdict Accuracy:** `100.00%`
- **5-Fold CV RUL MAE:** `1.219 s` (`1.02%` of 120s span)

## 5. Top 10 Physical Features by Permutation Importance
| Rank | Feature Name | Mean Macro-F1 Drop | Std |
| ---: | :--- | ---: | ---: |
| 1 | `dropout_frac_max` | `0.20021` | `0.00333` |
| 2 | `csm1_max` | `0.14265` | `0.00823` |
| 3 | `r_circuit_mean` | `0.13450` | `0.00169` |
| 4 | `v_bus_mean` | `0.09337` | `0.00317` |
| 5 | `temp_c_slope` | `0.06744` | `0.00434` |
| 6 | `didt_peak` | `0.06550` | `0.00357` |
| 7 | `csm_imbalance_mean` | `0.03933` | `0.00178` |
| 8 | `r_circuit_min` | `0.02993` | `0.00249` |
| 9 | `csm_ratio_mean` | `0.02601` | `0.00087` |
| 10 | `dropout_frac_mean` | `0.02484` | `0.00104` |

## 6. Generated Artifacts
- `artifacts/v0_1/verna_classifier.joblib` & `artifacts/v0_1/models/classifier.joblib`
- `artifacts/v0_1/verna_regressor.joblib` & `artifacts/v0_1/models/rul_regressor.joblib`
- `artifacts/v0_1/reports/metrics.json`
- `artifacts/v0_1/reports/per_class_metrics.csv`
- `artifacts/v0_1/reports/cv_folds.csv`
- `artifacts/v0_1/reports/feature_importance.csv`
- `artifacts/v0_1/reports/poc_real_streams.json` (824.3 KB)
