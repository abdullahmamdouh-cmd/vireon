/*
 * Vireon ESP32 Causal Streaming Feature Extractor (C99, zero heap allocation).
 * Target: Hyundai Verna 2007 (12V) 4.0-second hardware telemetry windows.
 *
 * Converts 4.0-second window summaries into the exact 39 causal float features
 * expected by `vw_predict()` in `vireon_model.h` (`FEATURE_NAMES` order).
 */
#ifndef VIREON_FEATURES_H
#define VIREON_FEATURES_H

#include <stddef.h>
#include <stdint.h>
#include "vireon_model.h"

#ifdef __cplusplus
extern "C" {
#endif

#ifndef VW_NUM_FEATURES
#define VW_NUM_FEATURES 39
#endif

#define VW_WINDOW_DUR_S          4.0f
#define VW_DEFAULT_SAMPLE_DT_S   0.1f
#define VW_WINDOW_NOMINAL_SAMPLES 40u
#define VW_EWMA_ALPHA            0.3

/*
 * 4.0-second hardware window summary statistics.
 * Note: Units for ina_i_mean and ina_i_std are Amperes (A).
 *       Any field set to NaN falls back to physical defaults matching
 *       `src/features.py` / `RealModelPredictor.build_feature_vector`.
 */
typedef struct {
    float v_bus_mean;
    float v_bus_std;
    float v_bus_min;
    float v_bus_max;
    float csm1_mean;
    float csm1_std;
    float csm1_max;
    float csm2_mean;
    float csm2_std;
    float ina_i_mean;
    float ina_i_std;
    float temp_c_mean;
    float temp_c_max;
    float temp_c_slope;
    float didt_peak;
    float didt_std;
    float r_median_ohm;
    float dropout_frac;
    float power_w_mean;
    float outlier_frac;
    /* Optional moments from raw 40-sample buffers (<=0/NaN uses analytical fallback) */
    float csm1_rms;
    float csm1_mad;
    uint8_t has_csm1_mad;
} VwWindowSummary;

/*
 * Raw 10 Hz hardware sample captured by ADC + INA219 peripherals.
 */
typedef struct {
    float v_bus;
    float csm1;
    float csm2;
    float ina_i;
    float temp_c;
    float power_w;
    uint8_t is_dropout;
} VwSample;

/*
 * Persistent per-run / per-boot causal state.
 * - window_idx == 0: causal self-reference (r_baseline_delta = 0, r_ratio = 1,
 *   r_circuit_slope = 0); initializes EWMA to current imbalance.
 * - window_idx == 1: captures post-inrush stable resistance baseline `r_baseline`.
 * - window_idx >= 1: updates EWMA (`alpha = 0.3`) and computes causal resistance
 *   delta, ratio, and inter-window slope relative to `r_baseline` / `r_prev`.
 */
typedef struct {
    uint32_t window_idx;
    double r_baseline;
    double r_prev;
    double csm_imbalance_ewma;
    double temp_prev_win;
    uint8_t has_prev_temp;
} VwFeatureState;

/* Initialize/reset causal feature extractor state at boot or new drive cycle. */
void vw_features_init(VwFeatureState *state);

/* Initialize a summary struct with NaN placeholders so partial fields use defaults. */
void vw_window_summary_init(VwWindowSummary *summary);

/*
 * Summarize a contiguous 4.0-second buffer of 10 Hz hardware samples (`count` samples,
 * typically 40) into a `VwWindowSummary` suitable for `vw_features_update()`.
 * Zero heap allocation (uses fixed-size stack scratch buffer for up to 64 samples).
 * Returns 0 on success, -1 on invalid arguments.
 */
int vw_summarize_samples(
    VwFeatureState *state,
    const VwSample *samples,
    size_t count,
    float sample_dt_s,
    VwWindowSummary *out_summary
);

/*
 * Extract the 39 canonical float features in `FEATURE_NAMES` order from a 4.0-second
 * window summary and advance `state` causally by one window.
 * Returns 0 on success, -1 on invalid arguments.
 */
int vw_features_update(
    VwFeatureState *state,
    const VwWindowSummary *summary,
    float out_features[VW_NUM_FEATURES]
);

#ifdef __cplusplus
}
#endif

#endif /* VIREON_FEATURES_H */
