/*
 * Vireon ESP32 Causal Streaming Feature Extractor Implementation (C99).
 * Zero heap allocation, zero plaintext feature/class strings in binary.
 */
#include "vireon_features.h"

#include <math.h>
#include <string.h>

#define VW_MAX_STACK_SAMPLES 64u

static double vw_clamp_d(double x, double lo, double hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

static int vw_isfinite_f(float x) {
    return isfinite(x) ? 1 : 0;
}

static void vw_sort_doubles(double *arr, size_t n) {
    for (size_t i = 1; i < n; ++i) {
        double key = arr[i];
        size_t j = i;
        while (j > 0 && arr[j - 1] > key) {
            arr[j] = arr[j - 1];
            --j;
        }
        arr[j] = key;
    }
}

static double vw_median_sorted(const double *sorted, size_t n) {
    if (n == 0u) return 0.0;
    if ((n & 1u) != 0u) {
        return sorted[n / 2u];
    }
    return 0.5 * (sorted[(n / 2u) - 1u] + sorted[n / 2u]);
}

void vw_features_init(VwFeatureState *state) {
    if (state == NULL) return;
    memset(state, 0, sizeof(*state));
}

void vw_window_summary_init(VwWindowSummary *summary) {
    if (summary == NULL) return;
    summary->v_bus_mean = NAN;
    summary->v_bus_std = NAN;
    summary->v_bus_min = NAN;
    summary->v_bus_max = NAN;
    summary->csm1_mean = NAN;
    summary->csm1_std = NAN;
    summary->csm1_max = NAN;
    summary->csm2_mean = NAN;
    summary->csm2_std = NAN;
    summary->ina_i_mean = NAN;
    summary->ina_i_std = NAN;
    summary->temp_c_mean = NAN;
    summary->temp_c_max = NAN;
    summary->temp_c_slope = NAN;
    summary->didt_peak = NAN;
    summary->didt_std = NAN;
    summary->r_median_ohm = NAN;
    summary->dropout_frac = NAN;
    summary->power_w_mean = NAN;
    summary->outlier_frac = NAN;
    summary->csm1_rms = NAN;
    summary->csm1_mad = NAN;
    summary->has_csm1_mad = 0u;
}

int vw_summarize_samples(
    VwFeatureState *state,
    const VwSample *samples,
    size_t count,
    float sample_dt_s,
    VwWindowSummary *out_summary
) {
    if (samples == NULL || out_summary == NULL || count == 0u || count > VW_MAX_STACK_SAMPLES) {
        return -1;
    }

    vw_window_summary_init(out_summary);
    double dt = (sample_dt_s > 1e-4f) ? (double)sample_dt_s : (double)VW_DEFAULT_SAMPLE_DT_S;

    double v_sum = 0.0, v_min = 1e9, v_max = -1e9;
    double c1_sum = 0.0, c1_sq = 0.0, c1_max = -1e9;
    double c2_sum = 0.0;
    double ina_sum = 0.0;
    double t_sum = 0.0, t_max = -1e9;
    double p_sum = 0.0;
    size_t valid_count = 0u;
    size_t drop_count = 0u;

    double c1_vals[VW_MAX_STACK_SAMPLES];
    double r_vals[VW_MAX_STACK_SAMPLES];
    double didt_vals[VW_MAX_STACK_SAMPLES];
    size_t r_count = 0u;
    size_t didt_count = 0u;

    for (size_t i = 0; i < count; ++i) {
        const VwSample *s = &samples[i];
        int drop = (s->is_dropout != 0u) || !isfinite(s->v_bus) || !isfinite(s->csm1);
        if (drop) {
            ++drop_count;
            continue;
        }
        double v = (double)s->v_bus;
        double c1 = (double)s->csm1;
        double c2 = isfinite(s->csm2) ? (double)s->csm2 : 0.0;
        double ina = isfinite(s->ina_i) ? (double)s->ina_i : 0.457;
        double tc = isfinite(s->temp_c) ? (double)s->temp_c : 47.4474;
        double pw = isfinite(s->power_w) ? (double)s->power_w : (v * ina);

        v_sum += v;
        if (v < v_min) v_min = v;
        if (v > v_max) v_max = v;

        c1_sum += c1;
        c1_sq += c1 * c1;
        if (c1 > c1_max) c1_max = c1;
        c1_vals[valid_count] = c1;

        c2_sum += c2;
        ina_sum += ina;
        t_sum += tc;
        if (tc > t_max) t_max = tc;
        p_sum += pw;

        r_vals[r_count++] = v / (c1 > 0.1 ? c1 : 0.1);
        ++valid_count;
    }

    out_summary->dropout_frac = (float)((double)drop_count / (double)count);

    if (valid_count == 0u) {
        /* Full-packet dropout sentinel matches `verna 2007 1600.csv` */
        out_summary->r_median_ohm = 999.0f;
        return 0;
    }

    double n_val = (double)valid_count;
    double v_mean = v_sum / n_val;
    double c1_mean = c1_sum / n_val;
    double c2_mean = c2_sum / n_val;
    double ina_mean = ina_sum / n_val;
    double t_mean = t_sum / n_val;
    double p_mean = p_sum / n_val;

    double v_var = 0.0, c1_var = 0.0, c2_var = 0.0, ina_var = 0.0;
    double t_num = 0.0, t_den = 0.0;
    double t_idx_mean = 0.5 * (double)(count - 1u) * dt;
    size_t v_pos = 0u;

    for (size_t i = 0; i < count; ++i) {
        const VwSample *s = &samples[i];
        int drop = (s->is_dropout != 0u) || !isfinite(s->v_bus) || !isfinite(s->csm1);
        if (drop) continue;

        double v = (double)s->v_bus;
        double c1 = (double)s->csm1;
        double c2 = isfinite(s->csm2) ? (double)s->csm2 : 0.0;
        double ina = isfinite(s->ina_i) ? (double)s->ina_i : 0.457;
        double tc = isfinite(s->temp_c) ? (double)s->temp_c : 47.4474;

        v_var += (v - v_mean) * (v - v_mean);
        c1_var += (c1 - c1_mean) * (c1 - c1_mean);
        c2_var += (c2 - c2_mean) * (c2 - c2_mean);
        ina_var += (ina - ina_mean) * (ina - ina_mean);

        double ti = ((double)i * dt) - t_idx_mean;
        t_num += ti * (tc - t_mean);
        t_den += ti * ti;
        ++v_pos;
    }
    (void)v_pos;

    double v_std = sqrt(v_var / n_val);
    double c1_std = sqrt(c1_var / n_val);
    double c2_std = sqrt(c2_var / n_val);
    double ina_std = sqrt(ina_var / n_val);
    double c1_rms = sqrt(c1_sq / n_val);

    /* 3-sigma outlier fraction on CSM1 */
    size_t outliers = 0u;
    if (c1_std > 1e-4) {
        for (size_t i = 0; i < valid_count; ++i) {
            if (fabs(c1_vals[i] - c1_mean) > 3.0 * c1_std) {
                ++outliers;
            }
        }
    }

    /* MAD of CSM1 */
    double c1_sorted[VW_MAX_STACK_SAMPLES];
    memcpy(c1_sorted, c1_vals, valid_count * sizeof(double));
    vw_sort_doubles(c1_sorted, valid_count);
    double c1_med = vw_median_sorted(c1_sorted, valid_count);
    double c1_devs[VW_MAX_STACK_SAMPLES];
    for (size_t i = 0; i < valid_count; ++i) {
        c1_devs[i] = fabs(c1_vals[i] - c1_med);
    }
    vw_sort_doubles(c1_devs, valid_count);
    double c1_mad = vw_median_sorted(c1_devs, valid_count);

    /* Median resistance */
    vw_sort_doubles(r_vals, r_count);
    double r_med = vw_median_sorted(r_vals, r_count);

    /* Inter-sample |di/dt| peak & std */
    double didt_peak = 0.0;
    double didt_sum = 0.0;
    for (size_t i = 1u; i < count; ++i) {
        if (samples[i].is_dropout == 0u && samples[i - 1u].is_dropout == 0u &&
            isfinite(samples[i].csm1) && isfinite(samples[i - 1u].csm1)) {
            double d = fabs((double)samples[i].csm1 - (double)samples[i - 1u].csm1) / dt;
            didt_vals[didt_count++] = d;
            didt_sum += d;
            if (d > didt_peak) didt_peak = d;
        }
    }
    double didt_std = 0.0;
    if (didt_count > 0u) {
        double didt_mean = didt_sum / (double)didt_count;
        double dvar = 0.0;
        for (size_t i = 0; i < didt_count; ++i) {
            double diff = didt_vals[i] - didt_mean;
            dvar += diff * diff;
        }
        didt_std = sqrt(dvar / (double)didt_count);
    }

    /* Temperature OLS slope within window, with inter-window fallback if flat/1-point */
    double t_slope = (t_den > 1e-12) ? (t_num / t_den) : 0.0;
    if (state != NULL) {
        if (t_den <= 1e-12 && state->has_prev_temp) {
            t_slope = (t_mean - state->temp_prev_win) / ((double)count * dt);
        }
        state->temp_prev_win = t_mean;
        state->has_prev_temp = 1u;
    }

    out_summary->v_bus_mean = (float)v_mean;
    out_summary->v_bus_std = (float)v_std;
    out_summary->v_bus_min = (float)v_min;
    out_summary->v_bus_max = (float)v_max;
    out_summary->csm1_mean = (float)c1_mean;
    out_summary->csm1_std = (float)c1_std;
    out_summary->csm1_max = (float)c1_max;
    out_summary->csm2_mean = (float)c2_mean;
    out_summary->csm2_std = (float)c2_std;
    out_summary->ina_i_mean = (float)ina_mean;
    out_summary->ina_i_std = (float)ina_std;
    out_summary->temp_c_mean = (float)t_mean;
    out_summary->temp_c_max = (float)t_max;
    out_summary->temp_c_slope = (float)t_slope;
    out_summary->didt_peak = (float)didt_peak;
    out_summary->didt_std = (float)didt_std;
    out_summary->r_median_ohm = (float)r_med;
    out_summary->power_w_mean = (float)p_mean;
    out_summary->outlier_frac = (float)((double)outliers / n_val);
    out_summary->csm1_rms = (float)c1_rms;
    out_summary->csm1_mad = (float)c1_mad;
    out_summary->has_csm1_mad = 1u;

    return 0;
}

int vw_features_update(
    VwFeatureState *state,
    const VwWindowSummary *summary,
    float out_features[VW_NUM_FEATURES]
) {
    if (state == NULL || summary == NULL || out_features == NULL) {
        return -1;
    }

    int r_sentinel = vw_isfinite_f(summary->r_median_ohm) && (summary->r_median_ohm >= 900.0f);

    double ina_i_mean = vw_isfinite_f(summary->ina_i_mean) ? (double)summary->ina_i_mean : 0.457;
    double ina_i_std  = vw_isfinite_f(summary->ina_i_std)  ? (double)summary->ina_i_std  : 0.026593;

    double csm1_mean = vw_isfinite_f(summary->csm1_mean) ? (double)summary->csm1_mean : 8.64885;
    double csm1_std  = vw_isfinite_f(summary->csm1_std)  ? (double)summary->csm1_std  : 0.6513;
    double csm1_max  = vw_isfinite_f(summary->csm1_max)  ? (double)summary->csm1_max  : (csm1_mean + 2.0 * csm1_std);

    double csm2_mean = vw_isfinite_f(summary->csm2_mean) ? (double)summary->csm2_mean : 5.099;
    double csm2_std  = vw_isfinite_f(summary->csm2_std)  ? (double)summary->csm2_std  : 0.5697;

    double power_w_mean;
    if (vw_isfinite_f(summary->power_w_mean)) {
        power_w_mean = (double)summary->power_w_mean;
    } else if (vw_isfinite_f(summary->v_bus_mean)) {
        power_w_mean = (double)summary->v_bus_mean * ina_i_mean;
    } else {
        power_w_mean = 6.258;
    }

    double v_mean;
    if (vw_isfinite_f(summary->v_bus_mean) && summary->v_bus_mean > 0.0f) {
        v_mean = vw_clamp_d((double)summary->v_bus_mean, 9.0, 16.0);
    } else if (ina_i_mean > 0.010 && power_w_mean > 0.0) {
        v_mean = vw_clamp_d(power_w_mean / ina_i_mean, 9.0, 16.0);
    } else if (csm1_mean > 0.100 && !r_sentinel &&
               vw_isfinite_f(summary->r_median_ohm) && summary->r_median_ohm > 0.010f) {
        v_mean = vw_clamp_d(csm1_mean * (double)summary->r_median_ohm, 9.0, 16.0);
    } else {
        v_mean = 13.6649;
    }

    double v_std = vw_isfinite_f(summary->v_bus_std) ? (double)summary->v_bus_std : 0.1509;
    double v_min = vw_isfinite_f(summary->v_bus_min)
                 ? (double)summary->v_bus_min
                 : vw_clamp_d(v_mean - 2.5 * v_std, 9.0, 16.0);
    double v_max = vw_isfinite_f(summary->v_bus_max)
                 ? (double)summary->v_bus_max
                 : vw_clamp_d(v_mean + 2.5 * v_std, 9.0, 16.0);

    double temp_mean  = vw_isfinite_f(summary->temp_c_mean)  ? (double)summary->temp_c_mean  : 47.4474;
    double temp_max   = vw_isfinite_f(summary->temp_c_max)   ? (double)summary->temp_c_max   : (temp_mean + 1.3);
    double temp_slope = vw_isfinite_f(summary->temp_c_slope) ? (double)summary->temp_c_slope : 0.0;

    double didt_peak    = vw_isfinite_f(summary->didt_peak)    ? (double)summary->didt_peak    : 0.0;
    double didt_std     = vw_isfinite_f(summary->didt_std)     ? (double)summary->didt_std     : 0.0;
    double outlier_frac = vw_isfinite_f(summary->outlier_frac) ? (double)summary->outlier_frac : 0.0;

    double dropout_frac;
    if (r_sentinel) {
        dropout_frac = 1.0;
    } else if (vw_isfinite_f(summary->dropout_frac)) {
        dropout_frac = vw_clamp_d((double)summary->dropout_frac, 0.0, 1.0);
    } else {
        dropout_frac = 0.0;
    }

    double r_median;
    if (!r_sentinel && vw_isfinite_f(summary->r_median_ohm)) {
        r_median = (double)summary->r_median_ohm;
    } else {
        r_median = v_mean / fmax(csm1_mean, 0.1);
    }

    double csm1_rms;
    if (vw_isfinite_f(summary->csm1_rms) && summary->csm1_rms > 0.0f) {
        csm1_rms = (double)summary->csm1_rms;
    } else {
        csm1_rms = sqrt(csm1_mean * csm1_mean + csm1_std * csm1_std);
    }

    double csm1_mad;
    if (vw_isfinite_f(summary->csm1_mad) &&
        (summary->csm1_mad > 0.0f || (summary->has_csm1_mad != 0u && summary->csm1_mad >= 0.0f))) {
        csm1_mad = (double)summary->csm1_mad;
    } else {
        csm1_mad = 0.3297;
    }

    /* Feature 6: Contact Resistance Progression */
    double r_circuit_mean = r_median;
    double denom_c1 = fmax(csm1_mean, 0.1);
    double r_circuit_std = vw_clamp_d(
        (v_std / denom_c1) + r_median * (csm1_std / denom_c1),
        0.0,
        50.0
    );
    double r_circuit_min = vw_clamp_d(
        v_min / fmax(csm1_max, 0.1),
        0.0,
        fmax(r_circuit_mean, 0.0)
    );
    double r_circuit_max = fmax(
        r_circuit_mean,
        vw_clamp_d(v_max / fmax(csm1_mean - csm1_std, 0.1), 0.0, 100.0)
    );

    double r_circuit_slope;
    double r_baseline_delta;
    double r_ratio;
    const double window_dur_s = (double)VW_WINDOW_DUR_S;

    if (state->window_idx == 0u) {
        /* w = 0: strictly causal self-reference */
        r_circuit_slope = 0.0;
        state->r_baseline = r_circuit_mean;
        state->r_prev = r_circuit_mean;
        r_baseline_delta = 0.0;
        r_ratio = 1.0;
    } else {
        r_circuit_slope = (r_circuit_mean - state->r_prev) / window_dur_s;
        if (state->window_idx == 1u) {
            /* w = 1: post-inrush causal baseline */
            state->r_baseline = r_circuit_mean;
        }
        r_baseline_delta = r_circuit_mean - state->r_baseline;
        r_ratio = r_circuit_mean / fmax(state->r_baseline, 0.001);
        state->r_prev = r_circuit_mean;
    }

    /* Feature 7: Dual-Sensor Branch Leakage & Imbalance */
    double csm_ratio_mean;
    if (fabs(csm1_mean) < 0.01 && fabs(csm2_mean) < 0.01) {
        csm_ratio_mean = 1.0;
    } else {
        csm_ratio_mean = csm2_mean / fmax(csm1_mean, 0.01);
    }
    double ratio_spread = vw_clamp_d(csm2_std / denom_c1, 0.0, 5.0);
    double csm_ratio_min = fmax(0.0, csm_ratio_mean - ratio_spread);
    double csm_ratio_max = csm_ratio_mean + ratio_spread;

    double csm_imbalance_mean = vw_clamp_d(
        fabs(csm1_mean - csm2_mean) / fmax(fabs(csm1_mean) + fabs(csm2_mean), 0.01),
        0.0,
        1.0
    );
    double csm2_low = fmax(csm2_mean - csm2_std, 0.0);
    double csm_imbalance_max = vw_clamp_d(
        fabs(csm1_max - csm2_low) / fmax(csm1_max + csm2_low, 0.01),
        csm_imbalance_mean,
        1.0
    );

    if (state->window_idx == 0u) {
        state->csm_imbalance_ewma = csm_imbalance_mean;
    } else {
        state->csm_imbalance_ewma =
            VW_EWMA_ALPHA * csm_imbalance_mean + (1.0 - VW_EWMA_ALPHA) * state->csm_imbalance_ewma;
    }

    /* Feature 8: Arcing & Intermittent Open Metrics */
    double dropout_frac_mean = dropout_frac;
    double dropout_frac_max = vw_clamp_d(
        dropout_frac * 1.25 + (v_min <= 0.5 ? 0.25 : 0.0),
        dropout_frac,
        1.0
    );
    double dropout_count = rint(dropout_frac * (double)VW_WINDOW_NOMINAL_SAMPLES);
    double outlier_3sigma_frac = outlier_frac;
    double current_hf_jitter = csm1_mad;

    /* Feature 9: Thermal-Stress Tracking */
    double joule_energy = (csm1_rms * csm1_rms) * window_dur_s;
    double temp_c_mean = temp_mean;
    double temp_c_max = temp_max;
    double temp_c_min = fmin(temp_mean, 2.0 * temp_mean - temp_max);
    double temp_c_slope = temp_slope;
    double thermal_to_elec_ratio = vw_clamp_d(
        temp_c_slope / fmax(joule_energy, 0.01),
        -100.0,
        100.0
    );
    double thermal_stress_index = joule_energy + fmax(temp_c_mean - 45.0, 0.0) * 10.0;

    /* Emit 39 features in canonical `FEATURE_NAMES` order */
    out_features[0]  = (float)r_circuit_mean;
    out_features[1]  = (float)r_circuit_std;
    out_features[2]  = (float)r_circuit_min;
    out_features[3]  = (float)r_circuit_max;
    out_features[4]  = (float)r_circuit_slope;
    out_features[5]  = (float)r_baseline_delta;
    out_features[6]  = (float)r_ratio;

    out_features[7]  = (float)csm_ratio_mean;
    out_features[8]  = (float)csm_ratio_min;
    out_features[9]  = (float)csm_ratio_max;
    out_features[10] = (float)csm_imbalance_mean;
    out_features[11] = (float)csm_imbalance_max;
    out_features[12] = (float)state->csm_imbalance_ewma;

    out_features[13] = (float)dropout_frac_mean;
    out_features[14] = (float)dropout_frac_max;
    out_features[15] = (float)dropout_count;
    out_features[16] = (float)didt_peak;
    out_features[17] = (float)didt_std;
    out_features[18] = (float)outlier_3sigma_frac;
    out_features[19] = (float)current_hf_jitter;

    out_features[20] = (float)joule_energy;
    out_features[21] = (float)temp_c_mean;
    out_features[22] = (float)temp_c_max;
    out_features[23] = (float)temp_c_min;
    out_features[24] = (float)temp_c_slope;
    out_features[25] = (float)thermal_to_elec_ratio;
    out_features[26] = (float)thermal_stress_index;

    out_features[27] = (float)v_mean;
    out_features[28] = (float)v_std;
    out_features[29] = (float)v_min;
    out_features[30] = (float)v_max;
    out_features[31] = (float)csm1_mean;
    out_features[32] = (float)csm1_std;
    out_features[33] = (float)csm1_max;
    out_features[34] = (float)csm2_mean;
    out_features[35] = (float)csm2_std;
    out_features[36] = (float)ina_i_mean;
    out_features[37] = (float)ina_i_std;
    out_features[38] = (float)power_w_mean;

    state->window_idx++;
    return 0;
}
