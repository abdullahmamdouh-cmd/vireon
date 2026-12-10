/*
 * Vireon ESP-IDF v5.x Edge Inference & Signed Telemetry Firmware
 * Target: Hyundai Verna 2007 (12V) Automotive Wiring Harness Monitor
 *
 * Peripherals:
 *   - ADC1: CSM1 (ACS712-30A), CSM2 (ACS712-30A), LM35 temperature sensor
 *   - I2C Master: INA219 bus monitor at 0x40 (primary) / 0x41 (secondary)
 *   - Hardware Security: eFuse HMAC key derivation (`HMAC_KEY4`), on-chip
 *     unsealing of `vireon_model.c`, and RFC-2104 HMAC-SHA256 telemetry packets.
 */
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "sdkconfig.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "driver/gpio.h"
#include "driver/i2c_master.h"
#include "esp_adc/adc_cali.h"
#include "esp_adc/adc_cali_scheme.h"
#include "esp_adc/adc_oneshot.h"
#include "esp_err.h"
#include "esp_flash_encrypt.h"
#include "esp_log.h"
#include "esp_mac.h"

#include "vireon_features.h"
#include "vireon_model.h"
#include "vireon_security.h"

static const char *TAG = "vw_edge";

/* -------------------- Hardware Pin & Channel Mapping -------------------- */
#if CONFIG_IDF_TARGET_ESP32S3
#define VW_ADC_CHAN_CSM1        ADC_CHANNEL_0 /* GPIO1 */
#define VW_ADC_CHAN_CSM2        ADC_CHANNEL_1 /* GPIO2 */
#define VW_ADC_CHAN_TEMP        ADC_CHANNEL_2 /* GPIO3 */
#define VW_I2C_SDA_GPIO         8
#define VW_I2C_SCL_GPIO         9
#define VW_ALARM_LED_GPIO       48
#else
#define VW_ADC_CHAN_CSM1        ADC_CHANNEL_6 /* GPIO34 */
#define VW_ADC_CHAN_CSM2        ADC_CHANNEL_7 /* GPIO35 */
#define VW_ADC_CHAN_TEMP        ADC_CHANNEL_0 /* GPIO36 */
#define VW_I2C_SDA_GPIO         21
#define VW_I2C_SCL_GPIO         22
#define VW_ALARM_LED_GPIO       2
#endif

#define VW_I2C_PORT             I2C_NUM_0
#define VW_I2C_FREQ_HZ          100000
#define VW_INA219_ADDR_PRIMARY  0x40
#define VW_INA219_ADDR_ALT      0x41
#define VW_INA219_REG_SHUNT_V   0x01
#define VW_INA219_REG_BUS_V     0x02
#define VW_INA219_SHUNT_OHM     0.1f

/* -------------------- Sensor Calibration Constants -------------------- */
#define VW_SAMPLE_PERIOD_MS     100u
#define VW_WINDOW_SAMPLES       40u
#define VW_CSM_DIVIDER_GAIN     1.5f    /* 10k/20k divider scaling 5.0V -> 3.33V */
#define VW_ACS712_ZERO_V        2.5f
#define VW_ACS712_30A_V_PER_A   0.066f  /* 66 mV/A */

typedef struct {
    adc_oneshot_unit_handle_t adc_handle;
    adc_cali_handle_t cali_handle;
    bool cali_enabled;
    i2c_master_bus_handle_t i2c_bus;
    i2c_master_dev_handle_t ina_primary;
    i2c_master_dev_handle_t ina_alt;
} VwHardwareCtx;

static esp_err_t vw_hw_init_adc(VwHardwareCtx *hw) {
    adc_oneshot_unit_init_cfg_t unit_cfg = {
        .unit_id = ADC_UNIT_1,
        .ulp_mode = ADC_ULP_MODE_DISABLE,
    };
    ESP_ERROR_CHECK(adc_oneshot_new_unit(&unit_cfg, &hw->adc_handle));

    adc_oneshot_chan_cfg_t chan_cfg = {
        .bitwidth = ADC_BITWIDTH_DEFAULT,
        .atten = ADC_ATTEN_DB_12,
    };
    ESP_ERROR_CHECK(adc_oneshot_config_channel(hw->adc_handle, VW_ADC_CHAN_CSM1, &chan_cfg));
    ESP_ERROR_CHECK(adc_oneshot_config_channel(hw->adc_handle, VW_ADC_CHAN_CSM2, &chan_cfg));
    ESP_ERROR_CHECK(adc_oneshot_config_channel(hw->adc_handle, VW_ADC_CHAN_TEMP, &chan_cfg));

    hw->cali_enabled = false;
    hw->cali_handle = NULL;

#if ADC_CALI_SCHEME_CURVE_FITTING_SUPPORTED
    adc_cali_curve_fitting_config_t cali_cfg = {
        .unit_id = ADC_UNIT_1,
        .atten = ADC_ATTEN_DB_12,
        .bitwidth = ADC_BITWIDTH_DEFAULT,
    };
    if (adc_cali_create_scheme_curve_fitting(&cali_cfg, &hw->cali_handle) == ESP_OK) {
        hw->cali_enabled = true;
    }
#elif ADC_CALI_SCHEME_LINE_FITTING_SUPPORTED
    adc_cali_line_fitting_config_t cali_cfg = {
        .unit_id = ADC_UNIT_1,
        .atten = ADC_ATTEN_DB_12,
        .bitwidth = ADC_BITWIDTH_DEFAULT,
    };
    if (adc_cali_create_scheme_line_fitting(&cali_cfg, &hw->cali_handle) == ESP_OK) {
        hw->cali_enabled = true;
    }
#endif

    return ESP_OK;
}

static esp_err_t vw_hw_init_i2c(VwHardwareCtx *hw) {
    i2c_master_bus_config_t bus_cfg = {
        .clk_source = I2C_CLK_SRC_DEFAULT,
        .i2c_port = VW_I2C_PORT,
        .scl_io_num = VW_I2C_SCL_GPIO,
        .sda_io_num = VW_I2C_SDA_GPIO,
        .glitch_ignore_cnt = 7,
        .flags.enable_internal_pullup = true,
    };
    ESP_ERROR_CHECK(i2c_new_master_bus(&bus_cfg, &hw->i2c_bus));

    i2c_device_config_t dev_primary_cfg = {
        .dev_addr_length = I2C_ADDR_BIT_LEN_7,
        .device_address = VW_INA219_ADDR_PRIMARY,
        .scl_speed_hz = VW_I2C_FREQ_HZ,
    };
    ESP_ERROR_CHECK(i2c_master_bus_add_device(hw->i2c_bus, &dev_primary_cfg, &hw->ina_primary));

    i2c_device_config_t dev_alt_cfg = {
        .dev_addr_length = I2C_ADDR_BIT_LEN_7,
        .device_address = VW_INA219_ADDR_ALT,
        .scl_speed_hz = VW_I2C_FREQ_HZ,
    };
    ESP_ERROR_CHECK(i2c_master_bus_add_device(hw->i2c_bus, &dev_alt_cfg, &hw->ina_alt));

    return ESP_OK;
}

static float vw_read_adc_volts(const VwHardwareCtx *hw, adc_channel_t chan) {
    int raw = 0;
    if (adc_oneshot_read(hw->adc_handle, chan, &raw) != ESP_OK) {
        return 0.0f;
    }
    int mv = 0;
    if (hw->cali_enabled && adc_cali_raw_to_voltage(hw->cali_handle, raw, &mv) == ESP_OK) {
        return (float)mv * 0.001f;
    }
    return ((float)raw * 3.30f) / 4095.0f;
}

static float vw_read_acs712_amps(const VwHardwareCtx *hw, adc_channel_t chan) {
    float v_adc = vw_read_adc_volts(hw, chan);
    float v_sensor = v_adc * VW_CSM_DIVIDER_GAIN;
    return fabsf((v_sensor - VW_ACS712_ZERO_V) / VW_ACS712_30A_V_PER_A);
}

static float vw_read_lm35_temp_c(const VwHardwareCtx *hw) {
    float v = vw_read_adc_volts(hw, VW_ADC_CHAN_TEMP);
    if (v < 0.05f || v > 2.0f) {
        return 48.0f; /* Nominal fallback if LM35 bench jumper is disconnected */
    }
    return v * 100.0f;
}

static bool vw_read_ina219_dev(i2c_master_dev_handle_t dev, float *out_bus_v, float *out_curr_a) {
    uint8_t reg_bus = VW_INA219_REG_BUS_V;
    uint8_t buf[2] = {0, 0};
    if (i2c_master_transmit_receive(dev, &reg_bus, 1, buf, sizeof(buf), 50) != ESP_OK) {
        return false;
    }
    uint16_t raw_bus = ((uint16_t)buf[0] << 8) | (uint16_t)buf[1];
    *out_bus_v = (float)(raw_bus >> 3) * 0.004f;

    uint8_t reg_shunt = VW_INA219_REG_SHUNT_V;
    if (i2c_master_transmit_receive(dev, &reg_shunt, 1, buf, sizeof(buf), 50) != ESP_OK) {
        return false;
    }
    int16_t raw_shunt = (int16_t)(((uint16_t)buf[0] << 8) | (uint16_t)buf[1]);
    float shunt_v = (float)raw_shunt * 0.00001f;
    *out_curr_a = fabsf(shunt_v / VW_INA219_SHUNT_OHM);
    return true;
}

static void vw_format_device_id(char out_id[32]) {
    uint8_t mac[6] = {0};
    if (esp_efuse_mac_get_default(mac) == ESP_OK) {
        snprintf(out_id, 32, "vw-verna-%02x%02x%02x", mac[3], mac[4], mac[5]);
    } else {
        snprintf(out_id, 32, "vw-verna-node");
    }
}

void app_main(void) {
    gpio_config_t led_cfg = {
        .pin_bit_mask = (1ULL << VW_ALARM_LED_GPIO),
        .mode = GPIO_MODE_OUTPUT,
        .pull_up_en = GPIO_PULLUP_DISABLE,
        .pull_down_en = GPIO_PULLDOWN_DISABLE,
        .intr_type = GPIO_INTR_DISABLE,
    };
    ESP_ERROR_CHECK(gpio_config(&led_cfg));
    gpio_set_level(VW_ALARM_LED_GPIO, 0);

    if (!esp_flash_encryption_cfg_verify_release_mode()) {
        ESP_LOGW(TAG, "Flash Encryption is NOT in Release mode (development/unencrypted build)");
    }

    VwHardwareCtx hw;
    memset(&hw, 0, sizeof(hw));
    ESP_ERROR_CHECK(vw_hw_init_adc(&hw));
    ESP_ERROR_CHECK(vw_hw_init_i2c(&hw));

    uint8_t model_key[VW_HMAC_KEY_SIZE];
    uint8_t telemetry_key[VW_HMAC_KEY_SIZE];
    if (vw_derive_model_key(model_key) != 0 || vw_derive_telemetry_key(telemetry_key) != 0) {
        vw_secure_zero(model_key, sizeof(model_key));
        vw_secure_zero(telemetry_key, sizeof(telemetry_key));
        ESP_LOGE(TAG, "eFuse HMAC key derivation failed; halting fail-closed.");
        while (true) {
            gpio_set_level(VW_ALARM_LED_GPIO, 1);
            vTaskDelay(pdMS_TO_TICKS(500));
            gpio_set_level(VW_ALARM_LED_GPIO, 0);
            vTaskDelay(pdMS_TO_TICKS(500));
        }
    }

    char device_id[32];
    vw_format_device_id(device_id);

    VwFeatureState feat_state;
    vw_features_init(&feat_state);

    uint64_t seq = 0u;
    VwSample samples[VW_WINDOW_SAMPLES];
    float features[VW_NUM_FEATURES];
    char json_packet[256];

    ESP_LOGI(TAG, "Vireon ESP32 edge node initialized (device_id=%s)", device_id);

    TickType_t last_wake = xTaskGetTickCount();
    const TickType_t period_ticks = pdMS_TO_TICKS(VW_SAMPLE_PERIOD_MS);

    while (true) {
        for (size_t i = 0u; i < VW_WINDOW_SAMPLES; ++i) {
            float csm1 = vw_read_acs712_amps(&hw, VW_ADC_CHAN_CSM1);
            float csm2 = vw_read_acs712_amps(&hw, VW_ADC_CHAN_CSM2);
            float temp_c = vw_read_lm35_temp_c(&hw);

            float bus_v = 0.0f;
            float ina_i = 0.0f;
            bool ina_ok = vw_read_ina219_dev(hw.ina_primary, &bus_v, &ina_i);
            if (!ina_ok) {
                ina_ok = vw_read_ina219_dev(hw.ina_alt, &bus_v, &ina_i);
            }

            samples[i].csm1 = csm1;
            samples[i].csm2 = csm2;
            samples[i].temp_c = temp_c;
            if (ina_ok) {
                samples[i].v_bus = bus_v;
                samples[i].ina_i = ina_i;
                samples[i].power_w = bus_v * ina_i;
                samples[i].is_dropout = (csm1 < 0.08f && bus_v < 2.0f) ? 1u : 0u;
            } else {
                samples[i].v_bus = NAN;
                samples[i].ina_i = NAN;
                samples[i].power_w = NAN;
                samples[i].is_dropout = 1u;
            }

            vTaskDelayUntil(&last_wake, period_ticks);
        }

        VwWindowSummary summary;
        if (vw_summarize_samples(&feat_state, samples, VW_WINDOW_SAMPLES, 0.1f, &summary) == 0 &&
            vw_features_update(&feat_state, &summary, features) == 0) {
            VwPrediction pred;
            vw_predict(features, model_key, &pred);

            gpio_set_level(VW_ALARM_LED_GPIO, (pred.fault_code != 0u) ? 1 : 0);

            ++seq;
            if (vw_build_signed_packet(device_id, seq, &pred, telemetry_key, json_packet, sizeof(json_packet)) > 0) {
                printf("%s\n", json_packet);
            }
        }
    }
}
