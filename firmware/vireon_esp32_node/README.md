# Vireon ESP32 Edge Inference & Security Firmware (`vireon_esp32_node`)

ESP-IDF v5.x firmware project for on-chip **Hyundai Verna 2007 (12V)** wiring harness fault classification, Remaining Useful Life (RUL) regression, and HMAC-SHA256 authenticated telemetry.

---

## Architecture & Module Layout

| File | Purpose |
| :--- | :--- |
| [`vireon_features.h`](vireon_features.h) / [`vireon_features.c`](vireon_features.c) | Pure C99 zero-heap causal streaming feature extractor (`VwFeatureState`). Converts 4.0s hardware windows into the 39 canonical `FEATURE_NAMES` features with `w=0` self-reference, `w=1` post-inrush resistance baseline, and `alpha=0.3` EWMA branch imbalance. |
| [`../vireon_edge_model/vireon_model.h`](../vireon_edge_model/vireon_model.h) / [`vireon_model.c`](../vireon_edge_model/vireon_model.c) | Anti-RE sealed `HistGradientBoosting` classifier (750 trees) + RUL regressor (150 trees) with zero plaintext class/feature strings in Flash. |
| [`vireon_security.h`](vireon_security.h) / [`vireon_security.c`](vireon_security.c) | Pure C99 RFC-2104 `HMAC-SHA256`, constant-time compare (`vw_ct_memcmp`), eFuse key derivation (`vw_derive_model_key` / `vw_derive_telemetry_key` via `psa_mac_compute` / `esp_hmac_calculate`), and signed JSON packet builder (`vw_build_signed_packet`). |
| [`main/main.c`](main/main.c) | ESP-IDF v5.x FreeRTOS acquisition task: samples ADC1 (`CSM1`, `CSM2`, `LM35`) + I2C (`INA219` at `0x40`/`0x41`) at 10 Hz (`40` samples = `4.0 s`), runs `vw_predict()`, drives fault LED, and prints signed JSON telemetry packets. |
| [`sdkconfig.defaults.security`](sdkconfig.defaults.security) | Production hardening profile: Release Flash Encryption, Secure Boot v2, JTAG disable, ROM download mode disabled, PSA Crypto enabled. |

---

## Hardware Wiring (ESP32-S3 Reference)

| Signal | ESP32-S3 Pin | Notes |
| :--- | :--- | :--- |
| `CSM1` (`ACS712-30A`) | `GPIO1` (`ADC1_CH0`) | 10k/20k resistor divider (`1.5x` gain) |
| `CSM2` (`ACS712-30A`) | `GPIO2` (`ADC1_CH1`) | 10k/20k resistor divider (`1.5x` gain) |
| `LM35` (`10 mV/°C`) | `GPIO3` (`ADC1_CH2`) | Direct analog input (`48.0 °C` bench fallback if unconnected) |
| `I2C SDA` (`INA219`) | `GPIO8` | 4.7k pull-up to 3.3V (`0x40` primary / `0x41` alt) |
| `I2C SCL` (`INA219`) | `GPIO9` | 100 kHz standard mode |
| `Fault Alarm LED` | `GPIO48` | High when `fault_code != 0` |

> **Fault Codes (`vireon_model.h`):** `0 = healthy`, `1 = high_contact_resistance`, `2 = intermittent_open`, `3 = overload`, `4 = partial_short`.

---

## Canonical Packet & Signature Format

Each 4.0-second window emits a single-line JSON telemetry frame signed using **RFC-2104 HMAC-SHA256** with the derived telemetry subkey (`HMAC-SHA256(eFuse_root, "vireon-telemetry-v1")`):

```text
canonical_string = "{device_id}|{seq}|{fault_code}|{health_index:.4f}|{predicted_rul_s:.2f}"
```

Example payload:

```json
{"device_id":"vw-verna-a1b2c3","seq":1,"fault_code":0,"confidence":0.9999,"health_index":0.9999,"predicted_rul_s":-1.00,"hmac":"<64-hex-chars>"}
```

When `fault_code == 0` (`healthy`), `predicted_rul_s` is `-1.00`.

---

## Security Provisioning & Flashing Workflow (ESP-IDF v5.x)

> **WARNING:** Burning eFuses (`HMAC_UP`, `FLASH_CRYPT_CNT`, `SECURE_BOOT_EN`, JTAG disable) is **permanent and irreversible**. Always verify on a development board before locking down production hardware.

### 1. Generate Hardware Root Secret & Provision eFuse `HMAC_KEY4`
```bash
# Generate a 256-bit (32-byte) device root secret on an air-gapped HSM/host
python -c "import os; open('hmac_root_key.bin','wb').write(os.urandom(32))"

# Burn into eFuse key block 4 (HMAC_KEY4) with upstream software HMAC purpose (read/write protected)
espefuse.py --chip esp32s3 --port COM4 burn_key BLOCK_KEY4 hmac_root_key.bin HMAC_UP
```

### 2. Derive Sealing Key & Export Matching Model Table
The firmware derives the model unsealing key on-chip as `HMAC-SHA256(eFuse_HMAC_KEY4, "vireon-model-v1")`:
```bash
# Compute the 32-byte model key hex without printing the raw eFuse root secret
MODEL_KEY_HEX=$(python -c "import hmac, hashlib; k=open('hmac_root_key.bin','rb').read(); print(hmac.new(k, b'vireon-model-v1', hashlib.sha256).hexdigest())")

# Export sealed C99 model into firmware/vireon_edge_model/
python export_model_to_c.py --key-hex "$MODEL_KEY_HEX"
```

### 3. Generate Secure Boot v2 Key & Harden JTAG
```bash
# Generate RSA-3072 Secure Boot v2 signing key
espsecure.py generate_signing_key --version 2 secure_boot_signing_key.pem

# Permanently disable USB-JTAG and pad JTAG interfaces in production
espefuse.py --chip esp32s3 --port COM4 burn_efuse DIS_USB_JTAG 1 HARD_DIS_JTAG 1
```

### 4. Build & Flash with Release Security Defaults
```bash
cd firmware/vireon_esp32_node
idf.py set-target esp32s3
idf.py -D SDKCONFIG_DEFAULTS="sdkconfig.defaults.security" build
idf.py -p COM4 flash monitor
```

On first boot, the ESP-IDF second-stage bootloader generates a hardware random Flash Encryption key, burns Release mode eFuses (`DIS_DOWNLOAD_MANUAL_ENCRYPT`), encrypts Flash in-place, and locks Secure Boot v2 verification.

---

## Host GCC Verification

The causal feature extractor, sealed model inference, and RFC-2104 security module are verified on host `gcc` against the real `verna 2007 1600.csv` dataset and Python `verna_classifier.joblib`:

```bash
pytest tests/test_esp32_edge_pipeline.py -v
```
