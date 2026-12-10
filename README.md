# Vireon — Hyundai Verna 2007 (12V) Wiring Harness Diagnostics & RUL System

Vireon is an automotive predictive-maintenance system for 12V wiring harnesses combining hardware telemetry (`INA219` + dual `ACS712-30A` + thermal sensing), edge inference on `ESP32`, `HMAC-SHA256` signed telemetry with monotonic anti-replay verification, and a Python PoC diagnostics studio.

This repository contains the complete AI/ML pipeline, the trained models, the C99 edge-model export, the ESP32/Proteus firmware, the generated diagnostics artifacts, and the full test suite. The cloud backend and mobile client are maintained separately.

---

## Repository Structure

| Path | Purpose |
| :--- | :--- |
| [`src/`](src/) | Telemetry ingestion & physics imputation ([`ingestion.py`](src/ingestion.py)), 39 causal window features ([`features.py`](src/features.py)), physics labeling & RUL adapter ([`labeling.py`](src/labeling.py)), training/evaluation ([`train.py`](src/train.py)), and HMAC-SHA256 + anti-replay verification ([`telemetry_auth.py`](src/telemetry_auth.py)). |
| [`train_and_verify_real_model.py`](train_and_verify_real_model.py) | Trains and evaluates `HistGradientBoostingClassifier` and `HistGradientBoostingRegressor` on [`verna 2007 1600.csv`](verna%202007%201600.csv) into [`artifacts/v0_1/`](artifacts/v0_1/). |
| [`run_poc_simulation.py`](run_poc_simulation.py) | Generates [`dashboard.html`](artifacts/v0_1/reports/dashboard.html) / [`poc_simulation.html`](artifacts/v0_1/reports/poc_simulation.html) and serves `/api/predict`, `/api/ingest_signed`, and `/api/live_telemetry`. |
| [`hardware_sim_bridge.py`](hardware_sim_bridge.py) | `pyserial` HIL bridge connecting Proteus `COMPIM` / Arduino UART telemetry to the trained `.joblib` models and signed HTTP ingestion. |
| [`export_model_to_c.py`](export_model_to_c.py) | Transpiles the trained classifier (750 trees) and RUL regressor (150 trees) into string-stripped, XOR-sealed C99 ([`firmware/vireon_edge_model/`](firmware/vireon_edge_model/)). |
| [`firmware/vireon_esp32_node/`](firmware/vireon_esp32_node/) | ESP-IDF v5.x firmware with on-chip 39-feature extraction, RFC-2104 `HMAC-SHA256`, eFuse key derivation, packet signing, and Release Flash Encryption / Secure Boot v2 config (`sdkconfig.defaults.security`). |
| [`firmware/vireon_proteus_node/`](firmware/vireon_proteus_node/) | Arduino Uno (`ATmega328P`) Proteus demo firmware supporting live ADC/I2C reads and `DEMO:1`–`DEMO:5` bench fault modes. |
| [`AUDIT_REPORT.md`](AUDIT_REPORT.md) | Model & data integrity audit covering `verna 2007 1600.csv` provenance, `src/labeling.py` rule circularity, and rig instrumentation recommendations. |

---

## Quick Start

```powershell
# 1. Install Python dependencies
pip install -r requirements.txt

# 2. Run full test suite (Python + compiled C/C++ firmware/edge tests)
pytest -q

# 3. Test hardware serial bridge without physical hardware
python hardware_sim_bridge.py --simulate

# 4. Launch Visual PoC Studio & signed telemetry server
python run_poc_simulation.py --serve --port 8080

# 5. Export anti-RE sealed C99 edge model
python export_model_to_c.py
```

See [`AUDIT_REPORT.md`](AUDIT_REPORT.md) before physical rig deployment.

---

## Security note

`src/telemetry_auth.py` ships with clearly labelled local/HIL **demo** device keys. For any real deployment, disable them with `VIREON_DISABLE_DEV_KEYS=1` and supply production keys via `VIREON_DEVICE_KEYS_FILE` or `VIREON_DEVICE_KEYS_JSON`.

---

## License

MIT — see [`LICENSE`](LICENSE). Copyright (c) 2026 Shadow.
