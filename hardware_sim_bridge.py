#!/usr/bin/env python3
"""
Vireon Hardware-in-the-Loop (HIL) & Proteus Co-Simulation Bridge.

Bridges telemetry from a Proteus COMPIM virtual serial port (or physical Arduino Uno)
into the trained 12V Hyundai Verna 2007 AI models (`verna_classifier.joblib` and
`verna_rul_regressor.joblib`) and writes diagnostic verdicts/alarms back over UART.

Usage:
  1. Live Proteus COMPIM / Arduino Serial:
       python hardware_sim_bridge.py --port COM4 --baud 9600
  2. Simulated Hardware Stream (verifies all 5 fault classes without Proteus):
       python hardware_sim_bridge.py --simulate --interval 0.2
  3. Replay real Verna 2007 hardware CSV rows through the bridge:
       python hardware_sim_bridge.py --replay-csv "verna 2007 1600.csv" --limit 25
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import pandas as pd
import serial
from serial.tools import list_ports

from run_poc_simulation import RealModelPredictor
from src.telemetry_auth import (
    DEFAULT_DEV_DEVICES,
    TelemetryAuthError,
    TelemetryAuthenticator,
    VerificationResult,
    decode_device_key,
    load_device_registry,
    sign_telemetry_packet,
)

WORKSPACE_ROOT = Path(__file__).resolve().parent
DEFAULT_LOG_PATH = WORKSPACE_ROOT / "artifacts" / "v0_1" / "reports" / "hardware_sim_log.jsonl"
DEFAULT_DEVICE_ID = "verna-2007-uno-01"

SIMULATED_FAULT_SEQUENCE: List[Dict[str, Any]] = [
    {
        "scenario": "healthy_cruise",
        "v_bus": 13.66,
        "csm1": 7.71,
        "csm2": 7.39,
        "ina_i": 0.40,
        "temp_c": 49.8,
        "temp_slope": -0.02,
        "didt_peak": 5.4,
        "dropout_frac": 0.0,
        "r_median_ohm": 1.78,
    },
    {
        "scenario": "high_contact_resistance",
        "v_bus": 13.45,
        "csm1": 5.20,
        "csm2": 4.95,
        "ina_i": 0.38,
        "temp_c": 56.5,
        "temp_slope": 0.04,
        "didt_peak": 6.2,
        "dropout_frac": 0.0,
        "r_median_ohm": 2.65,
    },
    {
        "scenario": "overload",
        "v_bus": 12.75,
        "csm1": 21.50,
        "csm2": 20.80,
        "ina_i": 0.65,
        "temp_c": 82.0,
        "temp_slope": 0.32,
        "didt_peak": 12.5,
        "dropout_frac": 0.0,
        "r_median_ohm": 0.59,
    },
    {
        "scenario": "partial_short",
        "v_bus": 12.85,
        "csm1": 13.20,
        "csm2": 1.85,
        "ina_i": 0.64,
        "temp_c": 58.0,
        "temp_slope": 0.22,
        "didt_peak": 18.0,
        "dropout_frac": 0.0,
        "r_median_ohm": 0.97,
    },
    {
        "scenario": "intermittent_open",
        "v_bus": 13.66,
        "csm1": 8.91,
        "csm2": 5.17,
        "ina_i": 0.47,
        "temp_c": 47.5,
        "temp_slope": 0.18,
        "didt_peak": 85.0,
        "dropout_frac": 0.35,
        "r_median_ohm": 1.53,
    },
]


def parse_telemetry_line(
    raw_line: str,
    prev_state: Optional[Dict[str, float]] = None,
    window_s: float = 4.0,
) -> Optional[Dict[str, Any]]:
    """
    Parse a JSON or comma-separated key=value/positional telemetry line from Proteus/Arduino.

    Returns None for non-telemetry status messages (e.g. boot banners or blank lines).
    """
    line = raw_line.strip()
    if not line:
        return None

    data: Dict[str, Any] = {}
    if line.startswith("{"):
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError:
            return None
        if not isinstance(parsed, dict) or ("csm1" not in parsed and "v_bus" not in parsed):
            return None
        data = parsed
    else:
        parts = [p.strip() for p in line.split(",") if p.strip()]
        if not parts:
            return None
        if all("=" in p for p in parts):
            for part in parts:
                k, v = part.split("=", 1)
                data[k.strip()] = float(v.strip())
        else:
            # Positional CSV: v_bus,csm1,csm2,ina_i,temp_c[,temp_slope,didt_peak,dropout_frac,r_median_ohm]
            keys = [
                "v_bus",
                "csm1",
                "csm2",
                "ina_i",
                "temp_c",
                "temp_slope",
                "didt_peak",
                "dropout_frac",
                "r_median_ohm",
            ]
            try:
                for key, val in zip(keys, parts):
                    data[key] = float(val)
            except ValueError:
                return None

    v_bus = float(data.get("v_bus", 13.66))
    csm1 = float(data.get("csm1", 7.71))
    csm2 = float(data.get("csm2", csm1 * 0.96))
    ina_i = float(data.get("ina_i", 0.40))
    temp_c = float(data.get("temp_c", 48.0))
    dropout_frac = float(data.get("dropout_frac", 0.0))

    if "temp_slope" in data:
        temp_slope = float(data["temp_slope"])
    elif prev_state is not None and "temp_c" in prev_state:
        temp_slope = (temp_c - prev_state["temp_c"]) / max(window_s, 0.1)
    else:
        temp_slope = 0.0

    if "didt_peak" in data:
        didt_peak = float(data["didt_peak"])
    elif prev_state is not None and "csm1" in prev_state:
        didt_peak = abs(csm1 - prev_state["csm1"]) / max(window_s, 0.1)
    else:
        didt_peak = 5.0

    r_median = float(data.get("r_median_ohm", v_bus / max(csm1, 0.1)))

    if prev_state is not None:
        prev_state["temp_c"] = temp_c
        prev_state["csm1"] = csm1

    return {
        "v_bus": v_bus,
        "csm1": csm1,
        "csm2": csm2,
        "ina_i": ina_i,
        "temp_c": temp_c,
        "temp_slope": temp_slope,
        "didt_peak": didt_peak,
        "dropout_frac": dropout_frac,
        "r_median_ohm": r_median,
    }


def format_serial_feedback(prediction: Dict[str, Any]) -> str:
    """Format compact single-line feedback sent back to Proteus/Arduino over UART."""
    fault = prediction.get("predicted_fault", "unknown")
    hi = prediction.get("health_index", 0.0)
    rul = prediction.get("predicted_rul_s")
    rul_str = f"{rul:.1f}s" if rul is not None else "NA"
    prefix = "DIAG" if fault == "healthy" else "ALARM"
    return f"{prefix}:{fault},HI={hi:.2f},RUL={rul_str}\n"


def infer_packet(
    predictor: RealModelPredictor,
    params: Dict[str, Any],
    api_url: Optional[str] = None,
) -> Dict[str, Any]:
    """Run inference either via local RealModelPredictor or optional HTTP API."""
    if api_url:
        req = urllib.request.Request(
            api_url,
            data=json.dumps(params).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError):
            pass
    return predictor.predict(params)


def resolve_signing_key(
    device_id: str,
    device_key_hex: Optional[str] = None,
    device_keys_file: Optional[str] = None,
) -> bytes:
    """Resolve the HMAC signing key bytes from explicit CLI hex or registry."""
    if device_key_hex:
        return decode_device_key(device_key_hex)
    registry = load_device_registry(keys_file=device_keys_file)
    if device_id not in registry:
        raise TelemetryAuthError(
            f"No signing key found for device '{device_id}'. Pass --device-key-hex or configure keys."
        )
    return registry[device_id]


def build_authenticator(
    device_id: Optional[str] = None,
    device_key_hex: Optional[str] = None,
    device_keys_file: Optional[str] = None,
) -> TelemetryAuthenticator:
    """Create a TelemetryAuthenticator populated from registry and optional CLI key."""
    extra = {device_id: device_key_hex} if (device_id and device_key_hex) else None
    registry = load_device_registry(keys_file=device_keys_file, extra_keys=extra)
    return TelemetryAuthenticator(registry=registry)


def verify_signed_raw_packet(
    raw_line: str,
    authenticator: TelemetryAuthenticator,
) -> VerificationResult:
    """Parse an incoming JSON telemetry line and verify HMAC-SHA256 + monotonic seq."""
    try:
        parsed = json.loads(raw_line)
    except json.JSONDecodeError:
        return VerificationResult(
            accepted=False,
            status_code=400,
            error="invalid_json",
            reason="Incoming packet must be valid JSON to verify HMAC",
        )
    return authenticator.verify_packet(parsed, check_replay=True)


def build_signed_ingest_payload(
    device_id: str,
    seq: int,
    params: Dict[str, Any],
    prediction: Dict[str, Any],
    signing_key: bytes,
    scenario: Optional[str] = None,
) -> Dict[str, Any]:
    """Sign an inference output packet for POST /api/ingest_signed."""
    extra_fields: Dict[str, Any] = dict(params)
    for k in ("confidence", "severity", "probabilities", "explanation", "timestamp"):
        if k in prediction:
            extra_fields[k] = prediction[k]
    if scenario is not None:
        extra_fields["scenario"] = scenario

    return sign_telemetry_packet(
        device_id=device_id,
        seq=seq,
        fault_code=str(prediction.get("predicted_fault", "unknown")),
        health_index=float(prediction.get("health_index", 0.0)),
        predicted_rul_s=prediction.get("predicted_rul_s"),
        key=signing_key,
        extra_fields=extra_fields,
    )


def post_signed_telemetry(
    ingest_url: str,
    signed_payload: Dict[str, Any],
    timeout_s: float = 3.0,
) -> Dict[str, Any]:
    """POST a signed telemetry frame to /api/ingest_signed and return status + body."""
    req = urllib.request.Request(
        ingest_url,
        data=json.dumps(signed_payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            return {"http_status": resp.status, **body}
    except urllib.error.HTTPError as exc:
        raw_err = exc.read().decode("utf-8", errors="replace")
        try:
            err_body = json.loads(raw_err)
        except json.JSONDecodeError:
            err_body = {"error": raw_err}
        return {"http_status": exc.code, "status": "rejected", "verified": False, **err_body}
    except (urllib.error.URLError, TimeoutError) as exc:
        return {"http_status": 0, "status": "unreachable", "verified": False, "error": str(exc)}


def iter_csv_packets(csv_path: Path, limit: Optional[int] = None) -> Iterable[Dict[str, Any]]:
    """Yield hardware telemetry packets from `verna 2007 1600.csv`."""
    df = pd.read_csv(csv_path, nrows=limit)
    for _, row in df.iterrows():
        r_med = float(row.get("R median ohm", 1.78))
        v_mean = float(row.get("v mean", 13.66))
        if pd.isna(v_mean) or r_med >= 900.0:
            v_mean = 13.66
            r_med = 1.78
        csm1 = float(row.get("csm1 mean A", 7.71)) if not pd.isna(row.get("csm1 mean A")) else 7.71
        csm2 = float(row.get("csm2 mean A", 7.39)) if not pd.isna(row.get("csm2 mean A")) else 7.39
        ina_ma = float(row.get("ina i mean mA", 400.0)) if not pd.isna(row.get("ina i mean mA")) else 400.0
        temp_c = float(row.get("temp mean C", 48.0)) if not pd.isna(row.get("temp mean C")) else 48.0
        temp_slope = float(row.get("temp slope C per s", 0.0)) if not pd.isna(row.get("temp slope C per s")) else 0.0
        didt_peak = float(row.get("didt peak", 5.0)) if not pd.isna(row.get("didt peak")) else 5.0
        dropout_frac = float(row.get("dropout frac", 0.0)) if not pd.isna(row.get("dropout frac")) else 0.0
        yield {
            "sample_id": str(row.get("sample id", "")),
            "v_bus": v_mean,
            "csm1": csm1,
            "csm2": csm2,
            "ina_i": ina_ma / 1000.0,
            "temp_c": temp_c,
            "temp_slope": temp_slope,
            "didt_peak": didt_peak,
            "dropout_frac": dropout_frac,
            "r_median_ohm": r_med,
        }


def run_serial_bridge(
    port: str,
    baud: int,
    predictor: RealModelPredictor,
    log_path: Path,
    api_url: Optional[str] = None,
    max_packets: Optional[int] = None,
    verify_hmac: bool = False,
    authenticator: Optional[TelemetryAuthenticator] = None,
    ingest_url: Optional[str] = None,
    device_id: str = DEFAULT_DEVICE_ID,
    device_key_hex: Optional[str] = None,
    device_keys_file: Optional[str] = None,
    start_seq: int = 1,
) -> List[Dict[str, Any]]:
    """Listen on a live Proteus COMPIM / Arduino serial port and classify incoming telemetry."""
    prev_state: Dict[str, float] = {}
    results: List[Dict[str, Any]] = []
    log_path.parent.mkdir(parents=True, exist_ok=True)
    auth = authenticator or (
        build_authenticator(device_id, device_key_hex, device_keys_file) if verify_hmac else None
    )
    signing_key = (
        resolve_signing_key(device_id, device_key_hex, device_keys_file) if ingest_url else None
    )
    seq = start_seq

    print(f"[BRIDGE] Opening serial port {port} @ {baud} baud (model={predictor.classifier is not None})...")
    with serial.Serial(port, baudrate=baud, timeout=1.0) as ser, open(log_path, "a", encoding="utf-8") as log_f:
        count = 0
        while max_packets is None or count < max_packets:
            raw_bytes = ser.readline()
            if not raw_bytes:
                continue
            raw_line = raw_bytes.decode("utf-8", errors="replace").strip()
            params = parse_telemetry_line(raw_line, prev_state=prev_state)
            if params is None:
                print(f"[MCU] {raw_line}")
                continue

            if verify_hmac and auth is not None:
                auth_res = verify_signed_raw_packet(raw_line, auth)
                if not auth_res.accepted:
                    print(
                        f"[AUTH-REJECT] status={auth_res.status_code} "
                        f"error={auth_res.error} reason={auth_res.reason}"
                    )
                    ser.write(b"ALARM:auth_failed,HI=0.00,RUL=NA\n")
                    continue

            pred = infer_packet(predictor, params, api_url=api_url)
            feedback = format_serial_feedback(pred)
            ser.write(feedback.encode("ascii"))

            record: Dict[str, Any] = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "input": params,
                "prediction": pred,
            }
            if verify_hmac:
                record["incoming_verified"] = True

            if ingest_url and signing_key is not None:
                signed_payload = build_signed_ingest_payload(
                    device_id=device_id,
                    seq=seq,
                    params=params,
                    prediction=pred,
                    signing_key=signing_key,
                )
                ingest_resp = post_signed_telemetry(ingest_url, signed_payload)
                record["signed_packet"] = signed_payload
                record["ingest_response"] = ingest_resp
                seq += 1

            log_f.write(json.dumps(record) + "\n")
            log_f.flush()
            results.append(record)
            count += 1
            print(
                f"[{count:04d}] V={params['v_bus']:.2f}V I1={params['csm1']:.2f}A I2={params['csm2']:.2f}A "
                f"T={params['temp_c']:.1f}C -> {pred['predicted_fault']} "
                f"(conf={pred['confidence']:.3f}, HI={pred['health_index']:.2f}, RUL={pred['predicted_rul_s']})"
            )
    return results


def run_simulated_packets(
    packets: Iterable[Dict[str, Any]],
    predictor: RealModelPredictor,
    log_path: Path,
    interval_s: float = 0.25,
    api_url: Optional[str] = None,
    verify_hmac: bool = False,
    authenticator: Optional[TelemetryAuthenticator] = None,
    ingest_url: Optional[str] = None,
    device_id: str = DEFAULT_DEVICE_ID,
    device_key_hex: Optional[str] = None,
    device_keys_file: Optional[str] = None,
    start_seq: int = 1,
) -> List[Dict[str, Any]]:
    """Run simulated or replayed telemetry packets through the exact parser and AI predictor."""
    prev_state: Dict[str, float] = {}
    results: List[Dict[str, Any]] = []
    log_path.parent.mkdir(parents=True, exist_ok=True)
    auth = authenticator or (
        build_authenticator(device_id, device_key_hex, device_keys_file) if verify_hmac else None
    )
    signing_key = (
        resolve_signing_key(device_id, device_key_hex, device_keys_file) if ingest_url else None
    )
    seq = start_seq

    with open(log_path, "w", encoding="utf-8") as log_f:
        for idx, pkt in enumerate(packets, start=1):
            raw_line = json.dumps(pkt)
            if verify_hmac and auth is not None:
                auth_res = verify_signed_raw_packet(raw_line, auth)
                if not auth_res.accepted:
                    print(
                        f"[{idx:03d}] [AUTH-REJECT] status={auth_res.status_code} "
                        f"error={auth_res.error} reason={auth_res.reason}"
                    )
                    continue

            params = parse_telemetry_line(raw_line, prev_state=prev_state)
            assert params is not None
            pred = infer_packet(predictor, params, api_url=api_url)
            feedback = format_serial_feedback(pred).strip()
            scenario_name = pkt.get("scenario") or pkt.get("sample_id") or f"step_{idx}"
            record: Dict[str, Any] = {
                "step": idx,
                "scenario": scenario_name,
                "input": params,
                "prediction": pred,
                "uart_feedback": feedback,
            }
            if verify_hmac:
                record["incoming_verified"] = True

            ingest_suffix = ""
            if ingest_url and signing_key is not None:
                signed_payload = build_signed_ingest_payload(
                    device_id=device_id,
                    seq=seq,
                    params=params,
                    prediction=pred,
                    signing_key=signing_key,
                    scenario=str(scenario_name),
                )
                ingest_resp = post_signed_telemetry(ingest_url, signed_payload)
                record["signed_packet"] = signed_payload
                record["ingest_response"] = ingest_resp
                ingest_suffix = (
                    f" | SIGNED seq={seq} -> {ingest_resp.get('status')}"
                    f"(verified={ingest_resp.get('verified')})"
                )
                seq += 1

            log_f.write(json.dumps(record) + "\n")
            results.append(record)
            print(
                f"[{idx:03d}] {str(record['scenario']):24s} | "
                f"V={params['v_bus']:5.2f}V I1={params['csm1']:5.2f}A I2={params['csm2']:5.2f}A "
                f"T={params['temp_c']:5.1f}C -> {pred['predicted_fault']:24s} "
                f"conf={pred['confidence']:.3f} HI={pred['health_index']:.2f} RUL={pred['predicted_rul_s']} | UART<- {feedback}"
                f"{ingest_suffix}"
            )
            if interval_s > 0:
                time.sleep(interval_s)
    return results


def list_available_ports() -> None:
    """Print available COM / serial ports on the system."""
    ports = list(list_ports.comports())
    if not ports:
        print("No COM/serial ports detected.")
        return
    print("Available serial ports:")
    for p in ports:
        print(f"  - {p.device}: {p.description} ({p.hwid})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Vireon Proteus / Hardware Serial-to-AI Bridge")
    parser.add_argument("--port", type=str, help="Serial COM port (e.g. COM4 paired with Proteus COMPIM COM3)")
    parser.add_argument("--baud", type=int, default=9600, help="Serial baud rate (default: 9600)")
    parser.add_argument("--list-ports", action="store_true", help="List available serial ports and exit")
    parser.add_argument("--simulate", action="store_true", help="Run 5-class simulated hardware stream test")
    parser.add_argument("--replay-csv", type=str, help="Replay rows from a hardware CSV file (e.g. verna 2007 1600.csv)")
    parser.add_argument("--limit", type=int, default=20, help="Max rows to replay in --replay-csv mode")
    parser.add_argument("--interval", type=float, default=0.1, help="Delay in seconds between simulated packets")
    parser.add_argument("--api-url", type=str, default=None, help="Optional REST API URL (e.g. http://127.0.0.1:8080/api/predict)")
    parser.add_argument(
        "--ingest-url",
        type=str,
        default=None,
        help="Optional signed telemetry ingest URL (e.g. http://127.0.0.1:8080/api/ingest_signed)",
    )
    parser.add_argument(
        "--verify-hmac",
        action="store_true",
        help="Verify incoming hardware packet HMAC-SHA256 & monotonic sequence before inference",
    )
    parser.add_argument(
        "--device-id",
        type=str,
        default=DEFAULT_DEVICE_ID,
        help=f"Device ID used when signing outgoing packets (default: {DEFAULT_DEVICE_ID})",
    )
    parser.add_argument(
        "--device-key-hex",
        type=str,
        default=None,
        help="Optional hex HMAC secret override for --device-id (defaults to telemetry_auth registry)",
    )
    parser.add_argument(
        "--device-keys-file",
        type=str,
        default=None,
        help="Optional JSON file mapping device_id -> hex key",
    )
    parser.add_argument(
        "--start-seq",
        type=int,
        default=1,
        help="Initial monotonic sequence number for outgoing signed packets (default: 1)",
    )
    parser.add_argument("--log-path", type=str, default=str(DEFAULT_LOG_PATH), help="JSONL output log path")
    args = parser.parse_args()

    if args.list_ports:
        list_available_ports()
        return

    predictor = RealModelPredictor()
    if predictor.classifier is None:
        raise RuntimeError("Trained classifier model not found in artifacts/v0_1/!")

    log_path = Path(args.log_path)

    if args.simulate:
        run_simulated_packets(
            SIMULATED_FAULT_SEQUENCE,
            predictor=predictor,
            log_path=log_path,
            interval_s=args.interval,
            api_url=args.api_url,
            verify_hmac=args.verify_hmac,
            ingest_url=args.ingest_url,
            device_id=args.device_id,
            device_key_hex=args.device_key_hex,
            device_keys_file=args.device_keys_file,
            start_seq=args.start_seq,
        )
    elif args.replay_csv:
        csv_p = Path(args.replay_csv)
        if not csv_p.exists():
            raise FileNotFoundError(f"CSV not found: {csv_p}")
        run_simulated_packets(
            iter_csv_packets(csv_p, limit=args.limit),
            predictor=predictor,
            log_path=log_path,
            interval_s=args.interval,
            api_url=args.api_url,
            verify_hmac=args.verify_hmac,
            ingest_url=args.ingest_url,
            device_id=args.device_id,
            device_key_hex=args.device_key_hex,
            device_keys_file=args.device_keys_file,
            start_seq=args.start_seq,
        )
    elif args.port:
        run_serial_bridge(
            port=args.port,
            baud=args.baud,
            predictor=predictor,
            log_path=log_path,
            api_url=args.api_url,
            verify_hmac=args.verify_hmac,
            ingest_url=args.ingest_url,
            device_id=args.device_id,
            device_key_hex=args.device_key_hex,
            device_keys_file=args.device_keys_file,
            start_seq=args.start_seq,
        )
    else:
        parser.print_help()
        print("\nTip: Run `python hardware_sim_bridge.py --simulate` to test end-to-end without hardware.")


if __name__ == "__main__":
    main()
