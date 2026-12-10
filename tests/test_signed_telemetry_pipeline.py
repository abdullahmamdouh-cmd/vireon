"""Tests for the Vireon signed telemetry pipeline (HMAC-SHA256, anti-replay, HTTP API, bridge)."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Tuple

import pytest

from hardware_sim_bridge import SIMULATED_FAULT_SEQUENCE, run_simulated_packets
from run_poc_simulation import (
    RealModelPredictor,
    SignedTelemetryStore,
    VireonHttpHandler,
)
from src.telemetry_auth import (
    DEFAULT_DEV_DEVICES,
    DeviceReplayTracker,
    ReplaySequenceError,
    TelemetryAuthenticator,
    compute_hmac_sha256,
    format_canonical_message,
    load_device_registry,
    sign_telemetry_packet,
    verify_hmac_sha256,
)


def _http_json(
    url: str,
    method: str = "GET",
    payload: Any = None,
    raw_bytes: bytes | None = None,
) -> Tuple[int, Dict[str, Any]]:
    data = raw_bytes
    if data is None and payload is not None:
        data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method=method,
    )
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = json.loads(exc.read().decode("utf-8"))
        return exc.code, body


@pytest.fixture()
def live_signed_server(tmp_path: Path):
    """Spin up an isolated ThreadingHTTPServer using VireonHttpHandler."""
    log_path = tmp_path / "signed_telemetry_log.jsonl"
    store = SignedTelemetryStore(
        authenticator=TelemetryAuthenticator(registry=load_device_registry()),
        log_path=log_path,
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), VireonHttpHandler)
    server.telemetry_state = store  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    base_url = f"http://{host}:{port}"
    try:
        yield base_url, log_path, store
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_canonical_format_and_hmac_roundtrip():
    device_id = "verna-2007-uno-01"
    key_hex = DEFAULT_DEV_DEVICES[device_id]

    canonical_with_rul = format_canonical_message(device_id, 7, "overload", 0.12345, 38.5)
    assert canonical_with_rul == "verna-2007-uno-01|7|overload|0.1235|38.50"

    canonical_none_rul = format_canonical_message(device_id, 8, "healthy", 0.99, None)
    assert canonical_none_rul == "verna-2007-uno-01|8|healthy|0.9900|-1.00"

    sig = compute_hmac_sha256(key_hex, canonical_none_rul)
    assert len(sig) == 64
    assert verify_hmac_sha256(key_hex, canonical_none_rul, sig) is True

    pkt = sign_telemetry_packet(
        device_id=device_id,
        seq=1,
        fault_code="healthy",
        health_index=0.985,
        predicted_rul_s=None,
    )
    auth = TelemetryAuthenticator()
    res = auth.verify_packet(pkt)
    assert res.accepted is True
    assert res.status_code == 200
    assert res.canonical_message == "verna-2007-uno-01|1|healthy|0.9850|-1.00"


def test_tampered_payload_and_wrong_key_rejected_without_advancing_seq():
    auth = TelemetryAuthenticator()
    pkt = sign_telemetry_packet(
        device_id="verna-2007-uno-01",
        seq=50,
        fault_code="healthy",
        health_index=0.96,
        predicted_rul_s=None,
    )

    # Tamper each canonical field -> 401
    for field, tampered_val in [
        ("fault_code", "overload"),
        ("health_index", 0.10),
        ("predicted_rul_s", 12.0),
        ("seq", 999),
    ]:
        bad = dict(pkt)
        bad[field] = tampered_val
        res = auth.verify_packet(bad)
        assert res.accepted is False
        assert res.status_code == 401
        assert res.error == "invalid_signature"

    # Security invariant: tampered seq=999 must NOT have polluted last_seq!
    assert auth.replay_tracker.get_last_seq("verna-2007-uno-01") is None

    # Wrong key -> 401
    wrong_key_pkt = sign_telemetry_packet(
        device_id="verna-2007-uno-01",
        seq=1,
        fault_code="healthy",
        health_index=0.96,
        key="ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
    )
    res_wrong = auth.verify_packet(wrong_key_pkt)
    assert res_wrong.accepted is False
    assert res_wrong.status_code == 401

    # Unknown device -> 401
    unknown_pkt = sign_telemetry_packet(
        device_id="unregistered-node-99",
        seq=1,
        fault_code="healthy",
        health_index=0.96,
        key="0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
    )
    res_unknown = auth.verify_packet(unknown_pkt)
    assert res_unknown.accepted is False
    assert res_unknown.status_code == 401
    assert res_unknown.error == "unknown_device"


def test_replay_tracker_monotonic_enforcement():
    tracker = DeviceReplayTracker()
    ok, prev, _ = tracker.check_and_advance("dev-a", 1)
    assert ok is True
    assert prev is None

    # Duplicate seq == last_seq rejected
    ok_dup, prev_dup, msg_dup = tracker.check_and_advance("dev-a", 1)
    assert ok_dup is False
    assert prev_dup == 1
    assert "Replay" in msg_dup

    # Stale seq < last_seq rejected
    with pytest.raises(ReplaySequenceError):
        tracker.assert_monotonic("dev-a", 0)

    # Higher seq accepted
    assert tracker.assert_monotonic("dev-a", 5) == 1
    assert tracker.get_last_seq("dev-a") == 5


def test_registry_env_and_json_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg_path = tmp_path / "device_keys.json"
    custom_key = "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789"
    cfg_path.write_text(json.dumps({"bench-custom-01": custom_key}), encoding="utf-8")

    monkeypatch.setenv("VIREON_DISABLE_DEV_KEYS", "1")
    monkeypatch.setenv("VIREON_DEVICE_KEYS_FILE", str(cfg_path))
    reg = load_device_registry()
    assert "bench-custom-01" in reg
    assert "verna-2007-uno-01" not in reg


def test_http_ingest_signed_and_live_telemetry_roundtrip(live_signed_server):
    base_url, log_path, _ = live_signed_server
    ingest_url = f"{base_url}/api/ingest_signed"
    live_url = f"{base_url}/api/live_telemetry"

    # 1. Valid packet (seq=1, predicted_rul_s=None)
    pkt1 = sign_telemetry_packet(
        device_id="verna-2007-uno-01",
        seq=1,
        fault_code="healthy",
        health_index=0.98,
        predicted_rul_s=None,
        extra_fields={"v_bus": 13.66, "csm1": 7.71, "csm2": 7.39, "temp_c": 49.8},
    )
    status1, body1 = _http_json(ingest_url, method="POST", payload=pkt1)
    assert status1 == 200
    assert body1["status"] == "accepted"
    assert body1["verified"] is True
    assert body1["seq"] == 1

    # 2. Missing signature -> 401
    no_sig = dict(pkt1, seq=2)
    no_sig.pop("hmac")
    status_nosig, body_nosig = _http_json(ingest_url, method="POST", payload=no_sig)
    assert status_nosig == 401
    assert body_nosig["verified"] is False

    # 3. Tampered payload -> 401
    tampered = dict(pkt1, fault_code="partial_short")
    status_tamper, body_tamper = _http_json(ingest_url, method="POST", payload=tampered)
    assert status_tamper == 401
    assert body_tamper["verified"] is False

    # 4. Unknown device -> 401
    unknown = sign_telemetry_packet(
        device_id="rogue-ecu-99",
        seq=2,
        fault_code="overload",
        health_index=0.10,
        key="1111111111111111111111111111111111111111111111111111111111111111",
    )
    status_unk, _ = _http_json(ingest_url, method="POST", payload=unknown)
    assert status_unk == 401

    # 5. Replay attack (seq=1 repeated) -> 409
    status_replay, body_replay = _http_json(ingest_url, method="POST", payload=pkt1)
    assert status_replay == 409
    assert body_replay["error"] == "replay_detected"

    # 6. Malformed JSON -> 400
    status_badjson, _ = _http_json(ingest_url, method="POST", raw_bytes=b"{not-json")
    assert status_badjson == 400

    # 7. Second valid packet (seq=2, predicted_rul_s=38.45)
    pkt2 = sign_telemetry_packet(
        device_id="verna-2007-uno-01",
        seq=2,
        fault_code="overload",
        health_index=0.12,
        predicted_rul_s=38.45,
        extra_fields={"v_bus": 12.75, "csm1": 21.5, "csm2": 20.8, "temp_c": 82.0},
    )
    status2, body2 = _http_json(ingest_url, method="POST", payload=pkt2)
    assert status2 == 200
    assert body2["verified"] is True

    # 8. Stale sequence (seq=1 again after seq=2 accepted) -> 409
    status_stale, _ = _http_json(ingest_url, method="POST", payload=pkt1)
    assert status_stale == 409

    # 9. GET /api/live_telemetry returns verified packets in order
    status_live, live_data = _http_json(live_url, method="GET")
    assert status_live == 200
    assert live_data["status"] == "ok"
    assert live_data["verified_only"] is True
    assert live_data["count"] == 2
    assert [r["seq"] for r in live_data["records"]] == [1, 2]
    assert live_data["latest"]["fault_code"] == "overload"
    assert live_data["latest"]["verified"] is True

    # 10. JSONL audit log persisted exactly 2 verified records
    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[1])["seq"] == 2


def test_hardware_bridge_signed_end_to_end_and_incoming_verify(live_signed_server, tmp_path: Path):
    base_url, log_path, _ = live_signed_server
    predictor = RealModelPredictor()
    assert predictor.classifier is not None

    # A. Outgoing signed simulation from hardware_sim_bridge -> /api/ingest_signed
    bridge_log = tmp_path / "bridge_out.jsonl"
    results = run_simulated_packets(
        SIMULATED_FAULT_SEQUENCE,
        predictor=predictor,
        log_path=bridge_log,
        interval_s=0.0,
        ingest_url=f"{base_url}/api/ingest_signed",
        device_id="verna-2007-hil-sim",
        start_seq=10,
    )
    assert len(results) == 5
    for idx, rec in enumerate(results, start=10):
        assert rec["ingest_response"]["http_status"] == 200
        assert rec["ingest_response"]["verified"] is True
        assert rec["signed_packet"]["seq"] == idx

    _, live_data = _http_json(f"{base_url}/api/live_telemetry?device_id=verna-2007-hil-sim")
    assert live_data["count"] == 5
    assert [r["fault_code"] for r in live_data["records"]] == [
        "healthy",
        "high_contact_resistance",
        "overload",
        "partial_short",
        "intermittent_open",
    ]
    assert len(log_path.read_text(encoding="utf-8").strip().splitlines()) == 5

    # B. Incoming hardware packet HMAC verification (--verify-hmac)
    good_pkt = sign_telemetry_packet(
        device_id="verna-2007-uno-01",
        seq=1,
        fault_code="healthy",
        health_index=0.95,
        predicted_rul_s=None,
        extra_fields=SIMULATED_FAULT_SEQUENCE[0],
    )
    tampered_pkt = dict(good_pkt, seq=2, health_index=0.01)  # invalid HMAC
    replay_pkt = dict(good_pkt)  # seq=1 replay

    verify_log = tmp_path / "bridge_verify.jsonl"
    verified_results = run_simulated_packets(
        [good_pkt, tampered_pkt, replay_pkt],
        predictor=predictor,
        log_path=verify_log,
        interval_s=0.0,
        verify_hmac=True,
    )
    assert len(verified_results) == 1
    assert verified_results[0]["incoming_verified"] is True


def test_esp32_c_signed_packet_to_http_ingest(tmp_path: Path):
    """Verify exact JSON packet emitted by compiled C vw_build_signed_packet() passes /api/ingest_signed."""
    import hashlib
    import hmac
    import shutil
    import subprocess
    import threading
    from http.server import ThreadingHTTPServer
    from run_poc_simulation import SignedTelemetryStore, VireonHttpHandler
    from src.telemetry_auth import TelemetryAuthenticator

    gcc = shutil.which("gcc")
    if gcc is None:
        pytest.skip("gcc not available on PATH")

    esp_dir = Path(__file__).resolve().parent.parent / "firmware" / "vireon_esp32_node"
    root_secret = bytes.fromhex("0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef")
    # The ESP32 node uses vw_derive_telemetry_key() from eFuse root secret;
    # register that exact derived subkey in the server's device registry for vireon-dev-01.
    derived_tkey = hmac.new(root_secret, b"vireon-telemetry-v1", hashlib.sha256).hexdigest()

    # Build a small C binary emitting two packets: fault_code=0 (healthy, RUL=-1) & fault_code=4 (partial_short)
    harness_c = tmp_path / "emit_pkt.c"
    harness_c.write_text(
        """
#include <stdio.h>
#include "vireon_security.h"
int main(void) {
    uint8_t root_key[32] = {
        0x01,0x23,0x45,0x67,0x89,0xab,0xcd,0xef,0x01,0x23,0x45,0x67,0x89,0xab,0xcd,0xef,
        0x01,0x23,0x45,0x67,0x89,0xab,0xcd,0xef,0x01,0x23,0x45,0x67,0x89,0xab,0xcd,0xef
    };
    uint8_t tkey[32];
    vw_security_set_test_root_key(root_key);
    if (vw_derive_telemetry_key(tkey) != 0) return 1;

    VwPrediction p0 = {0, 0.9990f, 0.9990f, -1.0f, {0.999f, 0, 0, 0, 0}};
    VwPrediction p4 = {4, 0.9995f, 0.0005f, 16.01f, {0, 0, 0, 0, 0.9995f}};
    char json_buf[256];
    if (vw_build_signed_packet("vireon-dev-01", 100, &p0, tkey, json_buf, sizeof(json_buf)) <= 0) return 2;
    printf("%s\\n", json_buf);
    if (vw_build_signed_packet("vireon-dev-01", 101, &p4, tkey, json_buf, sizeof(json_buf)) <= 0) return 3;
    printf("%s\\n", json_buf);
    return 0;
}
""",
        encoding="utf-8",
    )
    exe = tmp_path / "emit_pkt.exe"
    subprocess.run(
        [
            gcc,
            "-std=c99",
            "-O2",
            f"-I{esp_dir}",
            f"-I{esp_dir.parent / 'vireon_edge_model'}",
            str(esp_dir / "vireon_security.c"),
            str(harness_c),
            "-o",
            str(exe),
            "-lm",
        ],
        check=True,
    )
    out = subprocess.run([str(exe)], text=True, capture_output=True, check=True)
    c_packets = [json.loads(line) for line in out.stdout.strip().splitlines() if line.strip()]
    assert len(c_packets) == 2

    auth = TelemetryAuthenticator(registry={"vireon-dev-01": derived_tkey})
    store = SignedTelemetryStore(authenticator=auth, log_path=tmp_path / "esp32_signed.jsonl")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), VireonHttpHandler)
    srv.telemetry_state = store
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        esp_url = f"http://127.0.0.1:{srv.server_address[1]}"
        st0, b0 = _http_json(f"{esp_url}/api/ingest_signed", method="POST", payload=c_packets[0])
        assert st0 == 200 and b0["verified"] is True
        assert b0["fault_code"] == "healthy"
        assert b0["predicted_rul_s"] is None

        st4, b4 = _http_json(f"{esp_url}/api/ingest_signed", method="POST", payload=c_packets[1])
        assert st4 == 200 and b4["verified"] is True
        assert b4["fault_code"] == "partial_short"
        assert b4["predicted_rul_s"] == 16.01

        _, live = _http_json(f"{esp_url}/api/live_telemetry?device_id=vireon-dev-01", method="GET")
        assert live["count"] == 2
        assert live["latest"]["predicted_fault"] == "partial_short"
    finally:
        srv.shutdown()
        srv.server_close()
