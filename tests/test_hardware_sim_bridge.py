"""Tests for the Vireon Proteus / Hardware Serial-to-AI Bridge."""

from __future__ import annotations

import json
from pathlib import Path

from hardware_sim_bridge import (
    SIMULATED_FAULT_SEQUENCE,
    format_serial_feedback,
    parse_telemetry_line,
    run_simulated_packets,
)
from run_poc_simulation import RealModelPredictor


def test_parse_telemetry_formats():
    prev = {}
    p1 = parse_telemetry_line('{"v_bus":13.66,"csm1":7.71,"csm2":7.39,"ina_i":0.40,"temp_c":49.8}', prev_state=prev)
    assert p1 is not None
    assert p1["v_bus"] == 13.66
    assert p1["csm1"] == 7.71
    assert p1["temp_slope"] == 0.0

    # Boot message should be ignored
    assert parse_telemetry_line('{"status":"boot"}') is None

    # CSV positional format should derive temp_slope from prev_state
    p2 = parse_telemetry_line("13.20,12.0,11.5,0.5,53.8", prev_state=prev, window_s=4.0)
    assert p2 is not None
    assert abs(p2["temp_slope"] - 1.0) < 1e-6

    # Key=value format
    p3 = parse_telemetry_line("v_bus=12.8,csm1=14.0,csm2=2.0,ina_i=0.6,temp_c=58.0")
    assert p3 is not None
    assert p3["csm2"] == 2.0


def test_real_model_inference_all_five_regimes(tmp_path: Path):
    predictor = RealModelPredictor()
    assert predictor.classifier is not None, "Trained classifier artifact must exist"
    assert predictor.regressor is not None, "Trained RUL regressor artifact must exist"

    log_path = tmp_path / "hw_sim.jsonl"
    results = run_simulated_packets(
        SIMULATED_FAULT_SEQUENCE,
        predictor=predictor,
        log_path=log_path,
        interval_s=0.0,
    )
    assert len(results) == 5
    predicted = [r["prediction"]["predicted_fault"] for r in results]
    assert predicted == [
        "healthy",
        "high_contact_resistance",
        "overload",
        "partial_short",
        "intermittent_open",
    ]
    assert results[0]["uart_feedback"].startswith("DIAG:healthy,")
    assert results[2]["uart_feedback"].startswith("ALARM:overload,")
    assert log_path.exists()
    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 5
    first = json.loads(lines[0])
    assert first["prediction"]["source"] == "verna_classifier.joblib"


def test_format_serial_feedback():
    msg_ok = format_serial_feedback({"predicted_fault": "healthy", "health_index": 0.99, "predicted_rul_s": None})
    assert msg_ok == "DIAG:healthy,HI=0.99,RUL=NA\n"
    msg_bad = format_serial_feedback({"predicted_fault": "partial_short", "health_index": 0.12, "predicted_rul_s": 42.3})
    assert msg_bad == "ALARM:partial_short,HI=0.12,RUL=42.3s\n"
