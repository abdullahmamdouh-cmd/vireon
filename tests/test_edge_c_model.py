"""Tests for the anti-RE C99 embedded model exporter and compiled inference parity."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from export_model_to_c import export_models_to_c
from hardware_sim_bridge import SIMULATED_FAULT_SEQUENCE
from run_poc_simulation import RealModelPredictor


def test_c_model_export_compile_parity_and_anti_re(tmp_path: Path):
    gcc = shutil.which("gcc")
    if gcc is None:
        pytest.skip("gcc not available on PATH")

    test_key = bytes(range(32))
    out_dir = tmp_path / "edge_model"
    info = export_models_to_c(out_dir=out_dir, sealed=True, seal_key=test_key)
    assert info["clf_trees"] == 750
    assert info["reg_trees"] == 150
    assert info["node_table_bytes"] == (36724 + 9150) * 8

    # Build a small C test runner that evaluates feature vectors from stdin
    runner_c = out_dir / "runner.c"
    runner_c.write_text(
        """
#include <stdio.h>
#include <stdlib.h>
#include "vireon_model.h"

static int hexval(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    uint8_t key[32];
    for (int i = 0; i < 32; ++i) {
        key[i] = (uint8_t)((hexval(argv[1][i*2]) << 4) | hexval(argv[1][i*2 + 1]));
    }
    float feats[VW_NUM_FEATURES];
    while (1) {
        for (int i = 0; i < VW_NUM_FEATURES; ++i) {
            if (scanf("%f", &feats[i]) != 1) return 0;
        }
        VwPrediction pred;
        vw_predict(feats, key, &pred);
        printf("%u %.6f %.6f %.4f", pred.fault_code, pred.confidence, pred.health_index, pred.predicted_rul_s);
        for (int k = 0; k < VW_NUM_CLASSES; ++k) {
            printf(" %.6f", pred.probabilities[k]);
        }
        printf("\\n");
    }
    return 0;
}
""",
        encoding="utf-8",
    )

    exe_path = out_dir / "runner.exe"
    obj_path = out_dir / "vireon_model.o"
    subprocess.run(
        [gcc, "-O2", "-Wall", "-Wextra", "-c", str(out_dir / "vireon_model.c"), "-o", str(obj_path)],
        check=True,
    )
    subprocess.run(
        [gcc, "-O2", "-Wall", "-Wextra", str(obj_path), str(runner_c), "-o", str(exe_path), "-lm"],
        check=True,
    )

    # Anti-RE check: compiled object file must contain ZERO plaintext class or feature names
    obj_bytes = obj_path.read_bytes()
    for forbidden in [
        b"high_contact_resistance",
        b"intermittent_open",
        b"partial_short",
        b"r_circuit_mean",
        b"dropout_frac_max",
    ]:
        assert forbidden not in obj_bytes, f"Plaintext symbol leaked in compiled object: {forbidden!r}"

    # Verify parity with Python RealModelPredictor across all 5 fault scenarios
    predictor = RealModelPredictor()
    classes = list(predictor.classes)

    stdin_lines = []
    py_preds = []
    for pkt in SIMULATED_FAULT_SEQUENCE:
        X = predictor.build_feature_vector(pkt)
        py_preds.append(predictor.predict(pkt))
        stdin_lines.append(" ".join(f"{float(v):.8g}" for v in X[0]))

    proc = subprocess.run(
        [str(exe_path), test_key.hex()],
        input="\n".join(stdin_lines) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    out_lines = [ln.strip() for ln in proc.stdout.strip().splitlines() if ln.strip()]
    assert len(out_lines) == len(SIMULATED_FAULT_SEQUENCE)

    for line, py_res in zip(out_lines, py_preds):
        parts = line.split()
        c_cls = classes[int(parts[0])]
        c_conf = float(parts[1])
        c_hi = float(parts[2])
        c_rul = float(parts[3])
        c_probs = [float(p) for p in parts[4:]]

        assert c_cls == py_res["predicted_fault"], f"Mismatch: C={c_cls} vs Py={py_res['predicted_fault']}"
        assert abs(c_conf - py_res["confidence"]) < 1e-3
        assert abs(c_hi - py_res["health_index"]) < 1e-3
        if py_res["predicted_rul_s"] is None:
            assert c_rul < 0.0
        else:
            assert abs(c_rul - py_res["predicted_rul_s"]) < 0.05
        for k, cls_name in enumerate(classes):
            assert abs(c_probs[k] - py_res["probabilities"][cls_name]) < 1e-3

    # Wrong-key check: an attacker cloning Flash without the eFuse key gets broken output
    wrong_key = bytes([0xFF] * 32)
    bad_proc = subprocess.run(
        [str(exe_path), wrong_key.hex()],
        input="\n".join(stdin_lines) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    bad_lines = [ln.strip().split() for ln in bad_proc.stdout.strip().splitlines() if ln.strip()]
    assert len(bad_lines) == len(SIMULATED_FAULT_SEQUENCE)
    bad_codes = [int(cols[0]) for cols in bad_lines]
    bad_confs = [float(cols[1]) for cols in bad_lines]
    good_codes = [int(ln.split()[0]) for ln in out_lines]
    assert bad_codes != good_codes or any((not np.isfinite(c) or c < 0.0) for c in bad_confs)
