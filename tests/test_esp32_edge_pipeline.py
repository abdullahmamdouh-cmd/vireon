"""End-to-end host GCC tests for the ESP32 Vireon edge inference & security pipeline."""

from __future__ import annotations

import hashlib
import hmac
import json
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
import pytest

from export_model_to_c import export_models_to_c
from src.features import FEATURE_NAMES, extract_causal_features

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
ESP32_DIR = WORKSPACE_ROOT / "firmware" / "vireon_esp32_node"
EDGE_MODEL_DIR = WORKSPACE_ROOT / "firmware" / "vireon_edge_model"
CSV_PATH = WORKSPACE_ROOT / "verna 2007 1600.csv"
CLF_PATH = WORKSPACE_ROOT / "artifacts" / "v0_1" / "verna_classifier.joblib"
REG_PATH = WORKSPACE_ROOT / "artifacts" / "v0_1" / "verna_rul_regressor.joblib"

MODEL_KEY_DOMAIN = b"vireon-model-v1"
TELEMETRY_KEY_DOMAIN = b"vireon-telemetry-v1"


def _require_gcc() -> str:
    gcc = shutil.which("gcc")
    if gcc is None:
        pytest.skip("gcc not available on PATH")
    return gcc


def _compile_c_unit(gcc: str, src: Path, obj: Path, include_dirs: List[Path]) -> None:
    cmd = [gcc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror"]
    for inc in include_dirs:
        cmd.extend(["-I", str(inc)])
    cmd.extend(["-c", str(src), "-o", str(obj)])
    subprocess.run(cmd, check=True)


def _canonical_signing_string(
    device_id: str,
    seq: int,
    fault_code: int,
    health_index: float,
    predicted_rul_s: float,
) -> str:
    return f"{device_id}|{seq}|{fault_code}|{health_index:.4f}|{predicted_rul_s:.2f}"


def test_esp32_c_sources_compile_and_anti_re(tmp_path: Path):
    """Verify checked-in ESP32 C sources + sealed model compile cleanly with zero leaked symbols."""
    gcc = _require_gcc()

    feat_obj = tmp_path / "vireon_features.o"
    sec_obj = tmp_path / "vireon_security.o"
    model_obj = tmp_path / "vireon_model.o"

    _compile_c_unit(gcc, ESP32_DIR / "vireon_features.c", feat_obj, [ESP32_DIR, EDGE_MODEL_DIR])
    _compile_c_unit(gcc, ESP32_DIR / "vireon_security.c", sec_obj, [ESP32_DIR, EDGE_MODEL_DIR])
    _compile_c_unit(gcc, EDGE_MODEL_DIR / "vireon_model.c", model_obj, [EDGE_MODEL_DIR])

    # Anti-RE check: no plaintext fault regime or feature names in any compiled object
    forbidden_strings = [
        b"high_contact_resistance",
        b"intermittent_open",
        b"partial_short",
        b"r_circuit_mean",
        b"dropout_frac_max",
        b"csm_imbalance_ewma",
        b"thermal_stress_index",
        b"outlier_3sigma_frac",
    ]
    for obj_path in (feat_obj, sec_obj, model_obj):
        obj_bytes = obj_path.read_bytes()
        for forbidden in forbidden_strings:
            assert forbidden not in obj_bytes, (
                f"Plaintext symbol {forbidden!r} leaked in {obj_path.name}"
            )

    probe_c = tmp_path / "probe.c"
    probe_c.write_text(
        """
#include <stdio.h>
#include "vireon_features.h"
#include "vireon_model.h"
#include "vireon_security.h"

int main(void) {
    uint8_t key[32];
    /* Must fail closed when no root key has been provisioned/set */
    if (vw_derive_model_key(key) == 0) {
        return 10;
    }

    uint8_t root[32];
    for (int i = 0; i < 32; ++i) root[i] = (uint8_t)i;
    vw_security_set_test_root_key(root);
    if (vw_derive_model_key(key) != 0) {
        return 11;
    }

    VwFeatureState st;
    vw_features_init(&st);
    VwWindowSummary win;
    vw_window_summary_init(&win);
    win.v_bus_mean = 13.66f;
    win.csm1_mean = 7.71f;
    win.csm2_mean = 7.39f;
    win.ina_i_mean = 0.40f;
    win.temp_c_mean = 49.8f;
    win.r_median_ohm = 1.78f;
    win.dropout_frac = 0.0f;

    float feats[VW_NUM_FEATURES];
    if (vw_features_update(&st, &win, feats) != 0) {
        return 12;
    }

    VwPrediction pred;
    vw_predict(feats, key, &pred);
    printf("fault=%u conf=%.4f\\n", pred.fault_code, pred.confidence);
    return 0;
}
""",
        encoding="utf-8",
    )

    probe_exe = tmp_path / "probe.exe"
    subprocess.run(
        [
            gcc,
            "-std=c99",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{ESP32_DIR}",
            f"-I{EDGE_MODEL_DIR}",
            str(probe_c),
            str(feat_obj),
            str(sec_obj),
            str(model_obj),
            "-o",
            str(probe_exe),
            "-lm",
        ],
        check=True,
    )
    res = subprocess.run([str(probe_exe)], text=True, capture_output=True, check=True)
    assert "fault=" in res.stdout


def test_rfc2104_hmac_sha256_and_signed_packet(tmp_path: Path):
    """Verify RFC-2104 HMAC-SHA256 (RFC 4231 vectors), constant-time cmp, KDF, and signed packets."""
    gcc = _require_gcc()

    sec_obj = tmp_path / "vireon_security.o"
    _compile_c_unit(gcc, ESP32_DIR / "vireon_security.c", sec_obj, [ESP32_DIR, EDGE_MODEL_DIR])

    harness_c = tmp_path / "sec_test.c"
    harness_c.write_text(
        """
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "vireon_security.h"

static int hex_to_bytes(const char *hex, uint8_t *out, size_t max_len) {
    size_t n = strlen(hex);
    if (n % 2 != 0 || (n / 2) > max_len) return -1;
    for (size_t i = 0; i < n / 2; ++i) {
        unsigned int v = 0;
        if (sscanf(&hex[i * 2], "%2x", &v) != 1) return -1;
        out[i] = (uint8_t)v;
    }
    return (int)(n / 2);
}

static void print_hex(const uint8_t *buf, size_t len) {
    for (size_t i = 0; i < len; ++i) printf("%02x", buf[i]);
}

int main(int argc, char **argv) {
    if (argc < 2) return 2;

    if (strcmp(argv[1], "hmac") == 0 && argc == 4) {
        uint8_t key[256];
        uint8_t msg[512];
        int klen = hex_to_bytes(argv[2], key, sizeof(key));
        int mlen = hex_to_bytes(argv[3], msg, sizeof(msg));
        if (klen < 0 || mlen < 0) return 3;
        uint8_t mac[32];
        vw_hmac_sha256(key, (size_t)klen, msg, (size_t)mlen, mac);
        print_hex(mac, 32);
        printf("\\n");
        return 0;
    }

    if (strcmp(argv[1], "kdf") == 0 && argc == 3) {
        uint8_t root[32];
        if (hex_to_bytes(argv[2], root, sizeof(root)) != 32) return 3;
        vw_security_set_test_root_key(root);
        uint8_t mk[32], tk[32];
        if (vw_derive_model_key(mk) != 0) return 4;
        if (vw_derive_telemetry_key(tk) != 0) return 5;
        print_hex(mk, 32);
        printf(" ");
        print_hex(tk, 32);
        printf("\\n");
        vw_security_set_test_root_key(NULL);
        if (vw_derive_model_key(mk) == 0) return 6;
        return 0;
    }

    if (strcmp(argv[1], "ct_cmp") == 0) {
        uint8_t a[32], b[32];
        for (size_t i = 0; i < 32; ++i) {
            a[i] = (uint8_t)(i * 7u + 3u);
            b[i] = a[i];
        }
        if (vw_ct_memcmp(a, b, 32) != 0) return 10;
        b[0] ^= 0x01u;
        if (vw_ct_memcmp(a, b, 32) == 0) return 11;
        b[0] = a[0];
        b[15] ^= 0x80u;
        if (vw_ct_memcmp(a, b, 32) == 0) return 12;
        b[15] = a[15];
        b[31] ^= 0x04u;
        if (vw_ct_memcmp(a, b, 32) == 0) return 13;
        return 0;
    }

    if (strcmp(argv[1], "packet") == 0 && argc == 8) {
        const char *dev = argv[2];
        uint64_t seq = (uint64_t)strtoull(argv[3], NULL, 10);
        VwPrediction pred;
        memset(&pred, 0, sizeof(pred));
        pred.fault_code = (uint8_t)atoi(argv[4]);
        pred.confidence = (float)atof(argv[5]);
        pred.health_index = (float)atof(argv[6]);
        pred.predicted_rul_s = (float)atof(argv[7]);

        uint8_t key[32];
        for (int i = 0; i < 32; ++i) key[i] = (uint8_t)(0xA0 + i);

        /* Delimiter injection must be rejected */
        char bad_out[256];
        if (vw_build_signed_packet("bad|dev", seq, &pred, key, bad_out, sizeof(bad_out)) != -1) {
            return 20;
        }
        if (vw_build_signed_packet("bad\\"dev", seq, &pred, key, bad_out, sizeof(bad_out)) != -1) {
            return 21;
        }

        char json_out[512];
        int n = vw_build_signed_packet(dev, seq, &pred, key, json_out, sizeof(json_out));
        if (n <= 0) return 22;
        printf("%s\\n", json_out);
        return 0;
    }

    return 2;
}
""",
        encoding="utf-8",
    )

    exe = tmp_path / "sec_test.exe"
    subprocess.run(
        [
            gcc,
            "-std=c99",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{ESP32_DIR}",
            f"-I{EDGE_MODEL_DIR}",
            str(harness_c),
            str(sec_obj),
            "-o",
            str(exe),
            "-lm",
        ],
        check=True,
    )

    # RFC 4231 test vectors + edge cases (empty key, empty msg, >64 byte key)
    rfc4231_vectors = [
        # Test Case 1
        (bytes.fromhex("0b" * 20), b"Hi There", "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7"),
        # Test Case 2
        (b"Jefe", b"what do ya want for nothing?", "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"),
        # Test Case 3
        (bytes.fromhex("aa" * 20), bytes.fromhex("dd" * 50), "773ea91e36800e46854db8ebd09181a72959098b3ef8c122d9635514ced565fe"),
        # Test Case 4 (key > 64 bytes -> hashed first per RFC 2104)
        (bytes.fromhex("aa" * 131), b"Test Using Larger Than Block-Size Key - Hash Key First", "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54"),
        # Edge cases
        (b"", b"", None),
        (b"k" * 64, b"x" * 200, None),
    ]
    for key_b, msg_b, expected_hex in rfc4231_vectors:
        proc = subprocess.run(
            [str(exe), "hmac", key_b.hex(), msg_b.hex()],
            text=True,
            capture_output=True,
            check=True,
        )
        c_hex = proc.stdout.strip()
        py_hex = hmac.new(key_b, msg_b, hashlib.sha256).hexdigest()
        assert c_hex == py_hex
        if expected_hex is not None:
            assert c_hex == expected_hex

    # Constant-time compare test
    subprocess.run([str(exe), "ct_cmp"], check=True)

    # Key derivation parity
    root = bytes(range(10, 42))
    kdf_proc = subprocess.run([str(exe), "kdf", root.hex()], text=True, capture_output=True, check=True)
    mk_hex, tk_hex = kdf_proc.stdout.strip().split()
    assert mk_hex == hmac.new(root, MODEL_KEY_DOMAIN, hashlib.sha256).hexdigest()
    assert tk_hex == hmac.new(root, TELEMETRY_KEY_DOMAIN, hashlib.sha256).hexdigest()

    # Signed JSON packet verification across healthy & fault cases
    pkt_key = bytes(0xA0 + i for i in range(32))
    cases = [
        ("vw-verna-01", 1, 0, 0.9999, 0.9998, -1.00),
        ("vw-verna-01", 2, 1, 0.9712, 0.3425, 64.35),
        ("vw-verna-99", 4294967297, 3, 0.9950, 0.1542, 38.75),
    ]
    for dev, seq, fcode, conf, hi, rul in cases:
        proc = subprocess.run(
            [str(exe), "packet", dev, str(seq), str(fcode), f"{conf:.4f}", f"{hi:.4f}", f"{rul:.2f}"],
            text=True,
            capture_output=True,
            check=True,
        )
        pkt = json.loads(proc.stdout.strip())
        assert pkt["device_id"] == dev
        assert pkt["seq"] == seq
        assert pkt["fault_code"] == fcode
        assert abs(pkt["confidence"] - conf) < 1e-4
        assert abs(pkt["health_index"] - hi) < 1e-4
        assert abs(pkt["predicted_rul_s"] - rul) < 1e-2
        canon = _canonical_signing_string(dev, seq, fcode, pkt["health_index"], pkt["predicted_rul_s"])
        expected_hmac = hmac.new(pkt_key, canon.encode("utf-8"), hashlib.sha256).hexdigest()
        assert pkt["hmac"] == expected_hmac


def test_multi_window_csv_feature_prediction_and_hmac_parity(tmp_path: Path):
    """
    Feed multi-window run sequences from `verna 2007 1600.csv` into BOTH Python
    (`extract_causal_features` + `verna_classifier.joblib` + `verna_rul_regressor.joblib`)
    AND the compiled C99 ESP32 edge pipeline, asserting exact feature, prediction,
    and RFC-2104 HMAC-SHA256 parity across all 5 regimes.
    """
    gcc = _require_gcc()

    test_root = bytes(0x5A ^ i for i in range(32))
    expected_model_key = hmac.new(test_root, MODEL_KEY_DOMAIN, hashlib.sha256).digest()
    expected_telem_key = hmac.new(test_root, TELEMETRY_KEY_DOMAIN, hashlib.sha256).digest()

    model_dir = tmp_path / "edge_model"
    export_models_to_c(
        clf_path=CLF_PATH,
        reg_path=REG_PATH,
        out_dir=model_dir,
        sealed=True,
        seal_key=expected_model_key,
    )

    runner_c = tmp_path / "pipeline_runner.c"
    runner_c.write_text(
        """
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "vireon_features.h"
#include "vireon_model.h"
#include "vireon_security.h"

static int hex_to_bytes(const char *hex, uint8_t *out, size_t expected_len) {
    if (strlen(hex) != expected_len * 2u) return -1;
    for (size_t i = 0; i < expected_len; ++i) {
        unsigned int v = 0;
        if (sscanf(&hex[i * 2u], "%2x", &v) != 1) return -1;
        out[i] = (uint8_t)v;
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    uint8_t root_key[32];
    if (hex_to_bytes(argv[1], root_key, 32) != 0) return 3;

    vw_security_set_test_root_key(root_key);
    uint8_t model_key[32];
    uint8_t telem_key[32];
    if (vw_derive_model_key(model_key) != 0) return 4;
    if (vw_derive_telemetry_key(telem_key) != 0) return 5;

    VwFeatureState state;
    vw_features_init(&state);

    char cmd[32];
    uint64_t seq = 0u;
    while (scanf("%31s", cmd) == 1) {
        if (strcmp(cmd, "RESET") == 0) {
            vw_features_init(&state);
            continue;
        }
        if (strcmp(cmd, "WIN") == 0) {
            VwWindowSummary w;
            vw_window_summary_init(&w);
            int has_mad = 0;
            if (scanf(
                "%f %f %f %f %f %f %f %f %f %f %f %f %f %f %f %f %f %f %f %f %f %f %d",
                &w.v_bus_mean, &w.v_bus_std, &w.v_bus_min, &w.v_bus_max,
                &w.csm1_mean, &w.csm1_std, &w.csm1_max,
                &w.csm2_mean, &w.csm2_std,
                &w.ina_i_mean, &w.ina_i_std,
                &w.temp_c_mean, &w.temp_c_max, &w.temp_c_slope,
                &w.didt_peak, &w.didt_std,
                &w.r_median_ohm, &w.dropout_frac, &w.power_w_mean, &w.outlier_frac,
                &w.csm1_rms, &w.csm1_mad, &has_mad
            ) != 23) {
                return 6;
            }
            w.has_csm1_mad = (uint8_t)(has_mad != 0 ? 1u : 0u);

            float feats[VW_NUM_FEATURES];
            if (vw_features_update(&state, &w, feats) != 0) return 7;

            VwPrediction pred;
            vw_predict(feats, model_key, &pred);

            char pkt[512];
            ++seq;
            if (vw_build_signed_packet("vw-verna-test", seq, &pred, telem_key, pkt, sizeof(pkt)) <= 0) {
                return 8;
            }

            printf("FEATURES");
            for (int i = 0; i < VW_NUM_FEATURES; ++i) {
                printf(" %.7g", feats[i]);
            }
            printf("\\n");
            printf("PROBS");
            for (int k = 0; k < VW_NUM_CLASSES; ++k) {
                printf(" %.6f", pred.probabilities[k]);
            }
            printf("\\n");
            printf("PACKET %s\\n", pkt);
        } else {
            return 9;
        }
    }
    return 0;
}
""",
        encoding="utf-8",
    )

    feat_obj = tmp_path / "vireon_features.o"
    sec_obj = tmp_path / "vireon_security.o"
    model_obj = tmp_path / "vireon_model.o"
    _compile_c_unit(gcc, ESP32_DIR / "vireon_features.c", feat_obj, [ESP32_DIR, model_dir])
    _compile_c_unit(gcc, ESP32_DIR / "vireon_security.c", sec_obj, [ESP32_DIR, model_dir])
    _compile_c_unit(gcc, model_dir / "vireon_model.c", model_obj, [model_dir])

    exe = tmp_path / "pipeline_runner.exe"
    subprocess.run(
        [
            gcc,
            "-std=c99",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{ESP32_DIR}",
            f"-I{model_dir}",
            str(runner_c),
            str(feat_obj),
            str(sec_obj),
            str(model_obj),
            "-o",
            str(exe),
            "-lm",
        ],
        check=True,
    )

    raw_df = pd.read_csv(CSV_PATH, nrows=100)
    clf = joblib.load(CLF_PATH)
    reg = joblib.load(REG_PATH)
    classes = list(clf.classes_)

    sequences: Dict[str, pd.DataFrame] = {
        "healthy_run": raw_df.iloc[13:25].copy().reset_index(drop=True),   # 12 healthy windows
        "fault_run_a": raw_df.iloc[0:15].copy().reset_index(drop=True),    # healthy, partial_short, hcr, overload
        "fault_run_b": raw_df.iloc[65:75].copy().reset_index(drop=True),   # hcr, intermittent_open, partial_short, healthy
    }

    py_rows = []
    stdin_lines = []
    for run_name, sub_df in sequences.items():
        sub_df["id"] = run_name
        feat_df, feat_names = extract_causal_features(sub_df)
        assert feat_names == FEATURE_NAMES

        X = feat_df[FEATURE_NAMES].to_numpy(dtype=np.float32)
        probs = clf.predict_proba(X)
        raw_ruls = reg.predict(X)

        stdin_lines.append("RESET")
        for idx, row in sub_df.iterrows():
            py_feats = X[idx]
            py_probs = probs[idx]
            best_k = int(np.argmax(py_probs))
            best_p = float(py_probs[best_k])
            hi = float(py_probs[0])
            if best_k != 0:
                hi = min(hi, 1.0 - best_p * 0.85)
            hi = float(np.clip(hi, 0.0, 1.0))
            rul = -1.0 if best_k == 0 else max(0.0, float(raw_ruls[idx]))

            py_rows.append(
                {
                    "run": run_name,
                    "w": idx,
                    "feats": py_feats,
                    "fault_code": best_k,
                    "fault_name": classes[best_k],
                    "probs": py_probs,
                    "confidence": best_p,
                    "health_index": hi,
                    "rul": rul,
                }
            )

            vals = [
                float(row["v mean"]),
                float(row["v std"]),
                float(row["vmin"]),
                float(row["v max"]),
                float(row["csm1 mean A"]),
                float(row["csm1 std A"]),
                float(row["csm1 max A"]),
                float(row["csm2 mean A"]),
                float(row["csm2 std A"]),
                float(row["ina i mean mA"]) / 1000.0,
                float(row["ina i std mA"]) / 1000.0,
                float(row["temp mean C"]),
                float(row["temp max C"]),
                float(row["temp slope C per s"]),
                float(row["didt peak"]),
                float(row["didt std"]),
                float(row["R median ohm"]),
                float(row["dropout frac"]),
                float(row["power mean W"]),
                float(row["csm1 outlier frac"]),
                float(row["csm1 rms A"]),
                float(row["csm1 mad A"]),
                1,
            ]
            stdin_lines.append("WIN " + " ".join(f"{v:.8g}" if isinstance(v, float) else str(v) for v in vals))

    proc = subprocess.run(
        [str(exe), test_root.hex()],
        input="\n".join(stdin_lines) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    out_lines = [ln.strip() for ln in proc.stdout.strip().splitlines() if ln.strip()]
    assert len(out_lines) == 3 * len(py_rows)

    observed_classes = set()
    for i, expected in enumerate(py_rows):
        feat_line = out_lines[i * 3]
        prob_line = out_lines[i * 3 + 1]
        pkt_line = out_lines[i * 3 + 2]

        assert feat_line.startswith("FEATURES ")
        assert prob_line.startswith("PROBS ")
        assert pkt_line.startswith("PACKET ")

        c_feats = np.array([float(x) for x in feat_line.split()[1:]], dtype=np.float32)
        c_probs = np.array([float(x) for x in prob_line.split()[1:]], dtype=np.float32)
        pkt = json.loads(pkt_line[len("PACKET ") :])

        # 1. Feature parity across all 39 canonical features
        assert c_feats.shape == (39,)
        for f_idx, fname in enumerate(FEATURE_NAMES):
            atol = max(1e-4, 2e-4 * abs(float(expected["feats"][f_idx])))
            assert abs(float(c_feats[f_idx]) - float(expected["feats"][f_idx])) <= atol, (
                f"Feature mismatch at run={expected['run']} w={expected['w']} "
                f"{fname}: C={c_feats[f_idx]} Py={expected['feats'][f_idx]}"
            )

        # Verify causal baseline & EWMA invariants explicitly
        if expected["w"] == 0:
            assert float(c_feats[FEATURE_NAMES.index("r_circuit_slope")]) == pytest.approx(0.0, abs=1e-6)
            assert float(c_feats[FEATURE_NAMES.index("r_baseline_delta")]) == pytest.approx(0.0, abs=1e-6)
            assert float(c_feats[FEATURE_NAMES.index("r_ratio")]) == pytest.approx(1.0, abs=1e-6)
        elif expected["w"] == 1:
            assert float(c_feats[FEATURE_NAMES.index("r_baseline_delta")]) == pytest.approx(0.0, abs=1e-6)

        # 2. Classifier & RUL prediction parity
        assert pkt["fault_code"] == expected["fault_code"], (
            f"Class mismatch at run={expected['run']} w={expected['w']}: "
            f"C={classes[pkt['fault_code']]} Py={expected['fault_name']}"
        )
        observed_classes.add(classes[pkt["fault_code"]])
        assert np.allclose(c_probs, expected["probs"], atol=1e-3)
        assert abs(pkt["confidence"] - expected["confidence"]) < 1e-3
        assert abs(pkt["health_index"] - expected["health_index"]) < 1e-3
        if expected["fault_code"] == 0:
            assert pkt["predicted_rul_s"] == pytest.approx(-1.0, abs=1e-3)
        else:
            assert abs(pkt["predicted_rul_s"] - expected["rul"]) < 0.05

        # 3. Signed JSON packet & RFC-2104 HMAC verification
        assert pkt["device_id"] == "vw-verna-test"
        assert pkt["seq"] == i + 1
        canon = _canonical_signing_string(
            pkt["device_id"],
            pkt["seq"],
            pkt["fault_code"],
            pkt["health_index"],
            pkt["predicted_rul_s"],
        )
        expected_hmac = hmac.new(expected_telem_key, canon.encode("utf-8"), hashlib.sha256).hexdigest()
        assert pkt["hmac"] == expected_hmac

    # Confirm all 5 fault classes were exercised across the real CSV sequences
    assert observed_classes == {
        "healthy",
        "high_contact_resistance",
        "intermittent_open",
        "overload",
        "partial_short",
    }

    # Also test minimal 20-field summaries (csm1_rms=nan, csm1_mad=nan, has_csm1_mad=0)
    min_stdin = ["RESET"]
    for idx, row in sequences["fault_run_a"].iterrows():
        vals = [
            float(row["v mean"]),
            float(row["v std"]),
            float(row["vmin"]),
            float(row["v max"]),
            float(row["csm1 mean A"]),
            float(row["csm1 std A"]),
            float(row["csm1 max A"]),
            float(row["csm2 mean A"]),
            float(row["csm2 std A"]),
            float(row["ina i mean mA"]) / 1000.0,
            float(row["ina i std mA"]) / 1000.0,
            float(row["temp mean C"]),
            float(row["temp max C"]),
            float(row["temp slope C per s"]),
            float(row["didt peak"]),
            float(row["didt std"]),
            float(row["R median ohm"]),
            float(row["dropout frac"]),
            float(row["power mean W"]),
            float(row["csm1 outlier frac"]),
            "nan",
            "nan",
            0,
        ]
        min_stdin.append("WIN " + " ".join(str(v) for v in vals))

    min_proc = subprocess.run(
        [str(exe), test_root.hex()],
        input="\n".join(min_stdin) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    min_lines = [ln.strip() for ln in min_proc.stdout.strip().splitlines() if ln.strip()]
    fault_a_expected = [r for r in py_rows if r["run"] == "fault_run_a"]
    for idx, expected in enumerate(fault_a_expected):
        c_feats = np.array([float(x) for x in min_lines[idx * 3].split()[1:]], dtype=np.float32)
        assert np.all(np.isfinite(c_feats))
        pkt = json.loads(min_lines[idx * 3 + 2][len("PACKET ") :])
        assert pkt["fault_code"] == expected["fault_code"]


def test_raw_sample_summarizer_and_sentinel_dropout(tmp_path: Path):
    """Verify 40-sample 10 Hz hardware summarizer handles nominal cruise and sentinel dropouts."""
    gcc = _require_gcc()

    test_root = bytes(range(32))
    model_key = hmac.new(test_root, MODEL_KEY_DOMAIN, hashlib.sha256).digest()
    model_dir = tmp_path / "edge_model"
    export_models_to_c(
        clf_path=CLF_PATH,
        reg_path=REG_PATH,
        out_dir=model_dir,
        sealed=True,
        seal_key=model_key,
    )

    sample_test_c = tmp_path / "sample_test.c"
    sample_test_c.write_text(
        """
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "vireon_features.h"
#include "vireon_model.h"
#include "vireon_security.h"

int main(void) {
    uint8_t root[32];
    for (int i = 0; i < 32; ++i) root[i] = (uint8_t)i;
    vw_security_set_test_root_key(root);

    uint8_t mk[32], tk[32];
    if (vw_derive_model_key(mk) != 0 || vw_derive_telemetry_key(tk) != 0) return 2;

    VwFeatureState st;
    vw_features_init(&st);

    /* Window 0: healthy cruise (40 samples @ 10 Hz) */
    VwSample healthy_buf[40];
    for (int i = 0; i < 40; ++i) {
        healthy_buf[i].v_bus = 13.68f;
        healthy_buf[i].csm1 = 7.71f + ((i % 2) ? 0.15f : -0.15f);
        healthy_buf[i].csm2 = 7.39f + ((i % 2) ? 0.12f : -0.12f);
        healthy_buf[i].ina_i = 0.40f;
        healthy_buf[i].temp_c = 49.8f;
        healthy_buf[i].power_w = 13.68f * 0.40f;
        healthy_buf[i].is_dropout = 0u;
    }

    VwWindowSummary s0;
    float f0[VW_NUM_FEATURES];
    VwPrediction p0;
    if (vw_summarize_samples(&st, healthy_buf, 40, 0.1f, &s0) != 0) return 3;
    if (vw_features_update(&st, &s0, f0) != 0) return 4;
    vw_predict(f0, mk, &p0);

    /* Window 1: full-packet dropout sentinel (40 dropped samples) */
    VwSample drop_buf[40];
    for (int i = 0; i < 40; ++i) {
        drop_buf[i].v_bus = NAN;
        drop_buf[i].csm1 = NAN;
        drop_buf[i].csm2 = NAN;
        drop_buf[i].ina_i = NAN;
        drop_buf[i].temp_c = NAN;
        drop_buf[i].power_w = NAN;
        drop_buf[i].is_dropout = 1u;
    }
    VwWindowSummary s1;
    float f1[VW_NUM_FEATURES];
    VwPrediction p1;
    if (vw_summarize_samples(&st, drop_buf, 40, 0.1f, &s1) != 0) return 5;
    if (s1.r_median_ohm < 900.0f || s1.dropout_frac < 0.99f) return 6;
    if (vw_features_update(&st, &s1, f1) != 0) return 7;
    vw_predict(f1, mk, &p1);

    printf("%u %u\\n", p0.fault_code, p1.fault_code);
    return 0;
}
""",
        encoding="utf-8",
    )

    feat_obj = tmp_path / "vireon_features.o"
    sec_obj = tmp_path / "vireon_security.o"
    model_obj = tmp_path / "vireon_model.o"
    _compile_c_unit(gcc, ESP32_DIR / "vireon_features.c", feat_obj, [ESP32_DIR, model_dir])
    _compile_c_unit(gcc, ESP32_DIR / "vireon_security.c", sec_obj, [ESP32_DIR, model_dir])
    _compile_c_unit(gcc, model_dir / "vireon_model.c", model_obj, [model_dir])

    exe = tmp_path / "sample_test.exe"
    subprocess.run(
        [
            gcc,
            "-std=c99",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{ESP32_DIR}",
            f"-I{model_dir}",
            str(sample_test_c),
            str(feat_obj),
            str(sec_obj),
            str(model_obj),
            "-o",
            str(exe),
            "-lm",
        ],
        check=True,
    )
    res = subprocess.run([str(exe)], text=True, capture_output=True, check=True)
    codes = [int(x) for x in res.stdout.strip().split()]
    assert codes == [0, 2]  # 0 = healthy, 2 = intermittent_open
