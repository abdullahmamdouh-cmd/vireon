"""Host C++17 compilation and runtime tests for the Proteus Arduino Uno firmware."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from hardware_sim_bridge import parse_telemetry_line
from run_poc_simulation import RealModelPredictor

FIRMWARE_INO = (
    Path(__file__).resolve().parent.parent
    / "firmware"
    / "vireon_proteus_node"
    / "vireon_proteus_node.ino"
)

ARDUINO_MOCK_H = r"""#pragma once
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <queue>
#include <string>

#define HIGH 1
#define LOW 0
#define INPUT 0
#define OUTPUT 1
#define INPUT_PULLUP 2
#define LED_BUILTIN 13

#define A0 14
#define A1 15
#define A2 16
#define A3 17
#define A4 18
#define A5 19

#define F(str_literal) (str_literal)

namespace vw_mock {
inline int analog_pins[24] = {};
inline int pin_modes[24] = {};
inline int pin_values[24] = {
    HIGH, HIGH, HIGH, HIGH, HIGH, HIGH, HIGH, HIGH,
    HIGH, HIGH, HIGH, HIGH, HIGH, LOW,  0,    0,
    0,    0,    0,    0,    0,    0,    0,    0
};
inline unsigned long now_ms = 0;
inline unsigned long millis_step = 25;
} // namespace vw_mock

inline void pinMode(uint8_t pin, uint8_t mode) {
  if (pin < 24) {
    vw_mock::pin_modes[pin] = mode;
    if (mode == INPUT_PULLUP) {
      vw_mock::pin_values[pin] = HIGH;
    }
  }
}

inline void digitalWrite(uint8_t pin, uint8_t val) {
  if (pin < 24) {
    vw_mock::pin_values[pin] = val ? HIGH : LOW;
  }
}

inline int digitalRead(uint8_t pin) {
  return (pin < 24) ? vw_mock::pin_values[pin] : LOW;
}

inline int analogRead(uint8_t pin) {
  return (pin < 24) ? vw_mock::analog_pins[pin] : 0;
}

inline unsigned long millis() {
  unsigned long t = vw_mock::now_ms;
  vw_mock::now_ms += vw_mock::millis_step;
  return t;
}

class MockSerial {
public:
  std::queue<char> rx_queue;
  uint32_t baud_rate = 0;

  void begin(uint32_t baud) { baud_rate = baud; }

  void feed(const std::string &s) {
    for (char c : s) {
      rx_queue.push(c);
    }
  }

  int available() { return static_cast<int>(rx_queue.size()); }

  int read() {
    if (rx_queue.empty()) {
      return -1;
    }
    char c = rx_queue.front();
    rx_queue.pop();
    return static_cast<unsigned char>(c);
  }

  void print(const char *s) { std::cout << s; }
  void print(int v) { std::cout << v; }
  void print(float v, int decimals = 2) {
    std::cout << std::fixed << std::setprecision(decimals) << v;
  }

  void println(const char *s) { std::cout << s << '\n'; }
  void println() { std::cout << '\n'; }
};

inline MockSerial Serial;
"""

WIRE_MOCK_H = r"""#pragma once
#include <cstdint>
#include <queue>

#define WIRE_HAS_TIMEOUT 1

namespace vw_wire_mock {
inline bool device_present[128] = {};
inline uint16_t bus_reg[128] = {};
inline int16_t shunt_reg[128] = {};
} // namespace vw_wire_mock

class MockWire {
public:
  uint8_t active_addr = 0;
  uint8_t active_reg = 0;
  bool has_reg = false;
  std::queue<uint8_t> rx_bytes;

  void begin() {}
  void setClock(uint32_t) {}
  void setWireTimeout(uint32_t, bool) {}

  void beginTransmission(uint8_t addr) {
    active_addr = addr & 0x7F;
    has_reg = false;
  }

  size_t write(uint8_t data) {
    if (!has_reg) {
      active_reg = data;
      has_reg = true;
    }
    return 1;
  }

  uint8_t endTransmission(bool = true) {
    return vw_wire_mock::device_present[active_addr] ? 0 : 2;
  }

  uint8_t requestFrom(uint8_t addr, uint8_t qty) {
    uint8_t a = addr & 0x7F;
    while (!rx_bytes.empty()) {
      rx_bytes.pop();
    }
    if (!vw_wire_mock::device_present[a] || qty < 2) {
      return 0;
    }
    uint16_t val = 0;
    if (active_reg == 0x02) {
      val = vw_wire_mock::bus_reg[a];
    } else if (active_reg == 0x01) {
      val = static_cast<uint16_t>(vw_wire_mock::shunt_reg[a]);
    }
    rx_bytes.push(static_cast<uint8_t>((val >> 8) & 0xFF));
    rx_bytes.push(static_cast<uint8_t>(val & 0xFF));
    return 2;
  }

  int available() { return static_cast<int>(rx_bytes.size()); }

  int read() {
    if (rx_bytes.empty()) {
      return -1;
    }
    uint8_t b = rx_bytes.front();
    rx_bytes.pop();
    return b;
  }
};

inline MockWire Wire;
"""

HARNESS_CPP = r"""#include "Arduino.h"
#include "Wire.h"
#include "vireon_proteus_node.ino"

static int volts_to_adc(float v) {
  int c = static_cast<int>(std::lround((v / 5.0f) * 1023.0f));
  if (c < 0) return 0;
  if (c > 1023) return 1023;
  return c;
}

int main() {
  // 1. Configure simulated live sensors (healthy cruise)
  // ACS712-30A: V_out = 2.5 + 0.066 * I, divided by 1.5 -> V_adc = V_out / 1.5
  vw_mock::analog_pins[A0] = volts_to_adc((2.5f + 0.066f * 7.71f) / 1.5f);
  vw_mock::analog_pins[A1] = volts_to_adc((2.5f + 0.066f * 7.39f) / 1.5f);
  vw_mock::analog_pins[A2] = volts_to_adc(0.498f); // LM35 -> 49.8 C
  vw_mock::analog_pins[A3] = 0;

  // INA1 @ 0x40: V_bus = 13.66V => 13.66 / 0.004 = 3415 counts << 3 = 27320
  // Shunt_V = 0.40A * 0.1 ohm = 0.04V => 0.04 / 10uV = 4000 counts
  vw_wire_mock::device_present[0x40] = true;
  vw_wire_mock::bus_reg[0x40] = static_cast<uint16_t>(3415u << 3);
  vw_wire_mock::shunt_reg[0x40] = 4000;

  setup();
  std::cout << "BOOT_BAUD=" << Serial.baud_rate << '\n';

  // Run 1 live sensor window
  loop();

  // 2. Test DEMO:1 .. DEMO:5 commands
  for (int preset = 1; preset <= 5; ++preset) {
    std::string cmd = "DEMO:" + std::to_string(preset) + "\n";
    Serial.feed(cmd);
    loop();
  }

  // 3. Test ALARM / DIAG feedback LED toggling on D13
  Serial.feed("ALARM:overload,HI=0.10,RUL=38.0s\n");
  pollSerialFeedback();
  std::cout << "LED_AFTER_ALARM=" << vw_mock::pin_values[LED_BUILTIN] << '\n';

  Serial.feed("DIAG:healthy,HI=0.99,RUL=NA\n");
  pollSerialFeedback();
  std::cout << "LED_AFTER_DIAG=" << vw_mock::pin_values[LED_BUILTIN] << '\n';

  // 4. Test buffer overflow resilience (>64 chars without newline, then valid DEMO:2)
  std::string long_junk(250, 'X');
  Serial.feed(long_junk + "\nDEMO:2\n");
  loop();

  // 5. Test LIVE return + INA219 offline fallback to A3 divider (13.40V / 4 = 3.35V)
  vw_wire_mock::device_present[0x40] = false;
  vw_wire_mock::device_present[0x41] = false;
  vw_mock::analog_pins[A3] = volts_to_adc(13.40f / 4.0f);
  Serial.feed("LIVE\n");
  loop();
  loop(); // emit live packet after mode switch

  // 6. Test D2 push-button debounced press (active LOW for >= 50ms) -> enters DEMO:1
  vw_mock::pin_values[2] = LOW;
  loop();
  vw_mock::pin_values[2] = HIGH;
  std::cout << "DEMO_MODE_AFTER_BTN=" << static_cast<int>(demo_mode) << '\n';

  return 0;
}
"""


def test_proteus_firmware_compiles_cleanly_and_emits_valid_telemetry(tmp_path: Path):
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("g++ not available on PATH")

    assert FIRMWARE_INO.exists(), f"Missing firmware file: {FIRMWARE_INO}"

    inc_dir = tmp_path / "mock_arduino"
    inc_dir.mkdir()
    (inc_dir / "Arduino.h").write_text(ARDUINO_MOCK_H, encoding="utf-8")
    (inc_dir / "Wire.h").write_text(WIRE_MOCK_H, encoding="utf-8")

    harness_cpp = tmp_path / "test_harness.cpp"
    harness_cpp.write_text(HARNESS_CPP, encoding="utf-8")
    exe_path = tmp_path / "proteus_fw_test.exe"

    compile_cmd = [
        gxx,
        "-std=c++17",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-I",
        str(inc_dir),
        "-I",
        str(FIRMWARE_INO.parent),
        str(harness_cpp),
        "-o",
        str(exe_path),
    ]
    comp = subprocess.run(compile_cmd, capture_output=True, text=True)
    assert comp.returncode == 0, (
        f"g++ compilation failed!\nSTDOUT:\n{comp.stdout}\nSTDERR:\n{comp.stderr}"
    )

    run = subprocess.run([str(exe_path)], capture_output=True, text=True, check=True)
    lines = [ln.strip() for ln in run.stdout.splitlines() if ln.strip()]

    # Verify boot banner, serial baud, LED toggling, and button transition
    assert '{"status":"boot","node":"vireon_uno_12v"}' in lines
    assert "BOOT_BAUD=9600" in lines
    assert "LED_AFTER_ALARM=1" in lines
    assert "LED_AFTER_DIAG=0" in lines
    assert "DEMO_MODE_AFTER_BTN=1" in lines

    # Extract all JSON telemetry packets via hardware_sim_bridge.parse_telemetry_line
    prev_state: dict[str, float] = {}
    parsed_packets = []
    for ln in lines:
        if ln.startswith("{"):
            obj = json.loads(ln)
            pkt = parse_telemetry_line(ln, prev_state=prev_state)
            if "status" in obj:
                assert pkt is None, f"Status banner must be ignored by bridge: {ln}"
            else:
                assert pkt is not None, f"Telemetry packet failed bridge parser: {ln}"
                parsed_packets.append((obj, pkt))

    # Expect:
    #   [0] live healthy packet (INA219 @ 0x40 + ACS712 + LM35)
    #   [1..5] DEMO:1 .. DEMO:5 packets
    #   [6] DEMO:2 after 250-byte overflow junk line
    #   [7] live packet after LIVE + A3 divider fallback (13.40 V)
    #   [8] DEMO:1 packet emitted when D2 button pressed
    assert len(parsed_packets) == 9, f"Unexpected telemetry count: {len(parsed_packets)} -> {lines}"

    live_pkt = parsed_packets[0][1]
    assert abs(live_pkt["v_bus"] - 13.66) < 0.02
    assert abs(live_pkt["csm1"] - 7.71) < 0.15
    assert abs(live_pkt["csm2"] - 7.39) < 0.15
    assert abs(live_pkt["ina_i"] - 0.40) < 0.01
    assert abs(live_pkt["temp_c"] - 49.8) < 0.5
    assert live_pkt["dropout_frac"] == 0.0

    # Verify DEMO:1 .. DEMO:5 packets classify into all 5 trained regimes
    predictor = RealModelPredictor()
    assert predictor.classifier is not None
    demo_faults = [
        predictor.predict(parsed_packets[idx][1])["predicted_fault"]
        for idx in range(1, 6)
    ]
    assert demo_faults == [
        "healthy",
        "high_contact_resistance",
        "overload",
        "partial_short",
        "intermittent_open",
    ]

    # Verify post-overflow DEMO:2 packet
    overflow_demo2 = parsed_packets[6][1]
    assert abs(overflow_demo2["r_median_ohm"] - 2.65) < 0.01

    # Verify A3 voltage divider fallback after INA219 disabled and LIVE restored
    fallback_live = parsed_packets[7][1]
    assert abs(fallback_live["v_bus"] - 13.40) < 0.05
