/*
 * Vireon Hardware Node Firmware for Proteus / Arduino Uno (ATmega328P)
 * Target Schematic: project.pdsprj (12V Hyundai Verna 2007 Harness Monitor)
 *
 * Pin Mapping (matches fixed project.pdsprj):
 *   A0    <- CSM1 (ACS712-30A upstream current via 10k/20k divider, 1.5x scale)
 *   A1    <- CSM2 (ACS712-30A downstream current via 10k/20k divider, 1.5x scale)
 *   A2    <- LM35 temperature sensor (10 mV/C; defaults to 48.0 C if unconnected)
 *   A3    <- Optional V_BUS resistor divider (30k/10k -> 4.0x scale) fallback
 *   A4    <- I2C SDA (shared bus with 4.7k pull-up R6 to +5V)
 *   A5    <- I2C SCL (shared bus with 4.7k pull-up R5 to +5V)
 *   D0/D1 <- UART 9600 bps (to Proteus COMPIM <-> COM3 and Virtual Terminal RX)
 *   D2    <- Optional Demo Cycle Push-Button (INPUT_PULLUP, active-LOW to GND)
 *   D13   <- Fault Alarm LED (toggled by PC AI bridge feedback: "ALARM:..." / "DIAG:...")
 *
 * Serial Commands (9600 bps via Virtual Terminal or COMPIM):
 *   ALARM:...     -> Turn D13 Alarm LED ON
 *   DIAG:healthy  -> Turn D13 Alarm LED OFF
 *   DEMO:0 / LIVE -> Resume live ADC (A0..A3) + I2C (A4/A5) sensor sampling (default)
 *   DEMO:1..DEMO:5-> Emit bench fault telemetry preset 1..5 for end-to-end HIL testing:
 *                      1=healthy, 2=high_contact_resistance, 3=overload,
 *                      4=partial_short, 5=intermittent_open
 *   DEMO:NEXT     -> Cycle mode 0 -> 1 -> 2 -> 3 -> 4 -> 5 -> 0
 *
 * I2C Addresses:
 *   INA1 = 0x40 (A0=GND, A1=GND)
 *   INA2 = 0x41 (A0=+5V, A1=GND)
 */

#include <Arduino.h>
#include <math.h>
#include <string.h>
#include <Wire.h>

// -------------------- Hardware Calibration Constants --------------------
static const uint32_t SERIAL_BAUD       = 9600;
static const uint16_t SAMPLE_PERIOD_MS  = 100;   // 10 Hz sampling
static const uint8_t  WINDOW_SAMPLES    = 40;    // 4.0-second window (matches training data)
static const uint32_t BTN_DEBOUNCE_MS   = 50;

static const float ADC_VREF             = 5.0f;
static const float ADC_MAX_COUNTS       = 1023.0f;

// 10k (top) / 20k (bottom) voltage divider scales 5.0V down to 3.33V -> invert by (10+20)/20 = 1.5
static const float CSM_DIVIDER_GAIN     = 1.5f;
static const float ACS712_ZERO_V        = 2.5f;
static const float ACS712_30A_V_PER_A   = 0.066f; // 66 mV/A for ACS712-30A

// Optional V_BUS divider on A3 (30k top, 10k bottom -> 4.0x)
static const float VBUS_DIVIDER_GAIN    = 4.0f;

// INA219 I2C addresses & registers
static const uint8_t INA1_ADDR          = 0x40;
static const uint8_t INA2_ADDR          = 0x41;
static const uint8_t INA219_REG_BUS_V   = 0x02;
static const uint8_t INA219_REG_SHUNT_V = 0x01;
static const float   INA219_SHUNT_OHM   = 0.1f;  // Standard INA219 module R100 shunt

// Pins
static const uint8_t PIN_CSM1           = A0;
static const uint8_t PIN_CSM2           = A1;
static const uint8_t PIN_TEMP           = A2;
static const uint8_t PIN_VBUS_FALLBACK  = A3;
static const uint8_t PIN_DEMO_BTN       = 2;     // D2 (PD2/INT0), active-LOW
static const uint8_t PIN_ALARM_LED      = LED_BUILTIN;

// -------------------- Bench Demo Fault Presets --------------------
struct TelemetrySample {
  const char *name;
  float v_bus;
  float csm1;
  float csm2;
  float ina_i;
  float temp_c;
  float temp_slope;
  float didt_peak;
  float dropout_frac;
  float r_median_ohm;
};

static const uint8_t NUM_DEMO_PRESETS = 5;
static const TelemetrySample DEMO_PRESETS[NUM_DEMO_PRESETS] = {
  {"healthy",                 13.66f,  7.71f,  7.39f, 0.40f, 49.8f, -0.02f,  5.4f, 0.00f, 1.78f},
  {"high_contact_resistance", 13.45f,  5.20f,  4.95f, 0.38f, 56.5f,  0.04f,  6.2f, 0.00f, 2.65f},
  {"overload",                12.75f, 21.50f, 20.80f, 0.65f, 82.0f,  0.32f, 12.5f, 0.00f, 0.59f},
  {"partial_short",           12.85f, 13.20f,  1.85f, 0.64f, 58.0f,  0.22f, 18.0f, 0.00f, 0.97f},
  {"intermittent_open",       13.66f,  8.91f,  5.17f, 0.47f, 47.5f,  0.18f, 85.0f, 0.35f, 1.53f},
};

// -------------------- Rolling Window & Command State --------------------
static float   prev_csm1         = 0.0f;
static float   prev_win_temp     = 48.0f;
static bool    has_prev_win      = false;
static char    rx_buf[64];
static uint8_t rx_len            = 0;

// demo_mode: 0 = live ADC/I2C sensors, 1..5 = DEMO_PRESETS[demo_mode - 1]
static uint8_t       demo_mode        = 0;
static bool          demo_trigger_now = false;
static int           last_btn_reading = HIGH;
static int           stable_btn_state = HIGH;
static unsigned long last_btn_edge_ms = 0;

static float readAdcVolts(uint8_t pin) {
  int raw = analogRead(pin);
  return (raw * ADC_VREF) / ADC_MAX_COUNTS;
}

static float readAcs712Amps(uint8_t pin) {
  float v_adc = readAdcVolts(pin);
  float v_sensor = v_adc * CSM_DIVIDER_GAIN;
  float amps = (v_sensor - ACS712_ZERO_V) / ACS712_30A_V_PER_A;
  return fabsf(amps);
}

static bool readIna219(uint8_t addr, float &bus_v, float &current_a) {
  // Read Bus Voltage Register (0x02): bits [15:3] * 4 mV
  Wire.beginTransmission(addr);
  Wire.write(INA219_REG_BUS_V);
  if (Wire.endTransmission(false) != 0) {
    return false;
  }
  if (Wire.requestFrom(addr, (uint8_t)2) != 2) {
    return false;
  }
  uint16_t raw_bus = ((uint16_t)Wire.read() << 8) | Wire.read();
  bus_v = (float)(raw_bus >> 3) * 0.004f;

  // Read Shunt Voltage Register (0x01): signed 16-bit * 10 uV
  Wire.beginTransmission(addr);
  Wire.write(INA219_REG_SHUNT_V);
  if (Wire.endTransmission(false) != 0) {
    return false;
  }
  if (Wire.requestFrom(addr, (uint8_t)2) != 2) {
    return false;
  }
  int16_t raw_shunt = (int16_t)(((uint16_t)Wire.read() << 8) | Wire.read());
  float shunt_v = (float)raw_shunt * 0.00001f; // 10 uV/LSB
  current_a = fabsf(shunt_v / INA219_SHUNT_OHM);
  return true;
}

static float readTempC() {
  float v = readAdcVolts(PIN_TEMP);
  // LM35 outputs 10 mV/C (0.20V..1.50V for 20C..150C).
  // If A2 is left grounded or floating near 0V in early tests, report nominal 48.0 C.
  if (v < 0.05f || v > 2.0f) {
    return 48.0f;
  }
  return v * 100.0f;
}

static void emitTelemetryJson(const TelemetrySample &pkt) {
  Serial.print(F("{\"v_bus\":"));
  Serial.print(pkt.v_bus, 3);
  Serial.print(F(",\"csm1\":"));
  Serial.print(pkt.csm1, 3);
  Serial.print(F(",\"csm2\":"));
  Serial.print(pkt.csm2, 3);
  Serial.print(F(",\"ina_i\":"));
  Serial.print(pkt.ina_i, 3);
  Serial.print(F(",\"temp_c\":"));
  Serial.print(pkt.temp_c, 2);
  Serial.print(F(",\"temp_slope\":"));
  Serial.print(pkt.temp_slope, 4);
  Serial.print(F(",\"didt_peak\":"));
  Serial.print(pkt.didt_peak, 2);
  Serial.print(F(",\"dropout_frac\":"));
  Serial.print(pkt.dropout_frac, 3);
  Serial.print(F(",\"r_median_ohm\":"));
  Serial.print(pkt.r_median_ohm, 3);
  Serial.println(F("}"));
}

static void setDemoMode(uint8_t next_mode) {
  demo_mode = (next_mode <= NUM_DEMO_PRESETS) ? next_mode : 0;
  demo_trigger_now = true;
  if (demo_mode == 0) {
    Serial.println(F("{\"status\":\"mode\",\"mode\":\"live\"}"));
  } else {
    Serial.print(F("{\"status\":\"mode\",\"mode\":\"demo\",\"preset\":"));
    Serial.print((int)demo_mode);
    Serial.print(F(",\"scenario\":\""));
    Serial.print(DEMO_PRESETS[demo_mode - 1].name);
    Serial.println(F("\"}"));
  }
}

static void handleSerialCommand(const char *cmd) {
  if (strncmp(cmd, "ALARM:", 6) == 0) {
    digitalWrite(PIN_ALARM_LED, HIGH);
  } else if (strncmp(cmd, "DIAG:healthy", 12) == 0) {
    digitalWrite(PIN_ALARM_LED, LOW);
  } else if (strcmp(cmd, "LIVE") == 0 || strcmp(cmd, "DEMO:0") == 0) {
    setDemoMode(0);
  } else if (strcmp(cmd, "DEMO:NEXT") == 0) {
    uint8_t nxt = (uint8_t)((demo_mode + 1) % (NUM_DEMO_PRESETS + 1));
    setDemoMode(nxt);
  } else if (strncmp(cmd, "DEMO:", 5) == 0 && cmd[5] >= '1' && cmd[5] <= '5' && cmd[6] == '\0') {
    setDemoMode((uint8_t)(cmd[5] - '0'));
  }
}

static void pollSerialFeedback() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\n' || c == '\r') {
      if (rx_len > 0) {
        rx_buf[rx_len] = '\0';
        handleSerialCommand(rx_buf);
        rx_len = 0;
      }
    } else if (rx_len < (uint8_t)(sizeof(rx_buf) - 1)) {
      rx_buf[rx_len++] = c;
    }
  }
}

static void pollDemoButton() {
  int reading = digitalRead(PIN_DEMO_BTN);
  unsigned long now = millis();
  if (reading != last_btn_reading) {
    last_btn_edge_ms = now;
    last_btn_reading = reading;
  }
  if ((now - last_btn_edge_ms) >= BTN_DEBOUNCE_MS && reading != stable_btn_state) {
    stable_btn_state = reading;
    if (stable_btn_state == LOW) {
      uint8_t nxt = (uint8_t)((demo_mode + 1) % (NUM_DEMO_PRESETS + 1));
      setDemoMode(nxt);
    }
  }
}

static void pollInputs() {
  pollSerialFeedback();
  pollDemoButton();
}

void setup() {
  pinMode(PIN_ALARM_LED, OUTPUT);
  digitalWrite(PIN_ALARM_LED, LOW);
  pinMode(PIN_DEMO_BTN, INPUT_PULLUP);

  Serial.begin(SERIAL_BAUD);
  Wire.begin();
  Wire.setClock(100000);
#if defined(WIRE_HAS_TIMEOUT)
  Wire.setWireTimeout(3000, true);
#endif

  demo_mode = 0;
  demo_trigger_now = false;
  Serial.println(F("{\"status\":\"boot\",\"node\":\"vireon_uno_12v\"}"));
}

void loop() {
  float sum_vbus   = 0.0f;
  float sum_csm1   = 0.0f;
  float sum_csm2   = 0.0f;
  float sum_ina_i  = 0.0f;
  float sum_temp   = 0.0f;
  float didt_peak  = 0.0f;
  uint8_t dropouts = 0;

  demo_trigger_now = false;
  for (uint8_t i = 0; i < WINDOW_SAMPLES; ++i) {
    unsigned long t0 = millis();
    pollInputs();
    if (demo_trigger_now) {
      break;
    }

    if (demo_mode == 0) {
      float csm1 = readAcs712Amps(PIN_CSM1);
      float csm2 = readAcs712Amps(PIN_CSM2);
      float temp = readTempC();

      float ina_v = 0.0f;
      float ina_i = 0.0f;
      bool ina_ok = readIna219(INA1_ADDR, ina_v, ina_i);
      if (!ina_ok) {
        ina_ok = readIna219(INA2_ADDR, ina_v, ina_i);
      }
      if (!ina_ok) {
        ina_v = readAdcVolts(PIN_VBUS_FALLBACK) * VBUS_DIVIDER_GAIN;
        if (ina_v < 1.0f) {
          ina_v = 13.66f; // Fallback if A3 is unconnected during bench test
        }
        ina_i = 0.40f;
      }

      if ((csm1 < 0.08f && ina_v < 2.0f) || (csm1 < 0.12f && csm2 < 0.12f)) {
        dropouts++;
      }

      if (i > 0) {
        float didt = fabsf(csm1 - prev_csm1) / (SAMPLE_PERIOD_MS * 0.001f);
        if (didt > didt_peak) {
          didt_peak = didt;
        }
      }
      prev_csm1 = csm1;

      sum_vbus  += ina_v;
      sum_csm1  += csm1;
      sum_csm2  += csm2;
      sum_ina_i += ina_i;
      sum_temp  += temp;
    }

    while ((millis() - t0) < SAMPLE_PERIOD_MS) {
      pollInputs();
      if (demo_trigger_now) {
        break;
      }
    }
    if (demo_trigger_now) {
      break;
    }
  }

  if (demo_mode >= 1 && demo_mode <= NUM_DEMO_PRESETS) {
    emitTelemetryJson(DEMO_PRESETS[demo_mode - 1]);
    return;
  }

  // If a command switched back to LIVE mid-loop, collect a fresh full 40-sample window next loop().
  if (demo_trigger_now) {
    return;
  }

  float v_bus  = sum_vbus / WINDOW_SAMPLES;
  float csm1   = sum_csm1 / WINDOW_SAMPLES;
  float csm2   = sum_csm2 / WINDOW_SAMPLES;
  float ina_i  = sum_ina_i / WINDOW_SAMPLES;
  float temp_c = sum_temp / WINDOW_SAMPLES;

  float window_s = (WINDOW_SAMPLES * SAMPLE_PERIOD_MS) * 0.001f;
  float temp_slope = has_prev_win ? ((temp_c - prev_win_temp) / window_s) : 0.0f;
  prev_win_temp = temp_c;
  has_prev_win = true;

  float dropout_frac = (float)dropouts / (float)WINDOW_SAMPLES;
  float denom_i = (csm1 > 0.1f) ? csm1 : 0.1f;
  float r_ohm = v_bus / denom_i;

  TelemetrySample live_pkt = {
    "live",
    v_bus,
    csm1,
    csm2,
    ina_i,
    temp_c,
    temp_slope,
    didt_peak,
    dropout_frac,
    r_ohm
  };
  emitTelemetryJson(live_pkt);
}
