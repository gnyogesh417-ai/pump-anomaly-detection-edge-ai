#include <Arduino.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#include <TensorFlowLite_ESP32.h>
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "model_data.h"

static_assert(N_FEATURES == 3, "ESP32 firmware expects the 3-feature 'deck' profile.");

// Set SIMULATION to 1 to replay built-in sensor samples without physical hardware.
// Set SIMULATION to 0 when wired to real pump sensors on an ESP32 dev board.
#ifndef SIMULATION
#define SIMULATION 1
#endif

// GPIO pin assignments (ESP32 DevKit v1)
constexpr int PIN_LED = 2;       // On-board LED (blinks on Warning, solid on Alert)
constexpr int PIN_BUZZER = 25;   // Active buzzer output (HIGH during Alert)

constexpr int PIN_VIBRATION_ADC = 34;
constexpr int PIN_CURRENT_ADC = 35;
constexpr int PIN_TEMP_ADC = 32;

constexpr unsigned long SAMPLE_INTERVAL_MS = 1000UL;
constexpr int kTensorArenaSize = 24 * 1024;

// TFLite Micro runtime state
alignas(16) static uint8_t tensor_arena[kTensorArenaSize];
static tflite::MicroErrorReporter micro_error_reporter;
static tflite::ErrorReporter* error_reporter = &micro_error_reporter;
static const tflite::Model* tfl_model = nullptr;
static tflite::MicroInterpreter* interpreter = nullptr;
static TfLiteTensor* input_tensor = nullptr;
static TfLiteTensor* output_tensor = nullptr;

// Consecutive-reading alarm counter
static int consecutive_anomalies = 0;
static unsigned long last_sample_ms = 0;

#if SIMULATION
// Built-in replay sequence matching deck feature order:
// {Accelerometer1RMS, Current, Temperature}
static const float kSimReadings[][N_FEATURES] = {
    {0.0271f, 0.9620f, 69.20f},
    {0.0274f, 0.9710f, 69.35f},
    {0.0273f, 0.9650f, 69.40f},
    {0.0276f, 0.9580f, 69.50f},
    {0.0275f, 0.9610f, 69.45f},
    // Elevated drift (Warning band)
    {0.0850f, 1.5500f, 75.50f},
    {0.0920f, 1.6200f, 76.10f},
    // Sustained fault readings (Anomaly band -> triggers alert after K_CONSECUTIVE)
    {0.2400f, 3.1000f, 92.50f},
    {0.2550f, 3.2500f, 93.10f},
    {0.2600f, 3.3000f, 94.00f},
    {0.2700f, 3.4000f, 94.80f},
    {0.2650f, 3.3500f, 95.20f},
    {0.2580f, 3.2800f, 95.00f},
    // Recovery back to normal
    {0.0274f, 0.9640f, 69.30f},
    {0.0272f, 0.9600f, 69.25f},
};
static constexpr size_t kNumSimReadings =
    sizeof(kSimReadings) / sizeof(kSimReadings[0]);
static size_t sim_cursor = 0;
#endif

// --- Sensor Abstraction Functions (one small function per sensor) ---

float readVibrationRms() {
#if SIMULATION
  return kSimReadings[sim_cursor][0];
#else
  // Placeholder ADC scaling for analog vibration RMS sensor on PIN_VIBRATION_ADC.
  int raw = analogRead(PIN_VIBRATION_ADC);
  return (static_cast<float>(raw) / 4095.0f) * 0.5f;
#endif
}

float readCurrentAmps() {
#if SIMULATION
  return kSimReadings[sim_cursor][1];
#else
  // Placeholder ADC scaling for current transducer (e.g., ACS712 / SCT-013).
  int raw = analogRead(PIN_CURRENT_ADC);
  return (static_cast<float>(raw) / 4095.0f) * 20.0f;
#endif
}

float readTemperatureC() {
#if SIMULATION
  return kSimReadings[sim_cursor][2];
#else
  // Placeholder ADC scaling for motor temperature sensor (e.g., NTC / LM35).
  int raw = analogRead(PIN_TEMP_ADC);
  return (static_cast<float>(raw) / 4095.0f) * 120.0f;
#endif
}

// --- Scoring & Band Helpers (mirrors src/scoring.py) ---

float errorToScore(float err) {
  if (err <= 0.0f) {
    return 0.0f;
  }
  if (err <= T_LOW) {
    return 30.0f * (err / T_LOW);
  }
  if (err <= T_HIGH) {
    return 30.0f + 40.0f * ((err - T_LOW) / (T_HIGH - T_LOW));
  }
  if (err <= T_MAX) {
    return 70.0f + 30.0f * ((err - T_HIGH) / (T_MAX - T_HIGH));
  }
  return 100.0f;
}

const char* scoreToBand(float score) {
  if (score <= 30.0f) {
    return "Normal";
  }
  if (score <= 70.0f) {
    return "Warning";
  }
  return "Anomaly";
}

void updateOutputs(const char* band, bool alert) {
  if (alert) {
    digitalWrite(PIN_LED, HIGH);
    digitalWrite(PIN_BUZZER, HIGH);
  } else if (strcmp(band, "Warning") == 0) {
    digitalWrite(PIN_LED, (millis() / 500UL) % 2 == 0 ? HIGH : LOW);
    digitalWrite(PIN_BUZZER, LOW);
  } else {
    digitalWrite(PIN_LED, LOW);
    digitalWrite(PIN_BUZZER, LOW);
  }
}

void setup() {
  Serial.begin(115200);
  pinMode(PIN_LED, OUTPUT);
  pinMode(PIN_BUZZER, OUTPUT);
  digitalWrite(PIN_LED, LOW);
  digitalWrite(PIN_BUZZER, LOW);

  tfl_model = tflite::GetModel(g_model);
  if (tfl_model->version() != TFLITE_SCHEMA_VERSION) {
    error_reporter->Report("Model schema version %d != supported %d",
                           tfl_model->version(), TFLITE_SCHEMA_VERSION);
    while (true) {
      delay(1000);
    }
  }

  // Register exact operators present in pump_ensemble.tflite
  static tflite::MicroMutableOpResolver<5> resolver;
  resolver.AddFullyConnected();
  resolver.AddSub();
  resolver.AddMul();
  resolver.AddAdd();
  resolver.AddMean();

  static tflite::MicroInterpreter static_interpreter(
      tfl_model, resolver, tensor_arena, kTensorArenaSize, error_reporter);
  interpreter = &static_interpreter;

  if (interpreter->AllocateTensors() != kTfLiteOk) {
    error_reporter->Report("AllocateTensors() failed");
    while (true) {
      delay(1000);
    }
  }

  input_tensor = interpreter->input(0);
  output_tensor = interpreter->output(0);
  last_sample_ms = millis();
}

void loop() {
  unsigned long now = millis();
  if (now - last_sample_ms < SAMPLE_INTERVAL_MS) {
    return;
  }
  last_sample_ms = now;

  // 1. Read raw sensors in config order: Accelerometer1RMS, Current, Temperature
  float raw[N_FEATURES];
  raw[0] = readVibrationRms();
  raw[1] = readCurrentAmps();
  raw[2] = readTemperatureC();

#if SIMULATION
  sim_cursor = (sim_cursor + 1) % kNumSimReadings;
#endif

  // 2. Standardize with FEATURE_MEAN and FEATURE_SCALE
  for (int i = 0; i < N_FEATURES; ++i) {
    input_tensor->data.f[i] = (raw[i] - FEATURE_MEAN[i]) / FEATURE_SCALE[i];
  }

  // 3. Run TFLite Micro inference (outputs averaged ensemble MSE)
  if (interpreter->Invoke() != kTfLiteOk) {
    error_reporter->Report("Invoke() failed");
    return;
  }
  float mse = output_tensor->data.f[0];

  // 4. Map to 0-100% score, risk band, and K_CONSECUTIVE alert rule
  float score = errorToScore(mse);
  const char* band = scoreToBand(score);
  if (strcmp(band, "Anomaly") == 0) {
    consecutive_anomalies++;
  } else {
    consecutive_anomalies = 0;
  }
  bool alert = (consecutive_anomalies >= K_CONSECUTIVE);

  // 5. Drive actuators and print CSV telemetry: "score,band,alert"
  updateOutputs(band, alert);
  Serial.print(score, 2);
  Serial.print(",");
  Serial.print(band);
  Serial.print(",");
  Serial.println(alert ? 1 : 0);
}
