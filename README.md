# Edge-AI Real-Time Anomaly Detection for Household Water Pump Motors

Lightweight TensorFlow / TFLite autoencoder-ensemble pipeline trained on the **SKAB (Skoltech Anomaly Benchmark)** dataset to detect pump motor faults in real time and export directly to an ESP32 microcontroller.

## Pipeline Overview

```text
Sensor Readings (1 Hz)
  -> Physical Plausibility & NaN Cleaning (Current: 0.1–20 A, Voltage: 100–300 V)
  -> Standard Scaling (fitted on training normal rows only)
  -> Autoencoder Ensemble (6 x MLP: D -> 8 -> 2 -> 8 -> D, averaged MSE)
  -> Piecewise Score Mapping (0–100%)
  -> Risk Bands: Normal (0–30), Warning (31–70), Anomaly (71–100)
  -> Alert Trigger (K = 5 consecutive Anomaly readings)
```

Two feature profiles are supported via `--profile`:
- **`deck`** *(default, 3 sensors)*: `Accelerometer1RMS`, `Current`, `Temperature`
- **`full`** *(5 sensors)*: `Accelerometer1RMS`, `Accelerometer2RMS`, `Current`, `Temperature`, `Volume Flow RateRMS`

## Setup & Commands (Run from Project Root)

1. **Create virtual environment and install dependencies** (Python 3.11 / 3.12 recommended; tested with Python 3.14 + TensorFlow 2.22):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Run unit tests**:
   ```powershell
   python -m pytest -q
   ```

3. **Inspect raw SKAB dataset summary**:
   ```powershell
   python -m src.data_loader
   ```

4. **Train and calibrate autoencoder ensembles**:
   ```powershell
   python -m src.train --profile full
   python -m src.train --profile deck
   ```

5. **Evaluate on held-out test files (vs. Isolation Forest baseline)**:
   ```powershell
   python -m src.evaluate --profile full
   python -m src.evaluate --profile deck
   ```

6. **Export TFLite model & ESP32 C header (`firmware/esp32/model_data.h`)**:
   ```powershell
   python -m src.export_tflite --profile deck
   ```

7. **Simulate a real-time sensor stream**:
   ```powershell
   python -m src.simulate_stream --profile deck --file valve1/1.csv --log results/deck/sim_log.csv
   ```

8. **Open the static replay dashboard**:
   Open `dashboard/index.html` directly in any browser (no server required), click **Choose CSV Log**, select `results/deck/sim_log.csv`, and press **Play**.

9. **Build ESP32 firmware (PlatformIO)**:
   ```powershell
   cd firmware/esp32
   pio run
   ```
   - Toggle `#define SIMULATION 1` (built-in replay array) vs. `0` (ADC reads via `readVibrationRms()`, `readCurrentAmps()`, `readTemperatureC()`) in `firmware/esp32/src/main.cpp`.
   - Serial telemetry format at 115200 baud: `score,band,alert`.

## Verification Status & Unverified Firmware Notes

- **Verified:** Python unit tests (`pytest`), dataset loading, `full` & `deck` training/evaluation, `pump_ensemble.tflite` numerical verification (`max abs diff = 4.47e-08`), and `results/deck/sim_log.csv` generation (1,145 rows).
- **Not Browser-Tested / Not Compiled:**
  - **Dashboard (`dashboard/index.html`):** Static self-contained HTML/JS/CSS verified on disk against `results/deck/sim_log.csv` schema, but live Chrome playback was not run here because Chrome remote debugging (`DevToolsActivePort`) was unavailable. Open `dashboard/index.html` in a browser and select `results/deck/sim_log.csv` to replay.
  - **ESP32 Firmware (`firmware/esp32/`):** PlatformIO (`pio`) and ESP32 toolchains are not installed in this environment, so `firmware/esp32/src/main.cpp` has **not been compiled or run on an ESP32**. Before flashing:
  1. Run `pio run` inside `firmware/esp32/` to verify `tanakamasayuki/TensorFlowLite_ESP32` header paths and operator resolver compatibility (`FULLY_CONNECTED`, `SUB`, `MUL`, `ADD`, `MEAN`).
  2. Replace the placeholder ADC scaling in `readVibrationRms()`, `readCurrentAmps()`, and `readTemperatureC()` with calibration curves matching your chosen physical sensors.
  3. Confirm `kTensorArenaSize` (24 KB) and GPIO pins (`PIN_LED=2`, `PIN_BUZZER=25`, ADC pins `34/35/32`) match your wiring.

## Folder Guide

| Folder / File | Purpose |
| :--- | :--- |
| `src/` | Modular ML pipeline (`config`, `data_loader`, `preprocessing`, `model`, `train`, `scoring`, `evaluate`, `export_tflite`, `simulate_stream`) |
| `tests/` | `pytest` unit tests for scoring, bands, and alarm persistence |
| `data/raw/SKAB/` | Raw SKAB CSV files (read-only, git-ignored) |
| `data/processed/` | Reserved for derived datasets (git-ignored) |
| `models/<profile>/` | Saved splits, `preproc.json`, `thresholds.json`, `.keras` models, and `pump_ensemble.tflite` |
| `results/<profile>/` | Evaluation `metrics.csv`, `per_file.csv`, stream logs, and `figures/*.png` |
| `firmware/esp32/` | PlatformIO ESP32 project (`platformio.ini`, `src/main.cpp`, and exported `model_data.h`) |
| `dashboard/` | Self-contained static HTML/JS/CSS replay dashboard (`index.html`) |
| `notebooks/` | Placeholder for exploratory notebooks |
| `docs/` | Placeholder for project documentation |
