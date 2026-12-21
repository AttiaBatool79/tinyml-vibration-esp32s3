# TinyML Vibration Fault Detector (ESP32-S3)

An end-to-end **Edge AI** pipeline that classifies machine vibration as **Normal**, **Imbalance** or **Off** with a small neural network designed to run **on the microcontroller itself**, with no cloud needed.

> **Current status:** the pipeline is trained and validated on **simulated** MPU6050-style vibration data. The ESP32-S3 firmware (feature extraction + TensorFlow Lite Micro inference) is written and builds with ESP-IDF. Testing on real hardware with a real IMU is the next step (see [Roadmap](#roadmap)).

---

## Problem

Motors, pumps and fans usually change how they vibrate before they fail. An imbalance or a worn bearing shows up as stronger vibration and new frequency components. Monitoring this usually needs expensive equipment or a cloud connection.

## Approach

A low-cost sensor node that:

1. Reads 3-axis acceleration (MPU6050 over I2C, 200 Hz)
2. Extracts compact features from 1-second windows
3. Runs a quantized neural network **on the ESP32-S3** with TensorFlow Lite Micro
4. Reports the machine state (planned: OLED, LED/buzzer alarm and MQTT)

## Pipeline

```mermaid
flowchart LR
    A[3-axis vibration<br/>200 Hz] --> B[1 s windows<br/>50% overlap]
    B --> C[Features<br/>RMS, peak-to-peak,<br/>FFT band energy]
    C --> D[Dense NN<br/>24-16-8-3]
    D --> E[int8 TFLite<br/>3.7 KB]
    E --> F[ESP32-S3<br/>TFLite Micro]
    F --> G[Normal / Imbalance / Off]
```

### Features (24 per window)

For each axis (X, Y, Z), after removing the mean (gravity and sensor tilt):

| Feature | Meaning |
| --- | --- |
| RMS | Overall vibration strength |
| Peak-to-peak | Max minus min of the signal |
| FFT band energy (log10) | Energy in 0-10, 10-20, 20-30, 30-40, 40-60 and 60-100 Hz |

These features are cheap to compute on a microcontroller, and the C++ implementation in the firmware mirrors the Python one.

### Simulated data

`python/generate_data.py` creates MPU6050-style recordings (in g):

- **Off:** gravity plus sensor noise
- **Normal:** small vibration at the fan rotation frequency (15-25 Hz)
- **Imbalance:** stronger vibration plus a 2x harmonic, as seen in real imbalanced rotors

![Sample signals](docs/sample_signals.png)

## Results (simulated data)

| Item | Value |
| --- | --- |
| Dataset | 120 sessions (40 per class), 1,080 windows |
| Train / test split | By session (no window of a test session is used for training) |
| Test windows | 270 |
| Model | Dense 24-16-8-3, 563 parameters |
| Float32 test accuracy | 100% |
| **int8 test accuracy** | **100%** |
| **int8 model size** | **3,736 bytes** |

**Note:** 100% accuracy is expected on clean simulated data. Real sensor data will be noisier, so real-hardware accuracy will be measured and reported separately.

## Repository structure

```
python/
  generate_data.py        Simulated vibration data
  plot_data.py            Plot sample signals
  features.py             Windowing and feature extraction
  train.py                Training with a session-based split
  convert.py              int8 quantization and C export
  export_test_windows.py  Test windows for the firmware self-test
models/
  vibration_model.keras         Trained float model
  vibration_model_int8.tflite   Quantized model
  normalization.json            Feature mean / std
firmware/                 ESP-IDF project (ESP32-S3)
  main/main.cc            TFLite Micro self-test
  main/features.cc        C++ port of the feature extraction
  main/model_data.cc      Model as a C array (generated)
  main/feature_config.h   Normalization and labels (generated)
  main/test_windows.h     Test windows (generated)
docs/
  sample_signals.png
```

## How to run

### 1. Python pipeline

Requires Python 3.10-3.12.

```bash
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python python/generate_data.py
python python/plot_data.py
python python/features.py
python python/train.py
python python/convert.py
python python/export_test_windows.py
```

### 2. Firmware (ESP-IDF 5.x)

```bash
cd firmware
idf.py set-target esp32s3
idf.py build
idf.py -p <PORT> flash monitor
```

The firmware runs a self-test on stored windows: it computes features in C++, compares them with the Python features, runs int8 inference and prints the prediction and timing.

## Roadmap

- [x] Simulated MPU6050-style dataset
- [x] Feature extraction (RMS, peak-to-peak, FFT bands)
- [x] Neural network training with a session-based split
- [x] Full int8 quantization and C array export
- [x] ESP-IDF firmware with TFLite Micro (builds for ESP32-S3)
- [ ] On-device self-test on an ESP32-S3 dev board
- [ ] MPU6050 I2C driver and live 200 Hz sampling
- [ ] Collect and train on real fan vibration data
- [ ] OLED display, LED/buzzer alarm and MQTT reporting
- [ ] Faster FFT with esp-dsp

## Tech stack

Python, NumPy, pandas, scikit-learn, TensorFlow / Keras, TensorFlow Lite, C++, ESP-IDF, FreeRTOS, TensorFlow Lite Micro, ESP32-S3

## Author

Attia Batool, Embedded Systems Engineer
[GitHub](https://github.com/AttiaBatool79) · [LinkedIn](https://www.linkedin.com/in/attia-batool-engineer)