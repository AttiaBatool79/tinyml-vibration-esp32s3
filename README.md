# TinyML Vibration Fault Detector (ESP32-S3)

On-device machine health monitor: classifies vibration as **Normal**, **Imbalance** or **Off** using a small neural network running on an ESP32-S3 with TensorFlow Lite Micro.

## Pipeline
1. Collect 3-axis vibration data (MPU6050, simulated for now)
2. Extract features from 1-second windows
3. Train a neural network in Python (TensorFlow/Keras)
4. Quantize to int8 TensorFlow Lite
5. Deploy on ESP32-S3 with TFLite Micro and publish results over MQTT

## Structure
- `python/`: data generation, feature extraction, training
- `data/`: datasets (CSV)
- `models/`: trained and quantized models
- `firmware/`: ESP-IDF firmware
## Sample signals (simulated)
![Sample signals](docs/sample_signals.png)

## Status
Work in progress.