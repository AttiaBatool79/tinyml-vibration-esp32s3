"""Turn raw vibration samples into feature windows.

The same feature steps will later be written in C++ on the ESP32-S3,
so they are kept simple: RMS, peak-to-peak and FFT band energies.
"""
from pathlib import Path

import numpy as np
import pandas as pd

SAMPLE_RATE_HZ = 200
WINDOW_SIZE = 200          # 1 second
HOP_SIZE = 100             # 50% overlap
AXES = ["ax", "ay", "az"]
BANDS_HZ = [(0, 10), (10, 20), (20, 30), (30, 40), (40, 60), (60, 100)]

RAW_PATH = Path("data/raw_vibration.csv")
OUT_PATH = Path("data/features.csv")

_FREQS = np.fft.rfftfreq(WINDOW_SIZE, d=1.0 / SAMPLE_RATE_HZ)
_HANN = np.hanning(WINDOW_SIZE)


def feature_names() -> list[str]:
    names = []
    for axis in AXES:
        names += [f"{axis}_rms", f"{axis}_p2p"]
        names += [f"{axis}_band_{lo}_{hi}" for lo, hi in BANDS_HZ]
    return names


def extract_features(window: np.ndarray) -> np.ndarray:
    """window: (WINDOW_SIZE, 3) array in g. Returns a 1-D feature vector."""
    feats = []
    for axis in range(window.shape[1]):
        x = window[:, axis] - window[:, axis].mean()   # remove gravity / tilt
        feats.append(np.sqrt(np.mean(x ** 2)))         # RMS
        feats.append(x.max() - x.min())                # peak-to-peak

        power = np.abs(np.fft.rfft(x * _HANN)) ** 2 / WINDOW_SIZE
        for lo, hi in BANDS_HZ:
            band = (_FREQS >= lo) & (_FREQS < hi)
            feats.append(np.log10(power[band].sum() + 1e-6))
    return np.array(feats, dtype=np.float32)


def main() -> None:
    df = pd.read_csv(RAW_PATH)
    rows = []
    for session, group in df.groupby("session"):
        label = group["label"].iloc[0]
        samples = group[AXES].to_numpy()
        for start in range(0, len(samples) - WINDOW_SIZE + 1, HOP_SIZE):
            window = samples[start:start + WINDOW_SIZE]
            rows.append([session, label, *extract_features(window)])

    out = pd.DataFrame(rows, columns=["session", "label", *feature_names()])
    out.to_csv(OUT_PATH, index=False, float_format="%.5f")
    print(f"Saved {len(out)} windows x {len(feature_names())} features -> {OUT_PATH}")
    print(out.groupby("label")[["ax_rms", "ay_rms", "az_rms"]].mean().round(4))


if __name__ == "__main__":
    main()