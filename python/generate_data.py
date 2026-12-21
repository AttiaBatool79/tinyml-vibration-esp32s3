"""Generate simulated MPU6050 vibration data for three fan states.

Each session is a few seconds of 3-axis acceleration (in g) sampled at
SAMPLE_RATE_HZ. The output CSV has one row per sample.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SAMPLE_RATE_HZ = 200
LABELS = ["off", "normal", "imbalance"]


def make_session(label: str, duration_s: float, rng: np.random.Generator) -> np.ndarray:
    """Return an (n, 3) array of ax, ay, az in g for one recording."""
    n = int(duration_s * SAMPLE_RATE_HZ)
    t = np.arange(n) / SAMPLE_RATE_HZ

    # Gravity on Z, with a small random tilt of the sensor
    gravity = np.array([0.0, 0.0, 1.0]) + rng.normal(0.0, 0.03, 3)
    noise = rng.normal(0.0, 0.01, (n, 3))
    vibration = np.zeros((n, 3))

    if label != "off":
        freq_hz = rng.uniform(15.0, 25.0)          # fan rotation speed
        phase = rng.uniform(0.0, 2 * np.pi, 3)
        if label == "normal":
            amp = rng.uniform(0.01, 0.04, 3)       # small vibration
            harmonic = 0.0
        else:  # imbalance
            amp = rng.uniform(0.08, 0.20, 3)       # strong vibration
            harmonic = rng.uniform(0.3, 0.6)       # extra 2x component
        for axis in range(3):
            w = 2 * np.pi * freq_hz * t + phase[axis]
            vibration[:, axis] = amp[axis] * (np.sin(w) + harmonic * np.sin(2 * w))
        noise *= 2.0                               # a running motor adds noise

    return gravity + vibration + noise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sessions", type=int, default=40, help="sessions per label")
    parser.add_argument("--duration", type=float, default=5.0, help="seconds per session")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("data/raw_vibration.csv"))
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    frames = []
    session_id = 0
    for label in LABELS:
        for _ in range(args.sessions):
            accel = make_session(label, args.duration, rng)
            t_ms = np.arange(len(accel)) * 1000 // SAMPLE_RATE_HZ
            frames.append(pd.DataFrame({
                "session": session_id,
                "label": label,
                "t_ms": t_ms,
                "ax": accel[:, 0],
                "ay": accel[:, 1],
                "az": accel[:, 2],
            }))
            session_id += 1

    df = pd.concat(frames, ignore_index=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False, float_format="%.5f")
    print(f"Saved {len(df)} samples, {session_id} sessions -> {args.out}")
    print(df.groupby("label")["session"].nunique().rename("sessions"))


if __name__ == "__main__":
    main()