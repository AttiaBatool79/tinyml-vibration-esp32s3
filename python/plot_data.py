"""Plot one second of each label from the raw dataset."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

DATA_PATH = Path("data/raw_vibration.csv")
OUT_PATH = Path("docs/sample_signals.png")
SAMPLE_RATE_HZ = 200


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    labels = ["off", "normal", "imbalance"]
    fig, axes = plt.subplots(len(labels), 1, figsize=(9, 7), sharex=True, sharey=True)

    for ax, label in zip(axes, labels):
        session = df[df["label"] == label]["session"].iloc[0]
        one = df[df["session"] == session].head(SAMPLE_RATE_HZ)
        for col in ["ax", "ay", "az"]:
            ax.plot(one["t_ms"], one[col], label=col, linewidth=1)
        ax.set_title(label)
        ax.set_ylabel("accel (g)")
        ax.grid(True, alpha=0.3)

    axes[0].legend(loc="upper right")
    axes[-1].set_xlabel("time (ms)")
    fig.tight_layout()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=120)
    print(f"Saved plot -> {OUT_PATH}")
    plt.show()


if __name__ == "__main__":
    main()