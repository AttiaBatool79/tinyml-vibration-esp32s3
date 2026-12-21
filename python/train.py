"""Train a small neural network on the vibration features.

Windows from the same session never appear in both train and test,
so the test accuracy is honest (no data leakage).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit

from features import feature_names

FEATURES_PATH = Path("data/features.csv")
MODEL_DIR = Path("models")
LABELS = ["off", "normal", "imbalance"]
SEED = 42


def build_model(num_features: int) -> tf.keras.Model:
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(num_features,)),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(8, activation="relu"),
        tf.keras.layers.Dense(len(LABELS), activation="softmax"),
    ])
    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def main() -> None:
    np.random.seed(SEED)
    tf.random.set_seed(SEED)

    df = pd.read_csv(FEATURES_PATH)
    x = df[feature_names()].to_numpy(dtype=np.float32)
    y = df["label"].map({name: i for i, name in enumerate(LABELS)}).to_numpy()
    groups = df["session"].to_numpy()

    # Split by session: 75% of sessions for training, 25% for testing
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED)
    train_idx, test_idx = next(splitter.split(x, y, groups))
    x_train, y_train = x[train_idx], y[train_idx]
    x_test, y_test = x[test_idx], y[test_idx]

    # Normalize with training statistics only
    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0) + 1e-6
    x_train = (x_train - mean) / std
    x_test = (x_test - mean) / std

    # Shuffle training rows so the validation split mixes all labels
    order = np.random.permutation(len(x_train))
    x_train, y_train = x_train[order], y_train[order]

    model = build_model(x.shape[1])
    model.summary()
    model.fit(x_train, y_train, validation_split=0.2,
              epochs=40, batch_size=32, verbose=2)

    loss, acc = model.evaluate(x_test, y_test, verbose=0)
    pred = model.predict(x_test, verbose=0).argmax(axis=1)
    print(f"\nTest accuracy: {acc:.3f}  (loss {loss:.3f})")
    print("Confusion matrix (rows = true, cols = predicted):")
    print(LABELS)
    print(confusion_matrix(y_test, pred))
    print(classification_report(y_test, pred, target_names=LABELS, digits=3))

    MODEL_DIR.mkdir(exist_ok=True)
    model.save(MODEL_DIR / "vibration_model.keras")
    with open(MODEL_DIR / "normalization.json", "w") as f:
        json.dump({"labels": LABELS,
                   "features": feature_names(),
                   "mean": mean.tolist(),
                   "std": std.tolist()}, f, indent=2)
    print(f"Saved model and normalization -> {MODEL_DIR}/")


if __name__ == "__main__":
    main()