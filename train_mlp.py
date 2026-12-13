"""Train a fast scikit-learn MLP classifier on 42-D MediaPipe hand landmarks.

Usage:
    python train_mlp.py [--csv data/arsl_landmarks.csv] [--out models/arsl_mlp.joblib]
"""

from __future__ import annotations

import argparse
import csv
import os

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from landmarks_utils import DEFAULT_CSV_PATH, DEFAULT_MODEL_PATH, FEATURE_DIM


def load_csv(csv_path: str) -> tuple[np.ndarray, np.ndarray]:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Landmark CSV not found: {csv_path}")

    labels: list[str] = []
    features: list[list[float]] = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header or len(header) != FEATURE_DIM + 1:
            raise ValueError(f"Invalid CSV header in {csv_path}")
        for row in reader:
            if len(row) != FEATURE_DIM + 1:
                continue
            labels.append(row[0])
            features.append([float(v) for v in row[1:]])

    if not features:
        raise ValueError(f"No samples found in {csv_path}")
    return np.array(features, dtype=np.float32), np.array(labels, dtype=object)


def train_and_evaluate(csv_path: str, model_out: str) -> float:
    x, y = load_csv(csv_path)
    unique_classes = np.unique(y)
    print(f"Loaded {len(x)} samples across {len(unique_classes)} classes.")

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, stratify=y, random_state=42
    )

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=(128, 64),
                    activation="relu",
                    solver="adam",
                    alpha=1e-4,
                    batch_size=64,
                    learning_rate_init=1e-3,
                    max_iter=300,
                    early_stopping=False,
                    random_state=42,
                ),
            ),
        ]
    )

    pipeline.fit(x_train, y_train)
    y_pred = pipeline.predict(x_test)
    acc = float(accuracy_score(y_test, y_pred))

    print(f"\nTest Accuracy: {acc * 100:.2f}%\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))
    print("Confusion Matrix (rows=true, cols=pred):")
    print("Classes:", list(pipeline.classes_))
    print(confusion_matrix(y_test, y_pred, labels=pipeline.classes_))

    os.makedirs(os.path.dirname(os.path.abspath(model_out)), exist_ok=True)
    joblib.dump(pipeline, model_out)
    print(f"\nSaved trained MLP model -> {model_out}")
    return acc


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MLP classifier on 42-D ArSL landmarks.")
    parser.add_argument("--csv", type=str, default=DEFAULT_CSV_PATH, help="Input CSV path.")
    parser.add_argument("--out", type=str, default=DEFAULT_MODEL_PATH, help="Output model path.")
    args = parser.parse_args()
    train_and_evaluate(args.csv, args.out)


if __name__ == "__main__":
    main()
