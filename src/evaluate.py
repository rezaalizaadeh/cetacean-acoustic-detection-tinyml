"""Evaluate a trained Keras model on a processed test set."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from train import load_dataset, CLASS_NAMES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--output_json", default="results/metrics/classification_report.json")
    args = parser.parse_args()

    model = tf.keras.models.load_model(args.model_path)
    X, y_true = load_dataset(args.data_dir)

    probs = model.predict(X)
    y_pred = np.argmax(probs, axis=1)

    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES, output_dict=True)
    cm = confusion_matrix(y_true, y_pred).tolist()

    output = {"classification_report": report, "confusion_matrix": cm}
    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_json).write_text(json.dumps(output, indent=2))

    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))
    print("Confusion matrix:")
    print(cm)


if __name__ == "__main__":
    main()
