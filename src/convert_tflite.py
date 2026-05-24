"""Convert a Keras model to TensorFlow Lite."""

from __future__ import annotations

import argparse
from pathlib import Path
import tensorflow as tf


def convert_float32(model_path: str, output_path: str):
    model = tf.keras.models.load_model(model_path)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_bytes(tflite_model)


def convert_int8_dynamic_range(model_path: str, output_path: str):
    model = tf.keras.models.load_model(model_path)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_bytes(tflite_model)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--int8", action="store_true", help="Use dynamic-range quantization.")
    args = parser.parse_args()

    if args.int8:
        convert_int8_dynamic_range(args.model_path, args.output_path)
    else:
        convert_float32(args.model_path, args.output_path)

    size_kb = Path(args.output_path).stat().st_size / 1024
    print(f"Saved {args.output_path} ({size_kb:.2f} KB)")


if __name__ == "__main__":
    main()
