"""Training entry point.

This script is a clean template. Adapt `load_dataset()` to your local processed dataset.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import librosa

from preprocessing import load_audio
from features import extract_mfcc, add_channel_dimension
from models import build_2d_cnn


CLASS_NAMES = ["cetaceans", "no_cetaceans"]


def load_dataset(data_dir: str | Path):
    """Load WAV files from class folders and extract MFCC features."""
    data_dir = Path(data_dir)
    X, y = [], []

    for label_id, class_name in enumerate(CLASS_NAMES):
        class_dir = data_dir / class_name
        for wav_path in class_dir.glob("*.wav"):
            audio, sr = load_audio(wav_path)
            mfcc = extract_mfcc(audio, sr=sr)
            X.append(add_channel_dimension(mfcc))
            y.append(label_id)

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--model_out", default="models/best_model.h5")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()

    X, y = load_dataset(args.data_dir)
    model = build_2d_cnn(input_shape=X.shape[1:])
    model.summary()

    model.fit(X, y, epochs=args.epochs, batch_size=args.batch_size, validation_split=0.2)
    Path(args.model_out).parent.mkdir(parents=True, exist_ok=True)
    model.save(args.model_out)


if __name__ == "__main__":
    main()
