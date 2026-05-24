"""Audio preprocessing utilities for cetacean acoustic detection."""

from __future__ import annotations

import argparse
from pathlib import Path
import librosa
import soundfile as sf


TARGET_SR = 16_000
VOLUME_FACTOR = 1.8
CHUNK_DURATION_SEC = 1.0


def load_audio(path: str | Path, target_sr: int = TARGET_SR):
    """Load audio and resample to target sample rate."""
    audio, sr = librosa.load(path, sr=target_sr, mono=True)
    return audio, sr


def normalize_volume(audio, factor: float = VOLUME_FACTOR):
    """Apply fixed-gain volume normalization."""
    return audio * factor


def split_into_chunks(audio, sr: int, chunk_duration: float = CHUNK_DURATION_SEC):
    """Split audio into fixed-length chunks."""
    chunk_size = int(sr * chunk_duration)
    chunks = []
    for start in range(0, len(audio), chunk_size):
        chunk = audio[start:start + chunk_size]
        if len(chunk) == chunk_size:
            chunks.append(chunk)
    return chunks


def pitch_shift(audio, sr: int, n_steps: float):
    """Apply pitch shift augmentation."""
    return librosa.effects.pitch_shift(y=audio, sr=sr, n_steps=n_steps)


def preprocess_file(input_path: Path, output_dir: Path, label: str, augment: bool = False):
    """Preprocess one WAV file and save 1-second chunks."""
    output_dir.mkdir(parents=True, exist_ok=True)

    audio, sr = load_audio(input_path)
    audio = normalize_volume(audio)
    chunks = split_into_chunks(audio, sr)

    for idx, chunk in enumerate(chunks):
        out_name = f"{input_path.stem}_chunk_{idx:03d}.wav"
        sf.write(output_dir / label / out_name, chunk, sr)

        if augment:
            aug = pitch_shift(chunk, sr, n_steps=2)
            aug_name = f"{input_path.stem}_chunk_{idx:03d}_pitch_plus2.wav"
            sf.write(output_dir / label / aug_name, aug, sr)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True, help="Directory with class subfolders.")
    parser.add_argument("--output_dir", required=True, help="Output directory for processed chunks.")
    parser.add_argument("--augment", action="store_true")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    for class_dir in input_dir.iterdir():
        if not class_dir.is_dir():
            continue
        label = class_dir.name.lower().replace(" ", "_")
        (output_dir / label).mkdir(parents=True, exist_ok=True)

        for wav_file in class_dir.glob("*.wav"):
            preprocess_file(wav_file, output_dir, label, augment=args.augment)


if __name__ == "__main__":
    main()
