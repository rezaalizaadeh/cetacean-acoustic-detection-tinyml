"""Feature extraction utilities."""

from __future__ import annotations

import numpy as np
import librosa


def extract_mfcc(
    audio,
    sr: int = 16_000,
    n_mfcc: int = 20,
    frame_length: int = 256,
    hop_length: int = 128,
):
    """Extract MFCC features."""
    return librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=n_mfcc,
        n_fft=frame_length,
        hop_length=hop_length,
    )


def extract_mel_spectrogram(
    audio,
    sr: int = 16_000,
    n_mels: int = 128,
    frame_length: int = 256,
    hop_length: int = 128,
):
    """Extract log-scaled Mel spectrogram."""
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_fft=frame_length,
        hop_length=hop_length,
        n_mels=n_mels,
    )
    return librosa.power_to_db(mel, ref=np.max)


def add_channel_dimension(features):
    """Convert 2D feature matrix to CNN input shape."""
    return np.expand_dims(features, axis=-1)
