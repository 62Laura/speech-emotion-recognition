"""
preprocessing.py
-----------------
Turns raw speech .wav files into fixed-size mel-spectrogram arrays that a CNN
can train on, and provides the dataset-loading utilities used by the
training notebook, the API, and the retraining trigger.

Why a mel-spectrogram?
A raw audio file is just a 1-D wave of amplitude values over time -- a CNN
has no way to "see" pitch or tone in that. A mel-spectrogram converts the
wave into a 2-D image: time on the x-axis, frequency (on the mel scale,
which mimics human pitch perception) on the y-axis, and brightness = how
loud that frequency is at that moment. That turns audio classification into
an image classification problem, which CNNs are very good at.
"""

import os
import numpy as np
import librosa

# ---- Fixed pipeline constants ----------------------------------------
# These MUST stay identical between training and inference (prediction),
# otherwise the model receives data shaped differently than it learned on.
SAMPLE_RATE = 22050          # Hz -- all clips are resampled to this rate
DURATION = 3.0                # seconds -- all clips are padded/truncated to this
N_MELS = 128                  # number of mel frequency bands (image height)
HOP_LENGTH = 512               # samples between successive frames (controls image width)
N_FFT = 2048                   # FFT window size for the spectrogram

SAMPLES_PER_CLIP = int(SAMPLE_RATE * DURATION)

EMOTION_LABELS = [
    "angry", "disgust", "fear", "happy",
    "neutral", "pleasant_surprise", "sad",
]


def load_audio(filepath, sample_rate=SAMPLE_RATE, duration=DURATION):
    """Load a wav file, resample it, and force it to a fixed length.

    Real recordings are never exactly the same length. We standardize by:
    - padding short clips with silence (zeros)
    - truncating long clips
    This guarantees every clip becomes the same shape once turned into a
    spectrogram, which a neural network requires (fixed input size).
    """
    signal, _ = librosa.load(filepath, sr=sample_rate)
    target_len = int(sample_rate * duration)

    if len(signal) > target_len:
        signal = signal[:target_len]
    else:
        pad_width = target_len - len(signal)
        signal = np.pad(signal, (0, pad_width), mode="constant")

    return signal


def audio_to_melspectrogram(signal, sample_rate=SAMPLE_RATE):
    """Convert a 1-D audio signal into a normalized 2-D log-mel-spectrogram."""
    mel = librosa.feature.melspectrogram(
        y=signal, sr=sample_rate, n_mels=N_MELS,
        hop_length=HOP_LENGTH, n_fft=N_FFT,
    )
    # Convert power to decibels (log scale) -- human hearing is roughly
    # logarithmic, so this makes quiet-but-meaningful detail visible instead
    # of being crushed near zero.
    mel_db = librosa.power_to_db(mel, ref=np.max)

    # Normalize to 0-1. Neural networks train far more reliably when input
    # values are on a small, consistent scale instead of raw decibel values.
    mel_norm = (mel_db - mel_db.min()) / (mel_db.max() - mel_db.min() + 1e-9)
    return mel_norm.astype(np.float32)


def preprocess_file(filepath):
    """End-to-end: filepath -> model-ready spectrogram array, shape (N_MELS, T, 1)."""
    signal = load_audio(filepath)
    mel = audio_to_melspectrogram(signal)
    return mel[..., np.newaxis]  # add channel dimension for Conv2D


def build_dataset(data_dir, labels=EMOTION_LABELS):
    """Walk a data/train or data/test style directory (one subfolder per
    emotion) and build (X, y, filepaths) arrays ready for the model.
    """
    X, y, filepaths = [], [], []

    for label in labels:
        class_dir = os.path.join(data_dir, label)
        if not os.path.isdir(class_dir):
            continue
        for fname in sorted(os.listdir(class_dir)):
            if not fname.lower().endswith(".wav"):
                continue
            fpath = os.path.join(class_dir, fname)
            X.append(preprocess_file(fpath))
            y.append(label)
            filepaths.append(fpath)

    X = np.array(X, dtype=np.float32)
    y = np.array(y)
    return X, y, filepaths


def get_input_shape():
    """Returns the fixed spectrogram shape every clip is converted to."""
    # Compute once from a dummy signal so it always matches the real pipeline,
    # instead of hardcoding a number that could drift out of sync.
    dummy = np.zeros(SAMPLES_PER_CLIP, dtype=np.float32)
    mel = audio_to_melspectrogram(dummy)
    return mel.shape[0], mel.shape[1], 1
