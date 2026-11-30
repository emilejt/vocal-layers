"""Small audio helpers shared by the scripts."""

from pathlib import Path

import numpy as np
import soundfile as sf

SR = 44100  # sample rate of the source takes and of every generated / rendered file


def load_audio(path: str | Path) -> tuple[np.ndarray, int]:
    """Load audio as float32 with shape (channels, samples)."""
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return audio.T, sr


def to_mono(audio: np.ndarray) -> np.ndarray:
    return audio.mean(axis=0) if audio.ndim == 2 else audio


def pan_mono(x: np.ndarray, pan: float) -> np.ndarray:
    """Constant-power pan. pan in [-1 (left), 1 (right)]. Returns (2, samples)."""
    angle = (pan + 1) * np.pi / 4
    return np.stack([np.cos(angle) * x, np.sin(angle) * x])


def peak_normalize(x: np.ndarray, peak: float = 0.9) -> np.ndarray:
    m = np.max(np.abs(x))
    return x if m == 0 else x * (peak / m)


def save_audio(path: str | Path, audio: np.ndarray, sr: int) -> None:
    """Save (channels, samples) or (samples,) audio as 24-bit; format from the extension (.wav or .flac)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    data = audio.T if audio.ndim == 2 else audio
    sf.write(str(path), data, sr, subtype="PCM_24")
