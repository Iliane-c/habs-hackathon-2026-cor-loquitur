"""Shared test helpers: repo root and synthetic physiological signals."""
import os
from pathlib import Path

import numpy as np

# the tests train on the processor: two runs on a graphics card do not give the same numbers to the last digit
os.environ["COR_DEVICE"] = "cpu"

ROOT = Path(__file__).resolve().parents[1]


def synthetic_ecg(bpm: float = 75, seconds: float = 60, fs: float = 1000, seed: int = 0) -> np.ndarray:
    """ECG-like trace: one narrow QRS-shaped spike per beat plus a little noise."""
    t = np.arange(int(seconds * fs)) / fs
    ecg = np.zeros_like(t)
    for b in np.arange(0.5, seconds, 60.0 / bpm):
        ecg += np.exp(-0.5 * ((t - b) / 0.012) ** 2)
    return ecg + 0.02 * np.random.default_rng(seed).standard_normal(t.size)


def colored_noise(chi: float, n_channels: int, seconds: float, fs: float, seed: int = 0) -> np.ndarray:
    """Gaussian noise whose PSD follows 1/f^chi (white noise shaped by f^(-chi/2) in frequency)."""
    n = int(seconds * fs)
    spec = np.fft.rfft(np.random.default_rng(seed).standard_normal((n_channels, n)), axis=1)
    f = np.fft.rfftfreq(n, 1 / fs)
    f[0] = f[1]                                  # avoid dividing by zero at DC
    return np.fft.irfft(spec * f ** (-chi / 2), n=n, axis=1)
