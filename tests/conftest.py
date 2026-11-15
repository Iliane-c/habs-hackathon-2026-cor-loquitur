"""Shared test helpers: repo root and synthetic physiological signals."""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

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


@pytest.fixture
def meta_three_videos() -> dict:
    """Session metadata: 70 s video segment starting at 100 s, three videos, one other event."""
    def video(marker, onset):
        return {"marker_id": marker, "onset_s": onset, "duration_s": 10.0,
                "trial_type": "emotion_video", "media_file": f"v{marker}.mp4"}
    events = [{"marker_id": 1, "onset_s": 50.0, "duration_s": 30.0, "trial_type": "artefact", "media_file": None},
              video(10100, 106.0), video(10106, 130.0), video(10112, 152.0)]
    return {"events": events,
            "dataset_export": {"participant_id": "P001", "day": "day1",
                               "segments": {"emotion-video": {"metadata_time_origin_s": 100.0,
                                                              "duration_s": 70.0}}}}


@pytest.fixture
def labels_three() -> pd.DataFrame:
    """Labels for the three videos of `meta_three_videos` plus another participant's row."""
    return pd.DataFrame({"cohort": [1, 1, 1, 2], "participant_id": ["P001"] * 3 + ["P002"],
                         "day": [1.0] * 4, "video": ["a", "b", "c", "d"],
                         "start_marker": [10100, 10106, 10112, 10100],
                         "rating_arousal": [5.0, 6.0, 7.0, 1.0], "rating_valence": [4.0, 3.0, 2.0, 1.0]})


def colored_noise(chi: float, n_channels: int, seconds: float, fs: float, seed: int = 0) -> np.ndarray:
    """Gaussian noise whose PSD follows 1/f^chi (white noise shaped by f^(-chi/2) in frequency)."""
    n = int(seconds * fs)
    spec = np.fft.rfft(np.random.default_rng(seed).standard_normal((n_channels, n)), axis=1)
    f = np.fft.rfftfreq(n, 1 / fs)
    f[0] = f[1]                                  # avoid dividing by zero at DC
    return np.fft.irfft(spec * f ** (-chi / 2), n=n, axis=1)


def alpha_burst(seconds: float, fs: float, amplitude: float) -> np.ndarray:
    """A 10 Hz oscillation on channel 0 of a (1, n) array."""
    t = np.arange(int(seconds * fs)) / fs
    return (amplitude * np.sin(2 * np.pi * 10 * t))[None, :]


def injected_heartbeat_eeg(seconds: float, fs: float, amplitude: float, seed: int = 0):
    """Two white-noise channels; channel 0 also carries a QRS-like wave at each beat.

    Returns (eeg, beat times). Beats come at about 75 bpm with jitter.
    """
    rng = np.random.default_rng(seed)
    n = int(seconds * fs)
    eeg = rng.standard_normal((2, n))
    beats = np.cumsum(rng.uniform(0.7, 0.9, int(seconds / 0.7)))
    beats = beats[(beats > 1) & (beats < seconds - 1)]
    t = np.arange(n) / fs
    for b in beats:
        eeg[0] += amplitude * np.exp(-0.5 * ((t - b) / 0.02) ** 2)
    return eeg, beats
