"""Tests of extraction/hep.py (heartbeat-evoked potential per trial) on simulated signals."""
import numpy as np
import pandas as pd
import pytest

from extraction.hep import HEP_COLUMNS, hep_trials

FS = 250


def recording(amplitude=5.0, seconds=200, rate=70.0, seed=0):
    """Noise EEG on 3 regions, a bump of `amplitude` uV 250-600 ms after each beat on every channel,
    an ECG whose T wave lands in the same window."""
    rng = np.random.default_rng(seed)
    electrodes = ["Fz", "F3", "Cz", "C3", "Pz", "P3"]
    n = seconds * FS
    eeg = rng.normal(0, 2.0, (len(electrodes), n))
    beats = np.arange(1.0, seconds - 1, 60.0 / rate) + rng.normal(0, 0.02, int((seconds - 2) * rate / 60) + 1)[:len(
        np.arange(1.0, seconds - 1, 60.0 / rate))]
    ecg_fs = 1000
    ecg = rng.normal(0, 0.01, seconds * ecg_fs)
    for t in beats:
        a, b = int((t + 0.25) * FS), int((t + 0.6) * FS)
        eeg[:, a:b] += amplitude
        ecg[int((t + 0.3) * ecg_fs):int((t + 0.5) * ecg_fs)] += 0.3
    trials = pd.DataFrame({"marker": [1, 2, 3, 4], "onset": [20.0, 50.0, 80.0, 195.0],
                           "keep_eeg": [True, True, False, True]})
    return eeg.astype(np.float32), electrodes, beats, ecg, ecg_fs, trials


def test_hep_finds_the_beat_locked_bump_and_the_surrogate_does_not():
    eeg, el, beats, ecg, ecg_fs, trials = recording(amplitude=5.0)
    h = hep_trials(eeg, el, beats, ecg, ecg_fs, trials)
    assert list(h.columns) == HEP_COLUMNS and len(h) == 4
    for r in ("frontal", "central", "posterior"):
        assert h[f"hep_{r}"][0] == pytest.approx(5.0, abs=1.0)
        assert abs(h[f"heps_{r}"][0]) < 1.5
    assert 8 <= h.hep_n[0] <= 12 and h.hep_ecg[0] > 0.12 and abs(h.heps_ecg[0]) < 0.08
    assert h.iloc[2].drop("hep_n").isna().all() and h.hep_n[2] == 0          # keep_eeg False
    assert h.iloc[3].drop("hep_n").isna().all()                               # the video leaves the recording


def test_hep_is_zero_without_a_bump_and_is_reproducible():
    eeg, el, beats, ecg, ecg_fs, trials = recording(amplitude=0.0, seed=1)
    h = hep_trials(eeg, el, beats, ecg, ecg_fs, trials)
    assert abs(h.hep_central[0]) < 1.5
    pd.testing.assert_frame_equal(h, hep_trials(eeg, el, beats, ecg, ecg_fs, trials))


def test_hep_needs_enough_beats():
    eeg, el, beats, ecg, ecg_fs, trials = recording()
    h = hep_trials(eeg, el, beats[beats > 60], ecg, ecg_fs, trials)      # no beat in the first two videos
    assert h.hep_n[0] == 0 and np.isnan(h.hep_central[0])
