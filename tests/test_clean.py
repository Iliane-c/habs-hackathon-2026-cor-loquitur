"""Tests for heartbeat-locked template cleaning."""
import mne
import numpy as np
import pyedflib
import pytest
from conftest import colored_noise, synthetic_ecg

from extraction.aperiodic import aperiodic, cardiac_leak, region_means
from extraction.clean import clean_session
from extraction.signals import load_session

NAMES = ["Fp1", "Fp2", "C3", "Pz", "O1"]
BPM = 75
BEAT_S = 60 / BPM          # beats at 0.5 + k * 0.8 s


def write_tiny_bdf_with_heartbeat(tmp_path, seconds=120, amplitude=5.0, flat_ecg=False,
                                  odd=None, name="tiny.bdf"):
    """BDF at 1000 Hz (uV): 5 noisy EEG channels, each carrying the heartbeat, plus ECG.

    `odd=(k, channel, amp)` adds an extra artefact of `amp` uV to beat k on one channel.
    `flat_ecg` writes a flat ECG (no beats detectable) over the same EEG.
    """
    fs = 1000
    rng = np.random.default_rng(1)
    ecg = synthetic_ecg(bpm=BPM, seconds=seconds, fs=fs)
    # Heartbeat artefact: smoothed QRS shape mixed into every channel with its own weight.
    beat = np.convolve(ecg, np.hanning(40) / np.hanning(40).sum(), mode="same")
    beat /= beat.max()
    weights = np.array([1.0, 0.7, -0.5, 0.3, 0.9])
    eeg = rng.standard_normal((len(NAMES), ecg.size)) + amplitude * weights[:, None] * beat
    if odd:
        k, ch, amp = odd
        t = np.arange(ecg.size) / fs
        eeg[ch] += amp * np.exp(-0.5 * ((t - (0.5 + k * BEAT_S)) / 0.02) ** 2)
    if flat_ecg:
        ecg = np.zeros_like(ecg)
    path = tmp_path / name
    with pyedflib.EdfWriter(str(path), len(NAMES) + 1, file_type=pyedflib.FILETYPE_BDFPLUS) as w:
        w.setSignalHeaders([
            {"label": n, "dimension": "uV", "sample_frequency": fs, "physical_min": -5000,
             "physical_max": 5000, "digital_min": -8388608, "digital_max": 8388607,
             "transducer": "", "prefilter": ""} for n in NAMES + ["ECG"]])
        w.writeSamples([*eeg, ecg * 100])
    return path


def peak_sample(k):
    return int(round((0.5 + k * BEAT_S) * 250))


def filtered_reference(bdf):
    """The EEG of `bdf` at 250 Hz, filtered 0.5-48 Hz and average-referenced (what is written
    when no beat is corrected)."""
    eeg = load_session(bdf).eeg.astype(float)
    eeg = mne.filter.filter_data(eeg, 250, 0.5, 48.0, verbose="ERROR")
    return eeg - eeg.mean(axis=0)


def test_template_removes_injected_heartbeat(tmp_path):
    bdf = write_tiny_bdf_with_heartbeat(tmp_path, seconds=120, amplitude=5.0)
    flat = write_tiny_bdf_with_heartbeat(tmp_path, flat_ecg=True, name="flat.bdf")
    before = load_session(bdf)
    info = clean_session(bdf, tmp_path / "clean.npz")
    clean_session(flat, tmp_path / "unchanged.npz")           # same EEG, nothing corrected
    s = load_session(tmp_path / "clean.npz")
    u = load_session(tmp_path / "unchanged.npz")
    assert info["method"] == "template" and info["n_corrected"] > 100
    assert cardiac_leak(before.eeg, 250, before.t_peaks).max() > 2   # the leak was really there
    assert cardiac_leak(s.eeg, 250, s.t_peaks).max() < 1.5
    mid = peak_sample(50) + int(0.55 * 250)                   # 550 ms after a beat: no epoch there
    assert np.abs(s.eeg[:, mid] - u.eeg[:, mid]).max() < 0.01 * 5.0
    assert s.electrodes == NAMES and s.ecg_ok


def test_leave_one_out_does_not_cancel_a_single_odd_beat(tmp_path):
    odd = (60, 0, 1000.0)
    bdf = write_tiny_bdf_with_heartbeat(tmp_path, odd=odd)
    flat = write_tiny_bdf_with_heartbeat(tmp_path, odd=odd, flat_ecg=True, name="flat.bdf")
    clean_session(bdf, tmp_path / "clean.npz")
    cleaned = load_session(tmp_path / "clean.npz").eeg[0]
    k = peak_sample(60)
    artefact = filtered_reference(flat)[0, k] - np.median(filtered_reference(flat)[0])
    # Left out of its own template, the odd beat keeps its whole artefact (about 3 % would be
    # cancelled if it were in the template); its neighbours only inherit about 1/30 of it (less than 10 %).
    assert cleaned[k] > 0.99 * artefact
    assert max(abs(cleaned[peak_sample(59)]), abs(cleaned[peak_sample(61)])) < 0.1 * artefact


def test_no_beats_writes_unchanged_eeg(tmp_path):
    bdf = write_tiny_bdf_with_heartbeat(tmp_path, flat_ecg=True)
    info = clean_session(bdf, tmp_path / "clean.npz")
    assert info["n_beats"] == 0 and info["n_corrected"] == 0
    np.testing.assert_allclose(load_session(tmp_path / "clean.npz").eeg,
                               filtered_reference(bdf), atol=1e-3)


def test_write_is_atomic(tmp_path):
    bdf = write_tiny_bdf_with_heartbeat(tmp_path, seconds=40)
    clean_session(bdf, tmp_path / "clean.npz")
    assert [p.name for p in tmp_path.glob("clean*")] == ["clean.npz"]


def test_cleaning_pink_noise_keeps_its_exponent(tmp_path):
    """Fake beats on pure 1/f^1.5 noise: the template edges must not shift the exponent."""
    eeg = 10 * colored_noise(1.5, len(NAMES), 120, 1000)
    ecg = synthetic_ecg(bpm=BPM, seconds=120, fs=1000)
    bdf = tmp_path / "pink.bdf"
    with pyedflib.EdfWriter(str(bdf), len(NAMES) + 1, file_type=pyedflib.FILETYPE_BDFPLUS) as w:
        w.setSignalHeaders([
            {"label": n, "dimension": "uV", "sample_frequency": 1000, "physical_min": -5000,
             "physical_max": 5000, "digital_min": -8388608, "digital_max": 8388607,
             "transducer": "", "prefilter": ""} for n in NAMES + ["ECG"]])
        w.writeSamples([*eeg, ecg * 100])
    clean_session(bdf, tmp_path / "clean.npz")
    s = load_session(tmp_path / "clean.npz")

    def exponent(eeg, electrodes):
        e, _ = aperiodic(eeg, 250, {"method": "censored", "band": (3, 30)})
        return region_means(e, electrodes)["all"][0]
    # Reference: the same EEG, filtered and referenced but with no template subtracted.
    assert abs(exponent(s.eeg, s.electrodes) - exponent(filtered_reference(bdf), NAMES)) < 0.02


def test_n_neighbours_must_be_positive(tmp_path):
    bdf = write_tiny_bdf_with_heartbeat(tmp_path, seconds=20)
    with pytest.raises(ValueError, match="n_neighbours"):
        clean_session(bdf, tmp_path / "clean.npz", n_neighbours=0)


def test_tmp_is_removed_when_writing_fails(tmp_path, monkeypatch):
    bdf = write_tiny_bdf_with_heartbeat(tmp_path, seconds=20)

    def boom(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(np, "savez", boom)
    with pytest.raises(OSError):
        clean_session(bdf, tmp_path / "clean.npz")
    assert not list(tmp_path.glob("clean*"))
