"""Tests for session loading and heartbeat detection."""
import numpy as np
import pytest
from conftest import ROOT, synthetic_ecg

from extraction.signals import accepted_rr, heart_rate, load_session, r_peaks, rr_count


def test_r_peaks_recovers_rate_and_polarity():
    for sign in (1, -1):
        t = r_peaks(sign * synthetic_ecg(bpm=75, seconds=60, fs=1000))
        assert len(t) == pytest.approx(75, abs=2)


def test_r_peaks_returns_empty_on_flat_ecg():
    assert r_peaks(np.zeros(60_000)).size == 0


def test_r_peaks_returns_empty_on_constant_nonzero_ecg():
    assert r_peaks(np.full(60_000, 0.0003)).size == 0


def test_heart_rate_uses_intervals_ending_in_window():
    t = np.arange(0, 20, 0.8)                     # 75 bpm
    assert heart_rate(t, 5, 10) == pytest.approx(75)
    assert np.isnan(heart_rate(t, 100, 110))


def test_missed_beat_does_not_shift_heart_rate():
    t = np.delete(np.arange(0, 60, 0.8), 30)      # 75 bpm with one missed beat: a 1.6 s interval
    assert heart_rate(t, 20, 30) == pytest.approx(75, abs=0.5)


def test_rr_outliers_are_rejected_and_counted():
    t = np.arange(0, 60, 0.8)
    t = np.sort(np.append(np.delete(t, 30), 40.3))  # one missed beat, one extra beat at 40.3 s
    end, rr = accepted_rr(t)
    assert np.allclose(rr, 0.8)                     # 1.6, 0.3 and 0.5 s intervals rejected
    assert len(rr) == len(t) - 1 - 3
    assert rr_count(t, 20, 30) == 11 and rr_count(t, 0, 0.5) == 0


def test_load_session_on_sample():
    s = load_session(ROOT / "docs/starter_kit/sample/PREPROCESSED/P001/P001_day-1_task-artefact_multimodal.bdf")
    assert s.eeg.shape[0] == len(s.electrodes) == 62 and s.eeg.dtype == np.float32
    assert s.ecg_ok and 40 < 60 / np.median(np.diff(s.t_peaks)) < 150


def _old_load_session(bdf):
    """The original routine (full float64 table via load_bdf), kept to pin read_bdf against."""
    import contextlib
    import io

    from scipy.signal import decimate

    from bdf_loader import load_bdf
    from extraction.signals import _TO_UV
    with contextlib.redirect_stdout(io.StringIO()):
        _, df, channels = load_bdf(bdf)
    eeg_ch = channels[channels.mne_type == "eeg"]
    electrodes = eeg_ch["bdf_label"].tolist()
    scale = eeg_ch["header_unit"].map(_TO_UV).fillna(1.0).to_numpy()
    eeg = decimate(df[electrodes].to_numpy(float) * scale, 4, axis=0, zero_phase=True).T
    return eeg.astype(np.float32), electrodes, r_peaks(df["ECG"].to_numpy(float), 1000)


def test_load_session_matches_original_routine():
    bdf = ROOT / "docs/starter_kit/sample/PREPROCESSED/P001/P001_day-1_task-artefact_multimodal.bdf"
    eeg, electrodes, t_peaks = _old_load_session(bdf)
    s = load_session(bdf)
    assert s.electrodes == electrodes
    np.testing.assert_allclose(s.eeg, eeg, rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(s.t_peaks, t_peaks)


def _write_mapped_bdf(tmp_path, unit="uV", ecg_fs=1000, eeg_group=True, eeg_fs=1000):
    """Tiny BDF (2 EEG channels + ECG, 10 s) with a .record_map; returns the BDF path."""
    import json

    import pyedflib

    def head(label, dim, fs):
        return {"label": label, "dimension": dim, "sample_frequency": fs, "physical_min": -500,
                "physical_max": 500, "digital_min": -8388608, "digital_max": 8388607,
                "transducer": "", "prefilter": ""}
    path = tmp_path / "m.bdf"
    with pyedflib.EdfWriter(str(path), 3, file_type=pyedflib.FILETYPE_BDFPLUS) as w:
        w.setSignalHeaders([head("Fp1", unit, eeg_fs), head("Fp2", unit, 1000), head("ECG", "uV", ecg_fs)])
        rng = np.random.default_rng(0)
        w.writeSamples([rng.standard_normal(10 * eeg_fs), rng.standard_normal(10_000),
                        rng.standard_normal(10 * ecg_fs)])
    stream = {"ECG": {"channel_indices": [2], "correction": {"RecordType": "ECG"}}}
    if eeg_group:
        stream["eeg"] = {"channel_ranges": [0, 1], "correction": {"RecordType": "eeg"}}
    path.with_suffix(".record_map").write_text(json.dumps({"stream_map": {"0": stream}}))
    return path


def test_read_bdf_rejects_unknown_eeg_unit(tmp_path):
    from extraction.signals import read_bdf
    with pytest.raises(ValueError, match="Fp1.*unrecognized unit"):
        read_bdf(_write_mapped_bdf(tmp_path, unit="kg"))


def test_read_bdf_requires_an_eeg_group(tmp_path):
    from extraction.signals import read_bdf
    with pytest.raises(ValueError, match="No EEG channel group"):
        read_bdf(_write_mapped_bdf(tmp_path, eeg_group=False))


@pytest.mark.parametrize("rates", [{"ecg_fs": 500}, {"eeg_fs": 500}])
def test_read_bdf_rejects_a_rate_other_than_raw_fs(tmp_path, rates):
    from extraction.signals import read_bdf
    with pytest.raises(ValueError, match="sampling frequency"):
        read_bdf(_write_mapped_bdf(tmp_path, **rates))
