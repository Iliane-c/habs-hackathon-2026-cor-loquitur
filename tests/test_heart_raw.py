"""Tests of analysis/representation/heart_raw.py: no network (the download is faked), simulated traces only."""
import json
import sys

import numpy as np
import pytest
from scipy.signal import find_peaks

from conftest import ROOT, synthetic_ecg

sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
import heart_raw  # noqa: E402
from heart_raw import ECG_FS, main, to_rate  # noqa: E402
from test_batch import fake_download  # noqa: E402


def test_to_rate_keeps_the_beats_and_their_times():
    ecg = synthetic_ecg(bpm=60, seconds=30)
    out = to_rate(ecg)
    assert out.dtype == np.float32 and len(out) == 30 * ECG_FS
    peaks = find_peaks(out, height=0.5, distance=ECG_FS // 4)[0] / ECG_FS
    assert len(peaks) == 30 and np.allclose(peaks, np.arange(0.5, 30, 1.0), atol=0.005)
    assert np.isfinite(to_rate(np.r_[ecg[:500], np.nan, ecg[501:]])).all()
    with pytest.raises(ValueError):
        to_rate(ecg, raw_fs=1000, fs=300)


def test_main_writes_one_trace_per_session_and_deletes_what_it_downloaded(tmp_path, monkeypatch):
    split = {"exploration": ["P001", "P002"], "confirmation": ["P009"],
             "sessions": {"P001": [1], "P002": [1, 2], "P009": [1]}}
    (tmp_path / "split.json").write_text(json.dumps(split))
    data, out = tmp_path / "data", tmp_path / "ecg"
    kept = data / "PREPROCESSED" / "P009" / "P009_day-1_task-emotion-video_multimodal.bdf"
    kept.parent.mkdir(parents=True)
    kept.write_text("x")                                   # already there: not downloaded, not deleted
    calls, read = [], []
    monkeypatch.setattr("extraction.batch.snapshot_download", fake_download(calls))

    def fake_read(bdf):
        read.append(bdf.name)
        if "P002_day-2" in bdf.name:
            raise ValueError("no ECG")
        return synthetic_ecg(seconds=4).astype(np.float32)
    monkeypatch.setattr(heart_raw, "read_ecg", fake_read)
    args = ["--split", str(tmp_path / "split.json"), "--out", str(out), "--data", str(data), "--batch", "2"]
    main(args)
    assert sorted(f.name for f in out.iterdir()) == ["P001_day-1.npz", "P002_day-1.npz", "P009_day-1.npz"]
    z = np.load(out / "P001_day-1.npz")
    assert int(z["fs"]) == ECG_FS and z["ecg"].shape == (4 * ECG_FS,)
    assert kept.exists() and [f.name for f in data.rglob("*.bdf")] == [kept.name]
    assert not any("metadata" in f for c in calls for f in c)
    n = len(read)
    main(args)                                             # only the failed session is tried again
    assert len(read) == n + 1 and "P002_day-2" in read[-1]
