"""Tests of analysis/archive/analysis/pavlov.py and of the external sessions in fusion_pre: simulated files only."""
import sys

import numpy as np
import pytest

from conftest import ROOT, synthetic_ecg

h5py = pytest.importorskip("h5py")
torch = pytest.importorskip("torch")
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "analysis" / "archive" / "analysis"))
import negatives  # noqa: E402
import pavlov  # noqa: E402
import pretrain  # noqa: E402
from test_fusion import table  # noqa: E402


def write_set(path, data, labels, fs=1000.0):
    """An EEGLAB set as MATLAB 7.3 writes it: data stored samples x channels, labels behind references."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f["data"] = np.asarray(data, np.float32).T
        f["srate"] = np.array([[fs]])
        refs = f.create_group("#refs#")
        targets = []
        for i, name in enumerate(labels):
            refs[f"l{i}"] = np.array([[ord(c)] for c in name], dtype=np.uint16)
            targets.append(refs[f"l{i}"].ref)
        f.create_group("chanlocs").create_dataset("labels", data=np.array(targets, dtype=h5py.ref_dtype)[:, None])


def test_read_set_gives_channels_by_samples_and_their_labels(tmp_path):
    data = np.arange(12, dtype=np.float32).reshape(3, 4)
    write_set(tmp_path / "x.set", data, ["Fp1", "Cz", "ECG"], 500.0)
    out, labels, fs = pavlov.read_set(tmp_path / "x.set")
    assert np.array_equal(out, data) and labels == ["Fp1", "Cz", "ECG"] and fs == 500.0


def test_recordings_pair_the_eeg_and_the_ecg_of_each_task(tmp_path):
    for sub, kinds in (("013", ("ecg",)), ("032", ("eeg", "ecg")), ("040", ("eeg",))):
        for kind in kinds:
            for task in ("rest", "memory", "other"):
                p = tmp_path / f"sub-{sub}" / kind / f"sub-{sub}_task-{task}_{kind}.set"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("x")
    assert sorted(pavlov.recordings(tmp_path)) == ["PV032_ses-1_memory", "PV032_ses-1_rest"]


def test_write_recording_gives_the_three_files_with_brain_and_heart_only(tmp_path):
    fs, seconds = 1000.0, 200
    rng = np.random.default_rng(0)
    eeg = rng.standard_normal((6, int(fs * seconds))).astype(np.float32) * 10
    ecg = synthetic_ecg(bpm=70, seconds=seconds, fs=fs)
    names = ["Fp1", "F3", "C3", "Cz", "P3", "O1"]
    write_set(tmp_path / "eeg.set", eeg, names, fs)
    write_set(tmp_path / "ecg.set", np.stack([np.zeros_like(ecg), ecg]), ["PPG", "ECG"], fs)
    out = tmp_path / "out"
    out.mkdir()
    assert pavlov.write_recording(("PV001_ses-1_rest", tmp_path / "eeg.set", tmp_path / "ecg.set", out)) == \
        ("PV001_ses-1_rest", True)
    assert {f.name for f in out.iterdir()} == {f"PV001_ses-1_rest.{k}" for k in ("series.csv.gz", "body.csv.gz", "beats.npy")}
    import pandas as pd
    body = pd.read_csv(out / "PV001_ses-1_rest.body.csv.gz")
    assert body.resp.isna().all() and body.eda.isna().all()
    beats = np.load(out / "PV001_ses-1_rest.beats.npy")
    assert abs(len(beats) - 70 * seconds / 60) < 5


def test_fusion_pre_with_external_sessions_trains_with_train_mixed(monkeypatch):
    trials, sessions = table(10, True)
    trials["arousal"] = trials.arousal_c + 5
    used = []
    real = pretrain.train_mixed
    monkeypatch.setattr(pretrain, "train_mixed", lambda d, e, r: used.append(len(d)) or real(d, e, r))
    external = [{"pid": f"PV{i:03d}", **{m: v for m, v in pretrain.dense_windows(s).items() if m in ("brain", "heart")}}
                for i, s in enumerate(sessions[:3])]
    args = dict(summaries=("dhr", "eda", "s3"), epochs=1, n_boot=10, names=("fusion_pre",), seed=3)
    plain, changed = {}, {}
    pretrain.run(trials, sessions, [], keep=plain, **args)
    assert not used
    pretrain.run(trials, sessions, [], keep=changed, pre_external=external, **args)
    assert len(used) == 5 and np.array_equal(plain["y"], changed["y"])
    with pytest.raises(AssertionError, match="apart"):
        pretrain.run(trials, sessions, [], pre_external=external, sigmoid=True, **args)


def test_the_inner_loop_adds_the_external_sessions_only_with_the_change(monkeypatch):
    seen = []
    monkeypatch.setattr(pretrain, "run", lambda *a, **k: seen.append(k) or {"models": {"fusion_pre": {"balanced_accuracy": 0.5}}})
    monkeypatch.setattr(negatives, "EXTERNAL", [{"pid": "PV001"}])
    trials, sessions = table(4, True)
    negatives.inner_score(trials, sessions, [], {"P000"}, 1, True, 2, change="external")
    negatives.inner_score(trials, sessions, [], {"P000"}, 1, False, 2, change="external")
    assert seen[0]["pre_external"] == [{"pid": "PV001"}] and seen[1]["pre_external"] == []
