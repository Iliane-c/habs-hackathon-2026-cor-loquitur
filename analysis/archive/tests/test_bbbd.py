"""Tests of analysis/archive/analysis/bbbd.py: the series of an external dataset, computed as for HABS."""
import sys

import numpy as np
import pytest

from conftest import ROOT

sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "analysis" / "archive" / "analysis"))
from bbbd import RAW_FS, members, recording  # noqa: E402
from extraction.sdg import BANDS, REGIONS  # noqa: E402
from extraction.series import BODY_FS  # noqa: E402

NAMES = ["Fz", "Afz", "Cz", "C3", "Pz", "Oz"]


def signals(seconds=150, seed=0):
    rng = np.random.default_rng(seed)
    n = seconds * RAW_FS
    eeg = rng.standard_normal((len(NAMES), n)) * 10
    beats = np.cumsum(rng.uniform(0.75, 0.85, seconds * 2))
    beats = beats[beats < seconds - 1]
    ecg = np.zeros(n)
    ecg[np.round(beats * RAW_FS).astype(int)] = 1000.0
    resp = np.sin(2 * np.pi * 0.25 * np.arange(n) / RAW_FS) * 500 + 4000
    return eeg, ecg, resp, beats


def test_members_pair_each_preprocessed_eeg_with_its_ecg_and_respiration():
    d, r = "derivatives/sub-01/ses-02/eeg/", "sub-01/ses-02/beh/sub-01_ses-02_task-"
    names = [f"{d}sub-01_ses-02_task-stim03_desc-eeg.bdf", f"{r}stim03_recording-ecg_physio.tsv.gz",
             f"{r}stim03_recording-respiration_physio.tsv.gz",
             f"{d}sub-01_ses-02_task-stim04_desc-eeg.bdf", f"{r}stim04_recording-ecg_physio.tsv.gz",
             f"{d}sub-01_ses-02_task-stim05_desc-eeg.bdf",                       # no ECG: left out
             "sub-01/ses-02/eeg/sub-01_ses-02_task-stim03_eeg.bdf", "README.md"]
    out = members(names, 5)
    assert list(out) == ["B5S01_ses-02_stim03", "B5S01_ses-02_stim04"]
    assert out["B5S01_ses-02_stim03"] == {"eeg": names[0], "ecg": names[1], "resp": names[2]}
    assert out["B5S01_ses-02_stim04"]["resp"] is None


def test_recording_gives_the_tables_of_cor_series_with_the_missing_signals_empty():
    eeg, ecg, resp, beats = signals()
    brain, body, found = recording(eeg, NAMES, ecg, resp)
    want = ["t", *(f"{k}_{b}_{r}" for k in ("pow", "powc") for b in BANDS for r in REGIONS)]
    assert list(brain.columns) == want and len(brain) == 149 and np.isfinite(brain.to_numpy()).all()
    assert len(found) == len(beats) and np.abs(found - beats).max() < 0.02
    assert list(body.columns) == ["t", "resp", "eda"] and len(body) == 150 * BODY_FS
    assert body.eda.isna().all() and body.resp.notna().all() and body.resp.std() > 100
    _, body, _ = recording(eeg, NAMES, ecg, None)
    assert body.resp.isna().all() and body.eda.isna().all()


def test_recording_renames_afz_so_that_it_counts_in_the_frontal_region():
    eeg, ecg, resp, _ = signals(seed=1)
    eeg[0] = 0.0                                                                # Fz dead: Afz is the frontal region
    brain, _, _ = recording(eeg, NAMES, ecg, resp)
    assert brain.pow_alpha_frontal.notna().all()


def test_recording_refuses_a_heart_that_cannot_be_used_or_signals_of_different_lengths():
    eeg, ecg, resp, _ = signals()
    with pytest.raises(ValueError, match="heart"):
        recording(eeg, NAMES, np.zeros(len(ecg)), resp)
    with pytest.raises(ValueError, match="length"):
        recording(eeg, NAMES, ecg[:-5 * RAW_FS], resp)
