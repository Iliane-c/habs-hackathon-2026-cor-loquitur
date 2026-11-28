"""Tests of analysis/hypotheses/faced.py (replication of H1 on FACED, Chen et al. 2023) on simulated data only."""
import sys

import numpy as np
import pandas as pd
import pyedflib
import pytest

from conftest import ROOT

sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
from faced import (CITATION, FS, WINDOWS, bounds, cohort, combine, decide, fit, measure, modern, read_eeg,  # noqa: E402
                   reference, standardised, trial_rows)

SETTING = [{"method": "censored", "band": (3, 30)}]


def coloured(exponent: float, n: int, rng: np.random.Generator) -> np.ndarray:
    """Noise whose power falls as 1 / f ** exponent."""
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / FS)
    spec[1:] /= f[1:] ** (exponent / 2)
    return np.fft.irfft(spec, n)


def events(tmp_path, rows):
    cols = ["onset", "duration", "trial_type", "value", "sample", "emotion_label", "binary_label", "video_index",
            "Joy", "Tenderness", "Inspiration", "Amusement", "Anger", "Disgust", "Fear", "Sadness", "Arousal",
            "Valence", "Familiarity", "Liking"]
    table = pd.DataFrame([{c: "n/a" for c in cols} | r for r in rows], columns=cols)
    path = tmp_path / "sub-007_task-watchingVideoClips_events.tsv"
    table.to_csv(path, sep="\t", index=False, encoding="utf-8-sig")
    return path


def test_citation_names_the_paper_and_the_data():
    assert "Chen" in CITATION and "10.1038/s41597-023-02650-w" in CITATION and "syn50614194" in CITATION


def test_modern_names_and_cohorts():
    assert modern(["T3", "T4", "T5", "T6", "Cz", "A1"]) == ["T7", "T8", "P7", "P8", "Cz", "A1"]
    assert [cohort(f"sub-{i:03d}") for i in (0, 60, 61, 122)] == [1, 1, 2, 2]


def test_bounds_of_the_three_windows():
    assert bounds("last30", 100.0, 160.0) == (130.0, 160.0)
    assert bounds("first10", 100.0, 160.0) == (100.0, 110.0)
    assert bounds("pre", 100.0, 160.0) == (95.0, 100.0)
    assert set(WINDOWS) == {"last30", "first10", "pre"}


def test_trial_rows_keep_the_videos_in_order_and_flag_what_does_not_fit(tmp_path):
    path = events(tmp_path, [
        {"onset": 1.0, "duration": 0.0, "trial_type": "Experiment start"},
        {"onset": 50.0, "duration": 60.0, "video_index": 11, "Arousal": 4.5, "Valence": 1.0},
        {"onset": 200.0, "duration": 75.8, "video_index": 22, "Arousal": 2.0, "Valence": 6.0},
        {"onset": 400.0, "duration": 83.9, "video_index": 22, "Arousal": "n/a", "Valence": 5.0},
        {"onset": 600.0, "duration": 20.0, "video_index": 3, "Arousal": 1.0, "Valence": 1.0},
        {"onset": 950.0, "duration": 60.0, "video_index": 5, "Arousal": 1.0, "Valence": 1.0},
        {"onset": 2.0, "duration": 40.0, "video_index": 7, "Arousal": 1.0, "Valence": 1.0}])
    t = trial_rows(path, "sub-007", length_s=1000.0)
    assert t.participant_id.eq("sub-007").all() and t.cohort.eq(1).all()
    assert t.order.tolist() == [1, 2, 3, 4, 5, 6] and t.onset.is_monotonic_increasing
    assert t.video.tolist() == ["v07", "v11", "v22", "v22b", "v03", "v05"]
    assert t.keep_eeg.tolist() == [False, True, True, True, False, False]
    assert t.reason.tolist() == ["before_start", "", "", "", "short_video", "after_end"]
    assert t.arousal.tolist()[1:3] == [4.5, 2.0] and np.isnan(t.arousal[3]) and t.offset[1] == 110.0


def test_reference_removes_what_all_scalp_electrodes_share():
    rng = np.random.default_rng(0)
    common = rng.standard_normal(1000)
    own = rng.standard_normal((4, 1000)) * 0.1
    eeg = np.vstack([own + common, np.zeros((1, 1000)), common[None] * 5])
    out, names = reference(eeg, ["Fz", "Cz", "Pz", "Oz", "F3", "A1"])
    assert names == ["Fz", "Cz", "Pz", "Oz", "F3"]                     # the mastoid is dropped
    assert np.abs(np.corrcoef(out[0], common)[0, 1]) < 0.2             # the flat channel is not in the mean
    assert np.allclose(out[:4].mean(axis=0), 0, atol=1e-6)        # float32


def test_read_eeg_decimates_and_converts_to_microvolts(tmp_path):
    path = tmp_path / "x.bdf"
    t = np.arange(0, 20, 1 / 1000)
    signals = [50e-6 * np.sin(2 * np.pi * 10 * t), 20e-6 * np.sin(2 * np.pi * 5 * t)]
    with pyedflib.EdfWriter(str(path), 2, file_type=pyedflib.FILETYPE_BDFPLUS) as w:
        w.setSignalHeaders([{"label": n, "dimension": "V", "sample_frequency": 1000, "physical_min": -1e-3,
                             "physical_max": 1e-3, "digital_min": -8388608, "digital_max": 8388607}
                            for n in ("Fz", "T5")])
        w.writeSamples(signals)
    eeg, names = read_eeg(path)
    assert names == ["Fz", "P7"] and eeg.shape == (2, 20 * FS) and eeg.dtype == np.float32
    assert np.abs(eeg[0, 500:-500]).max() == pytest.approx(50, rel=0.05)
    assert np.abs(eeg[1, 500:-500]).max() == pytest.approx(20, rel=0.05)


def test_measure_reads_each_window_where_it_should():
    rng = np.random.default_rng(1)
    n = 200 * FS
    eeg = np.stack([coloured(1.0, n, rng) for _ in range(4)])
    a, b = 150 * FS, 180 * FS
    eeg[:, a:b] = np.stack([coloured(2.0, b - a, rng) for _ in range(4)])     # steeper in the last 30 s
    trials = pd.DataFrame({"onset": [100.0, 2.0], "offset": [180.0, 60.0], "keep_eeg": [True, False]})
    m = measure(eeg, ["Fz", "Cz", "Pz", "Oz"], trials, SETTING)
    assert m.exp_0_all_last30[0] == pytest.approx(2.0, abs=0.25)
    assert m.exp_0_all_first10[0] == pytest.approx(1.0, abs=0.35)
    assert m.exp_0_all_pre[0] == pytest.approx(1.0, abs=0.45)
    assert m.n_el_all[0] == 4 and np.isfinite(m.emg_all_last30[0]) and np.isfinite(m.exp_0_frontal_last30[0])
    assert np.isnan(m.exp_0_all_last30[1]) and np.isnan(m.emg_all_last30[1])


def table(seed=0, slope=0.05, n_participants=40, n_videos=28):
    rng = np.random.default_rng(seed)
    video = rng.normal(0, 0.05, n_videos)
    rows = []
    for i in range(n_participants):
        base, mean = rng.normal(1.5, 0.2), rng.normal(3.5, 0.8)
        for order, j in enumerate(rng.permutation(n_videos), 1):
            own = rng.normal(0, 1.2)
            row = {"participant_id": f"sub-{i:03d}", "video": f"v{j + 1:02d}", "order": order,
                   "cohort": 1 + (i >= n_participants // 2), "arousal": mean + own, "valence": rng.uniform(0, 7),
                   "keep_eeg": True, "emg_all_last30": rng.normal(0, 1), "emg_all_first10": rng.normal(0, 1)}
            value = base + video[j] + slope * own + rng.normal(0, 0.08)
            for w in ("last30", "first10"):
                for r in ("all", "frontal", "central", "posterior"):
                    row[f"exp_0_{r}_{w}"] = value + rng.normal(0, 0.02)
            rows.append(row)
    return pd.DataFrame(rows)


def test_fit_recovers_a_planted_slope_and_reports_every_piece():
    r = fit(table(), habs={"beta": 0.005, "se": 0.0018, "sd_w": 1.5})
    p = r["primary"]
    assert p["outcome"] == "exp_0_all_last30" and p["n_trials"] == 40 * 28 and p["n_participants"] == 40
    assert p["beta"] == pytest.approx(0.05, abs=0.01) and p["ci"][0] > 0 and p["p"] < 0.001
    assert p["sd_w"] == pytest.approx(1.2, abs=0.15) and p["standardised"]["beta"] == pytest.approx(p["beta"] * p["sd_w"])
    assert set(r["secondary"]) == {"exp_0_all_first10", "exp_0_frontal_last30", "exp_0_central_last30",
                                   "exp_0_posterior_last30"}
    assert r["decision"] == "replicated" and r["citation"] == CITATION and r["exploratory"] is True
    assert r["combined"]["beta"] > 0 and r["habs"]["standardised"]["beta"] == pytest.approx(0.0075)


def test_fit_finds_nothing_in_noise():
    r = fit(table(seed=1, slope=0.0), habs=None)
    assert r["primary"]["ci"][0] < 0 < r["primary"]["ci"][1] and r["decision"] in ("consistent", "inconclusive")
    assert r["combined"] is None and r["habs"] is None


def test_standardised_combine_and_decide():
    s = standardised(0.01, 0.002, 2.0)
    assert s["beta"] == pytest.approx(0.02) and s["ci"] == pytest.approx((0.02 - 1.96 * 0.004, 0.02 + 1.96 * 0.004), abs=1e-5)
    c = combine({"beta": 0.02, "se": 0.004}, {"beta": 0.02, "se": 0.004})
    assert c["beta"] == pytest.approx(0.02) and c["se"] == pytest.approx(0.004 / np.sqrt(2))
    assert c["difference"]["z"] == pytest.approx(0) and c["difference"]["p"] == pytest.approx(1)
    far = combine({"beta": 0.02, "se": 0.004}, {"beta": -0.02, "se": 0.004})
    assert far["beta"] == pytest.approx(0) and far["difference"]["p"] < 0.001
    assert decide((0.001, 0.03), 0.02) == "replicated"
    assert decide((-0.01, 0.03), 0.02) == "consistent"
    assert decide((-0.01, 0.01), 0.02) == "inconsistent"
    assert decide((-0.03, -0.001), 0.02) == "contradicted"
    assert decide((-0.01, 0.03), None) == "inconclusive"
