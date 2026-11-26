"""Exploratory measures: oscillation power above the 1/f background, blinks and saccades."""
import numpy as np
import pandas as pd
import pytest

from extraction.extra import (EYE_COLUMNS, band_powers, blink_starts, eeg_trials, extra_session, eye_trials,
                       saccades, write_extra)
from conftest import ROOT, colored_noise
from extraction.peripheral import pupil_valid
from test_peripheral import DATA, needs_pilot

FS, GAZE_FS = 250.0, 200.0
SETTING = {"method": "censored", "band": (3, 30)}


def sine(hz, seconds, amplitude):
    return amplitude * np.sin(2 * np.pi * hz * np.arange(int(seconds * FS)) / FS)


def test_band_powers_are_flat_on_pure_background_noise():
    r = band_powers(colored_noise(1.5, 6, 60, FS), FS, SETTING)
    assert set(r) == {f"{k}_{b}" for k in ("pow", "osc") for b in ("theta", "alpha", "beta")}
    for band in ("theta", "alpha", "beta"):
        assert np.abs(r[f"osc_{band}"]).max() < 0.1
    assert (r["pow_theta"] > r["pow_alpha"]).all() and (r["pow_alpha"] > r["pow_beta"]).all()


def test_band_powers_find_an_oscillation_above_the_background():
    x = colored_noise(1.5, 2, 60, FS, seed=1)
    base = band_powers(x, FS, SETTING)
    x[0] += sine(10, 60, 4 * x[0].std())                     # alpha: outside the fitted frequencies
    r = band_powers(x, FS, SETTING)
    assert r["osc_alpha"][0] > base["osc_alpha"][0] + 0.5 and r["pow_alpha"][0] > base["pow_alpha"][0] + 0.5
    assert abs(r["osc_beta"][0] - base["osc_beta"][0]) < 0.05
    assert r["osc_alpha"][1] == pytest.approx(base["osc_alpha"][1])        # the other channel is untouched


def test_band_powers_give_nan_for_a_dead_channel():
    x = colored_noise(1.0, 2, 20, FS)
    x[1] = 0.0
    r = band_powers(x, FS, SETTING)
    assert np.isfinite(r["osc_beta"][0]) and all(np.isnan(v[1]) for v in r.values())


def gaze(seconds=40.0, seed=0, noise=0.05):
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * GAZE_FS)) / GAZE_FS
    return t, 500 + noise * rng.standard_normal(t.size), 300 + noise * rng.standard_normal(t.size)


def step(t, x, at, size, ramp=0.03):
    """A saccade-like move of `size` starting at `at`, over `ramp` seconds."""
    return x + size * np.clip((t - at) / ramp, 0, 1)


def test_blink_starts_keeps_events_of_blink_length_only():
    t = np.arange(4000) / GAZE_FS
    p = 4.0 + 0.01 * np.random.default_rng(0).standard_normal(t.size)
    dip = (t >= 2.0) & (t < 2.1)                  # a blink as the tracker shows it: the pupil shrinks, no sample lost
    p[dip] = np.interp(t[dip], [2.0, 2.02, 2.08, 2.1], [3.6, 2.0, 2.0, 3.6])
    p[(t >= 5.0) & (t < 5.2)] = np.nan            # lost samples of blink length
    p[1400] = 6.0                                 # an isolated spike is not an event
    p[(t >= 8.0) & (t < 10.0)] = np.nan           # lost tracking
    p[(t >= 12.0) & (t < 12.15)] = 0.5            # out of range
    p[:20] = np.nan                               # a loss at the start has no known length
    assert blink_starts(t, pupil_valid(t, p)) == pytest.approx([2.0, 5.0, 12.0], abs=0.02)
    assert blink_starts(t[:1], np.ones(1, bool)).size == 0


def test_saccades_finds_planted_moves_and_their_size():
    t, x, y = gaze()
    for at, size in ((5.0, 40.0), (12.0, -25.0), (20.0, 60.0)):
        x = step(t, x, at, size)
    y = step(t, y, 30.0, 30.0)
    starts, amps = saccades(t, x, y, np.ones(t.size, bool))
    assert starts == pytest.approx([5.0, 12.0, 20.0, 30.0], abs=0.02)
    assert amps == pytest.approx([40.0, 25.0, 60.0, 30.0], rel=0.2)


def test_saccades_ignores_noise_slow_drift_and_blink_edges():
    t, x, y = gaze(seed=1)
    assert saccades(t, x, y, np.ones(t.size, bool))[0].size == 0
    assert saccades(t, x + 2.0 * t, y, np.ones(t.size, bool))[0].size == 0          # smooth pursuit
    jump = np.where((t >= 10.0) & (t < 10.2), 900.0, x)                             # the eye is lost: a fake jump
    valid = ~((t >= 9.9) & (t < 10.3))
    assert saccades(t, jump, y, np.ones(t.size, bool))[0].size > 0
    assert saccades(t, jump, y, valid)[0].size == 0
    assert saccades(t[:4], x[:4], y[:4], np.ones(4, bool))[0].size == 0


def eye_sig(seconds=60.0, seed=0):
    t, x, y = gaze(seconds, seed)
    n = int(seconds * 1000)
    rows = np.round(t * 1000).astype(int)
    pupil = np.full(n, np.nan)
    pupil[rows] = 4.0 + 0.01 * np.random.default_rng(seed + 5).standard_normal(rows.size)
    return {"fs": 1000.0, "n": n, "pupil": pupil, "gaze_rows": rows, "gaze_fs": GAZE_FS, "gaze_xy": np.vstack([x, y])}, t


def trials_at(*onsets):
    return pd.DataFrame({"marker": range(len(onsets)), "onset": onsets, "keep_eeg": True})


def test_eye_trials_counts_events_in_their_window():
    sig, t = eye_sig()
    x = sig["gaze_xy"][0]
    for at in (17.0, 22.0, 24.0, 27.5):                       # one before the video, three during
        x = step(t, x, at, 50.0)
    sig["gaze_xy"][0] = x
    rows = sig["gaze_rows"]
    sig["pupil"][rows[(t >= 16.0) & (t < 16.2)]] = np.nan     # one blink before, two during
    for at in (21.0, 26.0):
        sig["pupil"][rows[(t >= at) & (t < at + 0.15)]] = np.nan
    out = eye_trials(sig, trials_at(20.0, 45.0)).iloc[0]
    assert list(out.index) == EYE_COLUMNS
    assert (out.blink_n_pre, out.blink_n_video) == (1, 2) and (out.sacc_n_pre, out.sacc_n_video) == (1, 3)
    assert out.sacc_amp_video == pytest.approx(50.0, rel=0.2) and out.gaze_disp_video > out.gaze_disp_pre > 20
    assert 0.9 < out.gaze_valid_video < 1.0 and out.gaze_valid_pre < 1.0
    quiet = eye_trials(sig, trials_at(20.0, 45.0)).iloc[1]
    assert (quiet.sacc_n_video, quiet.blink_n_video) == (0, 0) and np.isnan(quiet.sacc_amp_video)


def test_eye_trials_is_nan_outside_the_recording_or_without_gaze():
    sig, _ = eye_sig()
    out = eye_trials(sig, trials_at(2.0, 55.0, 20.0))
    assert out.iloc[:2].isna().all().all() and out.iloc[2].drop(["sacc_amp_video", "sacc_amp_pre"]).notna().all()
    no_xy = eye_trials({**sig, "gaze_xy": None}, trials_at(20.0)).iloc[0]
    assert no_xy.blink_n_video == 0 and np.isnan(no_xy.sacc_n_video) and np.isnan(no_xy.gaze_valid_video)
    empty = {**sig, "gaze_rows": np.empty(0, int), "gaze_fs": np.nan, "gaze_xy": None}
    assert eye_trials(empty, trials_at(20.0)).isna().all().all()


def test_eeg_trials_fills_only_usable_trials():
    eeg = colored_noise(1.2, 4, 60, FS, seed=2).astype(np.float32)
    t = trials_at(10.0, 30.0)
    t.loc[1, "keep_eeg"] = False
    out = eeg_trials(eeg, ["Fz", "Cz", "Pz", "Oz"], t, SETTING)
    assert out.iloc[1].isna().all() and out.iloc[0].notna().all()
    assert {"osc_beta_all_video", "pow_theta_frontal_pre", "expf_all_video", "expf_posterior_video"} <= set(out.columns)
    assert "expf_all_pre" not in out.columns and out.expf_all_video[0] == pytest.approx(1.2, abs=0.3)


@needs_pilot
def test_extra_session_on_pilot(tmp_path):
    labels = pd.read_csv(DATA / "labels_train.csv", na_values=["TESTSUBJECT"])
    out = extra_session(DATA, "P319", 1, labels, SETTING)
    assert len(out) == 35 and list(out.columns[:4]) == ["participant_id", "day", "marker", "onset"]
    print("\n" + out.describe().T[["count", "min", "50%", "max"]].to_string())
    assert out.osc_alpha_all_video.notna().sum() > 25 and out.expf_all_video.dropna().between(0, 4).all()
    assert out.gaze_valid_video.dropna().between(0, 1).all() and out.sacc_n_video.notna().sum() > 25
    assert out.sacc_n_video.dropna().between(1, 80).mean() > 0.8          # a few saccades per second at most
    assert out.blink_n_video.dropna().between(0, 30).all()
    assert write_extra(DATA, tmp_path, "P319", 1, labels, SETTING)
    back = pd.read_csv(tmp_path / "P319_day-1.extra.csv.gz")
    assert list(back.columns) == list(out.columns) and len(back) == 35


def test_write_extra_logs_a_failure(tmp_path):
    assert not write_extra(ROOT / "nowhere", tmp_path, "P000", 1, pd.DataFrame(), SETTING)
    assert not (tmp_path / "P000_day-1.extra.csv.gz").exists()
    assert "extra FileNotFoundError" in next(tmp_path.glob("*")).read_text()
