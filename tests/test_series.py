"""Tests of extraction/series.py: continuous brain and body series for the brain-body alignment model."""
import numpy as np

from extraction.sdg import BANDS, REGIONS
from extraction.series import BODY_FS, body_table, channel_power, series_table

FS = 250
NAMES = ["Fz", "F3", "Cz", "C3", "Pz", "Oz"]


def noise(seconds, seed=0):
    return np.random.default_rng(seed).normal(0, 1, (len(NAMES), seconds * FS))


def test_series_table_has_raw_and_cleaned_columns_at_one_second_steps():
    eeg = noise(40)
    beats = np.arange(0.5, 39.5, 0.8)
    tab = series_table(eeg, NAMES, beats)
    want = ["t", *(f"{k}_{b}_{r}" for k in ("pow", "powc") for b in BANDS for r in REGIONS)]
    assert list(tab.columns) == want
    assert len(tab) == 39 and tab.t.iloc[0] == 1.0 and np.allclose(np.diff(tab.t), 1.0)
    assert np.isfinite(tab.to_numpy()).all()


def test_cleaning_removes_a_beat_locked_artefact_and_leaves_plain_noise_alone():
    eeg = noise(120, seed=1)
    rng = np.random.default_rng(2)
    beats = np.cumsum(rng.uniform(0.7, 0.9, 140))
    beats = beats[beats < 118]
    burst = np.hanning(50) * np.sin(2 * np.pi * 10 * np.arange(50) / FS)        # 200 ms at 10 Hz
    dirty = eeg.copy()
    for b in beats:
        i = int(round(b * FS)) + 10
        dirty[:, i:i + 50] += 8 * burst * np.array([1, -1, 2, -2, 1.5, -1.5])[:, None]
    tab = series_table(dirty, NAMES, beats)
    assert tab.powc_alpha_all.mean() < 0.5 * tab.pow_alpha_all.mean()
    plain = series_table(eeg, NAMES, beats)
    assert abs(plain.powc_alpha_all.mean() / plain.pow_alpha_all.mean() - 1) < 0.1


def test_a_flat_channel_is_left_out_of_every_column():
    eeg = noise(30)
    eeg[1] = 0.0
    tab = series_table(eeg, NAMES, np.arange(0.5, 29, 0.8))
    full = series_table(noise(30), NAMES, np.arange(0.5, 29, 0.8))
    assert np.isfinite(tab.to_numpy()).all()
    assert not np.allclose(tab.pow_alpha_frontal, full.pow_alpha_frontal)       # F3 no longer counted
    eeg[0] = 0.0
    assert series_table(eeg, NAMES, np.empty(0)).powc_gamma_frontal.isna().all()   # no frontal channel left


def test_body_table_filters_respiration_and_skin_conductance_onto_a_4_hz_grid():
    fs, seconds = 1000, 60
    t = np.arange(seconds * fs) / fs
    resp = 3 * np.sin(2 * np.pi * 0.25 * t) + 50 + 0.5 * t                      # breathing on a drifting offset
    gsr = 2 + 0.01 * t + 0.2 * np.sin(2 * np.pi * 20 * t)                       # slow level plus fast noise
    tab = body_table({"fs": fs, "n": len(t), "resp": resp, "gsr_uS": gsr})
    assert list(tab.columns) == ["t", "resp", "eda"]
    assert np.allclose(np.diff(tab.t), 1 / BODY_FS) and tab.t.iloc[0] == 0.0 and len(tab) == seconds * BODY_FS
    mid = (tab.t > 10) & (tab.t < 50)
    assert np.allclose(tab.resp[mid], 3 * np.sin(2 * np.pi * 0.25 * tab.t[mid]), atol=0.3)
    assert np.allclose(tab.eda[mid], 2 + 0.01 * tab.t[mid], atol=0.02)


def test_body_table_keeps_a_missing_channel_as_nan():
    n = 30 * 1000
    tab = body_table({"fs": 1000, "n": n, "resp": np.full(n, np.nan), "gsr_uS": np.ones(n)})
    assert tab.resp.isna().all() and np.allclose(tab.eda, 1.0)


def test_channel_power_gives_the_cleaned_log_power_of_every_electrode():
    eeg = noise(40)
    eeg[3] = 0.0                                                                # a dead electrode
    beats = np.arange(0.5, 39.5, 0.8)
    out = channel_power(eeg, NAMES, beats)
    tab = series_table(eeg, NAMES, beats)
    assert out["logpow"].shape == (len(BANDS), len(NAMES), len(tab)) and out["logpow"].dtype == np.float16
    assert list(out["electrodes"]) == NAMES and list(out["bands"]) == list(BANDS) and np.allclose(out["t"], tab.t)
    assert np.isnan(out["logpow"][:, 3]).all() and np.isfinite(np.delete(out["logpow"], 3, axis=1)).all()
    alpha = list(BANDS).index("alpha")
    frontal = 10 ** out["logpow"][alpha, :2].astype(float)                      # Fz and F3: the frontal region
    assert np.allclose(frontal.mean(0), tab.powc_alpha_frontal, rtol=0.01)
