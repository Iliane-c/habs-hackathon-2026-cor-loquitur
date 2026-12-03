"""Exploratory measures: oscillation power above the 1/f background."""
import numpy as np
import pandas as pd
import pytest

from extraction.extract import band_powers, eeg_trials, extra_session, write_extra
from conftest import ROOT, colored_noise
from test_peripheral import DATA, needs_pilot

FS = 250.0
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


def trials_at(*onsets):
    return pd.DataFrame({"marker": range(len(onsets)), "onset": onsets, "keep_eeg": True})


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
    assert not {"blink_n_video", "sacc_n_video", "gaze_disp_video"} & set(out.columns)    # no eye measure
    assert write_extra(DATA, tmp_path, "P319", 1, labels, SETTING)
    back = pd.read_csv(tmp_path / "P319_day-1.extra.csv.gz")
    assert list(back.columns) == list(out.columns) and len(back) == 35


def test_write_extra_logs_a_failure(tmp_path):
    assert not write_extra(ROOT / "nowhere", tmp_path, "P000", 1, pd.DataFrame(), SETTING)
    assert not (tmp_path / "P000_day-1.extra.csv.gz").exists()
    assert "extra FileNotFoundError" in next(tmp_path.glob("*")).read_text()
