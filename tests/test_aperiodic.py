"""Tests for aperiodic exponent, muscle proxy, region means and cardiac leakage."""
import warnings

import numpy as np
import pytest
from conftest import alpha_burst, colored_noise, injected_heartbeat_eeg

from extraction.aperiodic import CANDIDATES, aperiodic, cardiac_leak, emg_proxy, region_means


@pytest.mark.parametrize("setting", CANDIDATES)
def test_aperiodic_recovers_known_exponent(setting):
    x = colored_noise(chi=1.5, n_channels=3, seconds=10, fs=250, seed=1)
    exp, off = aperiodic(x, 250, setting)
    assert exp.shape == off.shape == (3,)
    assert np.allclose(exp, 1.5, atol=0.2)


def test_exponent_sign_larger_is_steeper():
    flat = aperiodic(colored_noise(0.5, 1, 10, 250, seed=2), 250, CANDIDATES[0])[0][0]
    steep = aperiodic(colored_noise(2.5, 1, 10, 250, seed=2), 250, CANDIDATES[0])[0][0]
    assert flat == pytest.approx(0.5, abs=0.2) and steep == pytest.approx(2.5, abs=0.2)


def test_censored_ignores_alpha_peak():
    x = colored_noise(1.5, 1, 10, 250, seed=1) + alpha_burst(10, 250, amplitude=5)
    assert aperiodic(x, 250, CANDIDATES[0])[0][0] == pytest.approx(1.5, abs=0.2)


def test_emg_proxy_rises_with_high_frequency_power():
    quiet = colored_noise(1.5, 1, 10, 250, seed=3)
    noisy = quiet + np.random.default_rng(4).standard_normal(quiet.shape)   # broadband "muscle" noise
    assert emg_proxy(noisy, 250)[0] > emg_proxy(quiet, 250)[0] + 1


def test_region_means_count_present_electrodes():
    r = region_means(np.array([1.0, 2.0, 4.0]), ["Fp1", "FC1", "Oz"])
    assert r["frontal"] == (1.0, 1) and r["central"] == (2.0, 1) and r["all"] == (pytest.approx(7/3), 3)


def test_region_means_longest_prefix_and_unmatched():
    r = region_means(np.array([1.0, 2.0, 3.0, 5.0]), ["CP1", "FC1", "PO3", "Iz"])
    assert r["posterior"] == (2.0, 2) and r["central"] == (2.0, 1)
    assert r["all"] == (pytest.approx(2.75), 4) and r["frontal"][1] == 0 and np.isnan(r["frontal"][0])


def test_cardiac_leak_detects_injected_heartbeat():
    eeg, t = injected_heartbeat_eeg(seconds=120, fs=250, amplitude=3.0, seed=0)
    leak = cardiac_leak(eeg, 250, t)
    assert leak[0] > 3 and leak[1] < 1.5        # channel 0 contaminated, channel 1 clean


@pytest.mark.parametrize("beats", [np.empty(0), np.array([0.05, 119.9])])
def test_cardiac_leak_is_nan_without_valid_epoch(beats):
    eeg, _ = injected_heartbeat_eeg(seconds=120, fs=250, amplitude=3.0, seed=0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")           # no RuntimeWarning allowed
        assert np.isnan(cardiac_leak(eeg, 250, beats)).all()


@pytest.mark.parametrize("setting", CANDIDATES[2:])
def test_fooof_degenerate_spectrum_gives_nan(setting):
    exp, off = aperiodic(np.zeros((2, 2500)), 250, setting)
    assert np.isnan(exp).all() and np.isnan(off).all()


@pytest.mark.parametrize("setting", CANDIDATES)
def test_zero_channel_gives_nan_and_is_left_out_of_region_means(setting):
    x = colored_noise(1.5, 5, 10, 250, seed=5)
    x[2] = 0.0                                   # one dead channel among five
    names = ["Fp1", "Fp2", "C3", "Pz", "O1"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")           # no RuntimeWarning allowed
        exp, off = aperiodic(x, 250, setting)
        emg = emg_proxy(x, 250)
        r_exp, r_emg = region_means(exp, names), region_means(emg, names)
    assert np.isnan(exp[2]) and np.isnan(off[2]) and np.isnan(emg[2])
    assert np.isfinite(r_exp["all"][0]) and r_exp["all"][1] == 4
    assert np.isfinite(r_emg["all"][0]) and r_emg["all"][1] == 4
    assert np.isnan(r_exp["central"][0]) and r_exp["central"][1] == 0   # C3 was its only electrode


def test_region_means_average_finite_values_only():
    r = region_means(np.array([1.0, np.nan, 3.0, np.inf]), ["Fp1", "Fp2", "F3", "Oz"])
    assert r["frontal"] == (2.0, 2) and r["all"] == (2.0, 2) and r["posterior"][1] == 0
