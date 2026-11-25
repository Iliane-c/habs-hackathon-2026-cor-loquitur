"""Tests of extraction/sdg.py: continuous EEG band-power series for the brain-heart SDG model."""
import numpy as np

from extraction.sdg import BANDS, REGIONS, band_series, sdg_table

FS = 250


def test_band_series_puts_a_10_hz_sine_in_alpha_at_one_second_steps():
    t = np.arange(60 * FS) / FS
    x = np.vstack([2.0 * np.sin(2 * np.pi * 10 * t), np.zeros_like(t)])
    times, power = band_series(x, FS)
    assert np.allclose(np.diff(times), 1.0) and times[0] == 1.0
    assert set(power) == set(BANDS) and power["alpha"].shape == (2, len(times))
    assert np.allclose(power["alpha"][0], 2.0, rtol=0.1)          # sine of amplitude 2: variance 2
    assert np.all(power["beta"][0] < 0.05 * power["alpha"][0])
    assert np.all(np.isnan(power["alpha"][1]))                    # a flat channel is dead, not zero power


def test_sdg_table_has_one_row_per_second_and_region_means_per_band():
    rng = np.random.default_rng(0)
    eeg = rng.normal(0, 1, (3, 30 * FS))
    eeg[2] *= 3                                                  # the posterior channel is louder
    tab = sdg_table(eeg, ["Fz", "Cz", "Oz"], FS)
    assert list(tab.columns) == ["t", *(f"pow_{b}_{r}" for b in BANDS for r in REGIONS)]
    assert len(tab) == 29 and tab.t.iloc[0] == 1.0
    assert (tab.pow_beta_posterior > 4 * tab.pow_beta_frontal).all()
    assert np.allclose(tab.pow_beta_all, (tab.pow_beta_frontal + tab.pow_beta_central + tab.pow_beta_posterior) / 3)
