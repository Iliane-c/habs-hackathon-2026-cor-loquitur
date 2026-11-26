"""Tests of analysis/archive/analysis/exponents.py: coupling of the EEG and cardiac 1/f exponents."""
import sys

import numpy as np
import pandas as pd

from conftest import ROOT

sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "analysis" / "archive" / "analysis"))
from exponents import block_table, cardiac_exponent, run  # noqa: E402


def beats_with_slope(beta, seconds=1800, seed=0):
    """Beat times whose R-R series has a power spectrum in 1/f^beta."""
    rng = np.random.default_rng(seed)
    n = int(seconds * 4)
    f = np.fft.rfftfreq(n, 1 / 4)
    spec = np.zeros(len(f), complex)
    spec[1:] = (rng.standard_normal(len(f) - 1) + 1j * rng.standard_normal(len(f) - 1)) / f[1:] ** (beta / 2)
    x = np.fft.irfft(spec, n)
    rr = 0.85 + 0.05 * x / x.std()
    grid = np.arange(n) / 4
    t, out = 0.0, []
    while t < seconds - 2:
        out.append(t)
        t += float(np.interp(t, grid, rr))
    return np.array(out)


def test_cardiac_exponent_recovers_the_spectral_slope_of_the_intervals():
    for beta in (0.5, 1.5):
        est = np.median([cardiac_exponent(beats_with_slope(beta, seed=s), 0, 1800) for s in range(5)])
        assert abs(est - beta) < 0.3, (beta, est)
    short = beats_with_slope(1.0, seed=9)
    assert np.isfinite(cardiac_exponent(short, 0, 180))


def test_cardiac_exponent_is_nan_when_the_beats_cover_too_little_of_the_window():
    t = beats_with_slope(1.0, seed=1)
    gap = t[(t < 60) | (t > 150)]
    assert np.isnan(cardiac_exponent(gap, 0, 180))


def test_block_table_cuts_whole_three_minute_blocks_and_averages_their_trials():
    t = beats_with_slope(1.0, seconds=700, seed=2)
    trials = pd.DataFrame({"onset": [10.0, 100.0, 200.0, 400.0, 590.0], "arousal": [1, 3, 5, 7, 9],
                           "exp_0_all_video": [1.0, 2.0, 3.0, 4.0, 5.0], "emg_all_video": 0.0,
                           "keep_eeg": [True, True, True, False, True]})
    b = block_table(trials, t, duration=700.0)
    assert list(b.block) == [0, 1, 2]                            # 540-700 s is not a whole block
    assert np.allclose(b.arousal, [2, 5, np.nan], equal_nan=True)
    assert np.allclose(b.eeg_exp, [1.5, 3.0, np.nan], equal_nan=True)
    assert np.all(np.isfinite(b.card_exp))


def simulated(seed=0, coupling=0.5, interaction=0.4, n=60, n_blocks=5):
    rng = np.random.default_rng(seed)
    sessions, blocks = [], []
    for i in range(n):
        trait = rng.normal()
        for day in (1, 2):
            e = trait + rng.normal(0, 0.5)
            sessions.append({"participant_id": f"P{i:03d}", "session": f"P{i:03d}_day-{day}", "day": day,
                             "eeg_exp": e, "card_exp": coupling * e + rng.normal(0, 0.5),
                             "emg": rng.normal(), "leak": rng.normal()})
            for k in range(n_blocks):
                eb, ab = e + rng.normal(0, 0.5), rng.normal(5, 1)
                ac = ab - 5
                blocks.append({"participant_id": f"P{i:03d}", "session": f"P{i:03d}_day-{day}", "block": k,
                               "eeg_exp": eb, "arousal": ab, "emg": rng.normal(), "leak": 0.0,
                               "card_exp": (coupling + interaction * ac) * eb + rng.normal(0, 0.3)})
    return pd.DataFrame(sessions), pd.DataFrame(blocks)


def test_run_finds_the_simulated_coupling_and_its_change_with_arousal():
    s, b = simulated(seed=3)
    r = run(s, b, n_boot=300)
    assert r["exploratory"]
    assert r["between"]["ci"][0] > 0 and r["within_days"]["ci"][0] > 0
    assert r["blocks"]["ci"]["eeg_w:arousal_w"][0] > 0 and 0 <= r["between"]["p"] < 0.05
    s0, b0 = simulated(seed=4, coupling=0.0, interaction=0.0)
    r0 = run(s0, b0, n_boot=300)
    assert r0["blocks"]["p"]["eeg_w:arousal_w"] > 0.01 and r0["between"]["ci"][0] < 0 < r0["between"]["ci"][1]
