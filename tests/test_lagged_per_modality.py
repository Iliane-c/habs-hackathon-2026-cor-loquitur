"""Tests of variants.lagged with one lag per body modality and of --jepa-lags: simulated data only."""
import sys

import numpy as np
import pytest

from conftest import ROOT

sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
import pretrain_seeds  # noqa: E402
import variants  # noqa: E402
from inputs import BODY_FS  # noqa: E402


def session(n=20 * BODY_FS):
    t = np.arange(n, dtype="float32")
    return {"h": t.copy(), "resp": t.copy(), "eda": t.copy(), "brain": t.copy(),
            "bad": np.zeros(n, bool), "eda_bad": np.zeros(n, bool)}


def test_each_modality_moves_by_its_own_lag_and_the_brain_does_not():
    s = variants.lagged(session(), {"heart": 2, "resp": 4, "eda": 5})
    assert s["h"][0] == 2 * BODY_FS and s["resp"][0] == 4 * BODY_FS and s["eda"][0] == 5 * BODY_FS
    assert s["brain"][0] == 0
    assert s["bad"][-4 * BODY_FS:].all() and not s["bad"][-4 * BODY_FS - 1]
    assert s["eda_bad"][-5 * BODY_FS:].all() and not s["eda_bad"][-5 * BODY_FS - 1]


def test_one_lag_is_the_same_as_before():
    one, three = variants.lagged(session(), 3), variants.lagged(session(), {"heart": 3, "resp": 3, "eda": 3})
    for k in one:
        assert np.array_equal(one[k], three[k])


def test_the_lags_name_the_three_modalities():
    with pytest.raises(AssertionError, match="one lag per body modality"):
        variants.lagged(session(), {"heart": 2, "eda": 4})
    base = ["--sessions", "s", "--extra", "e", "--split", "x", "--out", "o", "--embeddings", "--jepa"]
    with pytest.raises(AssertionError, match="--jepa-lags"):
        pretrain_seeds.main([*base, "--jepa-lags", "heart=2", "resp=4", "skin=4"])


def test_lagged_windows_keep_the_usable_trials_and_fall_back_to_the_own_window():
    from inputs import PRE, POST, lagged_windows, trial_windows
    n = 60
    s = {"clean": np.random.default_rng(0).random((n, 3)).astype("float32"),
         "h": np.arange(n * BODY_FS, dtype="float32"), "resp": np.arange(n * BODY_FS, dtype="float32"),
         "eda": np.arange(n * BODY_FS, dtype="float32"), "bad": np.zeros(n * BODY_FS, bool),
         "eda_bad": np.zeros(n * BODY_FS, bool)}
    onsets = np.array([10.0, n - POST])                 # the second has no later window
    own, ok = trial_windows(s, onsets)
    got, ok_lag = lagged_windows(s, onsets, 6)
    assert np.array_equal(ok, ok_lag) and ok.all()
    assert got["heart"][0, 0, 0] == (10 - PRE + 6) * BODY_FS and np.array_equal(got["brain"][0], own["brain"][0])
    assert np.array_equal(got["heart"][1], own["heart"][1])
