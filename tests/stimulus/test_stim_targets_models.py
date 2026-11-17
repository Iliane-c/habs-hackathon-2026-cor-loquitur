import numpy as np
import pandas as pd

from stimulus import models, targets
from stimulus.config import Config

FAST = Config(n_folds=5, n_repeats=2, n_perm=60, n_boot=200)


def _labels():
    rows = []
    for p, bias in enumerate([0.0, 3.0]):          # person 1 uses the scale 3 points higher
        for clip, value in (("a", 2.0), ("b", 6.0)):
            rows.append({"participant_id": f"P{p}", "video": clip, "rating_arousal": value + bias})
    rows.append({"participant_id": "P0", "video": "a", "rating_arousal": 2.0})     # a repeated viewing
    return pd.DataFrame(rows)


def test_centering_removes_each_person_scale_bias():
    t = targets.clip_targets(_labels(), ["P0", "P1"], center=True)
    raw = targets.clip_targets(_labels(), ["P0", "P1"], center=False)
    assert t.target_sd.max() < 1e-9                # both people agree once centred
    assert raw.target_sd.min() > 1                 # they do not before
    assert (t.n_raters == 2).all()                 # a repeated viewing counts once


def test_targets_use_only_the_given_participants_and_min_raters():
    t = targets.clip_targets(_labels(), ["P0"], min_raters=1)
    assert set(t.index) == {"a", "b"} and (t.n_raters == 1).all()
    assert targets.clip_targets(_labels(), ["P0"], min_raters=2).empty


def _clips(n=120, signal=1.0, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6))
    truth = X[:, 0] - 0.5 * X[:, 1]
    y_fit = signal * truth + rng.normal(0, 0.5, n)
    y_eval = signal * truth + rng.normal(0, 0.5, n)
    return X, y_fit, y_eval


def test_content_with_signal_is_detected():
    X, y_fit, y_eval = _clips(signal=1.0)
    res = models.evaluate(X, y_fit, y_eval, FAST)
    assert res["r"] > 0.7 and models.decide(res)


def test_content_without_signal_is_not_detected():
    X, y_fit, y_eval = _clips(signal=0.0)
    res = models.evaluate(X, y_fit, y_eval, FAST)
    assert not models.decide(res)


def test_predictions_never_use_the_evaluation_ratings():
    X, y_fit, _ = _clips()
    a = models.out_of_fold(X, y_fit, FAST)
    b = models.out_of_fold(X, y_fit, FAST)
    assert np.allclose(a, b)                       # deterministic, and y_eval is not an input


def test_compare_finds_the_better_feature_set():
    X, y_fit, y_eval = _clips()
    good = models.out_of_fold(X, y_fit, FAST)
    bad = models.out_of_fold(X[:, 2:], y_fit, FAST)   # drops the informative columns
    diff = models.compare(good, bad, y_eval, 300, 0)
    assert diff["difference"] > 0 and diff["ci"][0] > 0


def test_rater_agreement_is_perfect_for_identical_groups():
    t = pd.DataFrame({"target": [1.0, 2.0, 4.0]}, index=["a", "b", "c"])
    assert abs(targets.rater_agreement(t, t)["pearson"] - 1) < 1e-12


def test_grouped_folds_hold_out_whole_groups():
    groups = np.repeat(np.arange(12), 3)
    for train, test in models.folds(len(groups), 5, 0, groups):
        assert not set(groups[train]) & set(groups[test])


def _siblings(n_themes=100, per_theme=3, seed=0):
    """Clips of a theme look alike and share an arousal unrelated to how they look."""
    rng = np.random.default_rng(seed)
    look = rng.normal(size=(n_themes, 200))
    arousal = rng.normal(size=n_themes)
    theme = np.repeat(np.arange(n_themes), per_theme)
    X = look[theme] + rng.normal(0, 0.1, (len(theme), 200))
    return X, arousal[theme] + rng.normal(0, 0.2, len(theme)), arousal[theme] + rng.normal(0, 0.2, len(theme)), theme


def test_holding_out_themes_removes_the_sibling_shortcut():
    X, y_fit, y_eval, theme = _siblings()
    by_clip = models._r(models.out_of_fold(X, y_fit, FAST), y_eval)
    by_theme = models._r(models.out_of_fold(X, y_fit, FAST, groups=theme), y_eval)
    assert by_clip > 0.8 and by_theme < by_clip - 0.5   # siblings, not content, carried the score


def test_holm_adjusts_in_order():
    adj = models.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj == {"a": 0.03, "b": 0.06, "c": 0.06}
