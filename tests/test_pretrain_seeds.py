"""Tests of analysis/representation/pretrain_seeds.py: the gain of the wider alignment over several seeds."""
import sys

import numpy as np
import pytest

from conftest import ROOT

pytest.importorskip("torch")
sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
import pretrain  # noqa: E402
from pretrain_seeds import MODELS, summarise  # noqa: E402
from test_fusion import session, table  # noqa: E402


def runs(gain, seeds=(1, 2, 3), n_people=60, n_trials=40):
    """Per seed: a `fusion` at 60 % and a `fusion_pre` better by `gain` (in noise units)."""
    out = {}
    for k in seeds:
        rng = np.random.default_rng(k)
        y = rng.integers(0, 2, n_people * n_trials).astype(float)
        who = np.repeat([f"P{p:03d}" for p in range(n_people)], n_trials)
        proba = lambda noise: 1 / (1 + np.exp(-(y - 0.5 + noise * rng.standard_normal(len(y)))))   # noqa: E731
        out[k] = {"y": y, "who": who, "fusion": proba(2.0), "fusion_pre": proba(2.0 - gain)}
    return out


def test_summarise_sees_a_gain_shared_by_the_seeds_and_applies_the_rule():
    res = summarise(runs(1.2), n_boot=300)
    assert res["seeds"] == [1, 2, 3] and set(res["per_seed"]) == {"1", "2", "3"} and res["n_participants"] == 60
    assert res["mean_difference"] > 0.05 and res["ci"][0] > 0 and res["n_seeds_positive"] == 3
    assert res["rule"]["the_gain_holds"] is True
    assert np.isclose(res["mean_difference"], np.mean([v["difference"] for v in res["per_seed"].values()]))
    assert np.isclose(res["mean"]["fusion_pre"] - res["mean"]["fusion"], res["mean_difference"])
    assert all(res["mean_ci"][m][0] < res["mean"][m] < res["mean_ci"][m][1] for m in MODELS)
    assert res["ci"][1] - res["ci"][0] < res["per_seed"]["1"]["ci"][1] - res["per_seed"]["1"]["ci"][0] + 1e-9


def test_summarise_rejects_a_gain_that_is_not_there():
    same = runs(0.0)
    for r in same.values():
        r["fusion_pre"] = r["fusion"]
    res = summarise(same, n_boot=300)
    assert res["mean_difference"] == 0 and res["ci"] == [0.0, 0.0] and res["rule"]["the_gain_holds"] is False
    worse = summarise({k: {**r, "fusion": r["fusion_pre"], "fusion_pre": r["fusion"]} for k, r in runs(1.2).items()},
                      n_boot=300)
    assert worse["ci"][1] < 0 and worse["n_seeds_positive"] == 0 and worse["rule"]["the_gain_holds"] is False


def test_run_restricted_to_two_models_keeps_their_draws_and_gives_the_probabilities():
    trials, sessions = table(20, True)
    extra = [session(f"X{p:03d}", seed=500 + p) for p in range(4)]
    kw = dict(summaries=("dhr", "eda", "s3"), epochs=3, n_boot=50)
    full = pretrain.run(trials, sessions, extra, **kw)
    keep = {}
    part = pretrain.run(trials, sessions, extra, names=MODELS, keep=keep, **kw)
    assert set(part["models"]) == set(MODELS) and set(part["differences"]) == {"fusion_pre_minus_fusion"}
    for m in MODELS:
        assert part["models"][m]["balanced_accuracy"] == full["models"][m]["balanced_accuracy"]
    assert part["rule"]["replace_the_delivered_fusion"] is None
    assert set(keep) == {"y", "who", *MODELS} and len(keep["y"]) == 600 and np.isfinite(keep["fusion_pre"]).all()
    other = {}
    pretrain.run(trials, sessions, extra, names=MODELS, seed=1, keep=other, **kw)
    assert not np.allclose(other["fusion"], keep["fusion"])                # another seed is another draw
