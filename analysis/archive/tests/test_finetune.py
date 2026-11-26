"""Tests of analysis/archive/analysis/finetune.py: encoders trained with the ratings, against the frozen fusion."""
import sys

import numpy as np
import pytest

from conftest import ROOT

torch = pytest.importorskip("torch")
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "analysis" / "archive" / "analysis"))
from finetune import Classifier, centre_groups, run, session_data, supervise  # noqa: E402
from fusion import MODALITIES, all_windows  # noqa: E402
from test_fusion import table  # noqa: E402


def test_centre_groups_removes_the_mean_of_each_session():
    z = torch.tensor([[1.0, 5.0], [3.0, 7.0], [10.0, 0.0], [20.0, 2.0], [30.0, 4.0]])
    out = centre_groups(z, torch.tensor([0, 0, 1, 1, 1]))
    assert torch.allclose(out, torch.tensor([[-1.0, -1.0], [1.0, 1.0], [-10.0, -2.0], [0.0, 0.0], [10.0, 2.0]]))


def test_the_classifier_ignores_a_shift_common_to_a_whole_session():
    torch.manual_seed(0)
    c = Classifier(None).eval()
    win = {"brain": torch.randn(6, 20, 14), **{m: torch.randn(6, 1, 60) for m in MODALITIES[1:]}}
    group = torch.tensor([0, 0, 0, 1, 1, 1])
    with torch.no_grad():
        a = c(win, group)
        z = c.embed(win)
        b = c.out(centre_groups(z + torch.randn(1, z.shape[1]), group)).squeeze(1)
    assert a.shape == (6,) and torch.allclose(a, b, atol=1e-5)


def data(n_people, informative, seed):
    trials, sessions = table(n_people, informative, seed)
    trials, win, usable = all_windows(trials, sessions)
    rated = usable & trials.y.notna().to_numpy()
    return session_data(win, trials.y.to_numpy(float), trials.session.to_numpy(), rated)


def test_supervise_learns_a_signal_and_keeps_its_best_epoch():
    d = data(20, True, 0)
    model, info = supervise(None, d[:16], d[16:], max_epochs=12, patience=3, rng=np.random.default_rng(0))
    assert info["val_auc"] > 0.8 and 1 <= info["best_epoch"] <= info["epochs_run"] <= 12
    assert not model.training


def test_supervise_stops_early_when_there_is_nothing_to_learn():
    d = data(20, False, 1)
    _, info = supervise(None, d[:16], d[16:], max_epochs=30, patience=2, rng=np.random.default_rng(0))
    assert info["epochs_run"] < 30 and abs(info["val_auc"] - 0.5) < 0.15


def test_run_scores_every_model_on_the_same_trials_and_applies_the_rule():
    trials, sessions = table(20, True)
    res = run(trials, sessions, summaries=("dhr", "eda", "s3"), epochs=6, max_epochs=10, patience=3, n_boot=200)
    m = res["models"]
    assert set(m) == {"heart_eda", "fusion", "finetune", "scratch"}
    assert len({v["n_trials"] for v in m.values()}) == 1 and m["fusion"]["n_trials"] == 600
    assert m["finetune"]["balanced_accuracy"] > 0.7 and m["scratch"]["balanced_accuracy"] > 0.7
    assert set(res["differences"]) == {"finetune_minus_fusion", "scratch_minus_fusion", "finetune_minus_heart_eda"}
    assert isinstance(res["rule"]["replace_the_frozen_fusion"], bool) and res["exploratory"] is True
    assert len(res["early_stopping"]["finetune"]) == 5


def test_run_keeps_the_frozen_fusion_without_information():
    trials, sessions = table(20, False, seed=1)
    res = run(trials, sessions, summaries=("dhr", "eda", "s3"), epochs=3, max_epochs=6, patience=2, n_boot=200)
    assert abs(res["models"]["finetune"]["balanced_accuracy"] - 0.5) < 0.08
    assert res["rule"]["replace_the_frozen_fusion"] is False
