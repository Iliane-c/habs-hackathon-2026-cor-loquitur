"""Tests of the schedule of the alignment (fusion.train_encoders with `schedule`, analysis/representation/negatives.py)."""
import sys

import numpy as np
import pytest

from conftest import ROOT

torch = pytest.importorskip("torch")
sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
import negatives  # noqa: E402
import pretrain  # noqa: E402
from fusion import MODALITIES, WARMUP, train_encoders, warmup_cosine  # noqa: E402
from test_fusion import table  # noqa: E402


def test_the_step_rises_then_follows_a_cosine_down_to_zero():
    total = 200
    f = np.array([warmup_cosine(s, total) for s in range(total)])
    rise = int(total * WARMUP)
    assert WARMUP == 0.1 and np.allclose(f[:rise], np.arange(1, rise + 1) / rise)
    assert f[rise] == pytest.approx(1.0) and (np.diff(f[rise:]) <= 1e-12).all() and f[-1] < 0.001
    assert warmup_cosine(0, 3) == 1.0 and warmup_cosine(2, 3) == pytest.approx(0.5)     # a rise of one step


def test_the_encoders_train_with_the_schedule():
    _, sessions = table(4, True)
    data = [pretrain.dense_windows(s) for s in sessions]
    plain = train_encoders(data, 2, np.random.default_rng(0))
    scheduled = train_encoders(data, 2, np.random.default_rng(0), schedule=True)
    assert set(scheduled) == set(MODALITIES)
    assert any(not torch.equal(p, q) for p, q in zip(plain["brain"].parameters(), scheduled["brain"].parameters()))


def test_run_with_the_schedule_scores_the_same_trials_and_goes_alone():
    trials, sessions = table(10, True)
    trials["arousal"] = trials.arousal_c + 5
    args = dict(summaries=("dhr", "eda", "s3"), epochs=2, n_boot=10, names=("fusion_pre",), seed=3)
    plain, changed = {}, {}
    pretrain.run(trials, sessions, [], keep=plain, **args)
    pretrain.run(trials, sessions, [], keep=changed, schedule=True, **args)
    assert np.array_equal(plain["y"], changed["y"]) and not np.allclose(plain["fusion_pre"], changed["fusion_pre"])
    with pytest.raises(AssertionError, match="apart"):
        pretrain.run(trials, sessions, [], schedule=True, exclude_overlap=True, **args)


def test_the_inner_loop_passes_the_change_to_run(monkeypatch):
    seen = []
    monkeypatch.setattr(pretrain, "run", lambda *a, **k: seen.append(k) or {"models": {"fusion_pre": {"balanced_accuracy": 0.5}}})
    trials, sessions = table(4, True)
    negatives.inner_score(trials, sessions, [], {"P000", "P001"}, 1, True, 2, change="schedule")
    negatives.inner_score(trials, sessions, [], {"P000", "P001"}, 1, False, 2, change="overlap")
    assert seen[0]["schedule"] is True and "exclude_overlap" not in seen[0]
    assert seen[1]["exclude_overlap"] is False and "schedule" not in seen[1]
