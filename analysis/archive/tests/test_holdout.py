"""Tests of analysis/archive/analysis/holdout.py: three changes together on participants set aside, simulated data only."""
import sys

import numpy as np
import pytest

from conftest import ROOT

pytest.importorskip("torch")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "analysis" / "archive" / "analysis"))
from model import fusion as delivered  # noqa: E402
from model.train_fusion import fit  # noqa: E402
from fusion import all_windows  # noqa: E402
from holdout import evaluate, main, measures_model, member_inputs, rank_ensemble  # noqa: E402
from test_fusion import table  # noqa: E402


def probas(n_people=40, n_trials=40, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n_people * n_trials).astype(float)
    who = np.repeat([f"P{p:03d}" for p in range(n_people)], n_trials)
    level = np.repeat(rng.standard_normal(n_people), n_trials)          # a person-wide offset of the delivered model
    noisy = lambda s: 1 / (1 + np.exp(-((y - 0.5) + s * rng.standard_normal(len(y)))))   # noqa: E731
    return y, who, 1 / (1 + np.exp(-((y - 0.5) + 2 * rng.standard_normal(len(y)) + level))), noisy(2.0), noisy(2.0)


def test_evaluate_scores_every_change_on_the_same_trials_and_applies_the_rule():
    y, who, base, rank, measures = probas()
    res = evaluate(y, who, base, rank, measures, n_boot=300)
    m, d = res["models"], res["differences"]
    assert set(m) == {"delivered", "ranking", "blend", "shift", "combined", "measures"}
    assert set(d) == {f"{c}_minus_delivered" for c in ("combined", "ranking", "blend", "shift")}
    assert res["n_trials"] == 1600 and res["n_participants"] == 40
    assert m["combined"]["balanced_accuracy"] > m["delivered"]["balanced_accuracy"] + 0.02
    assert d["combined_minus_delivered"]["ci"][0] > 0 and res["rule"]["deliver_the_three_changes"] is True
    same = evaluate(y, who, base, base, base, n_boot=200)
    assert same["differences"]["ranking_minus_delivered"]["difference"] == 0


def test_evaluate_does_not_deliver_changes_that_add_nothing():
    y, who, base, _, _ = probas(seed=1)
    rng = np.random.default_rng(5)
    res = evaluate(y, who, base, rng.uniform(0.3, 0.7, len(y)), rng.uniform(0.3, 0.7, len(y)), n_boot=300)
    assert res["rule"]["deliver_the_three_changes"] is False


def split_people(n=16, held=4, seed=3):
    trials, sessions = table(n, True, seed=seed)
    trials["arousal"] = trials.arousal_c + 5
    aside = {f"P{k:03d}" for k in range(n - held, n)}
    a, b = trials[~trials.participant_id.isin(aside)], trials[trials.participant_id.isin(aside)]
    return (all_windows(a, [s for s in sessions if s["pid"] not in aside]),
            all_windows(b, [s for s in sessions if s["pid"] in aside]))


def test_rank_ensemble_learns_on_the_training_participants_and_predicts_the_others():
    train, test = split_people()
    members = [fit(*train, epochs=6, seed=k) for k in (1, 2)]
    model = {"members": [{**w, **lg} for w, lg in members]}
    te, win, usable = test
    usable = usable.copy()
    usable[0] = False
    p = rank_ensemble(model, train, (te, win, usable))
    assert np.isnan(p[0]) and np.isfinite(p[1:]).all() and len(p) == 120
    hit = (p[1:] > 0.5) == (te.y.to_numpy()[1:] == 1)
    assert hit.mean() > 0.65
    x = member_inputs(model["members"][0], win, usable, te.participant_id.to_numpy())
    assert x.shape == (120, 128) and np.isnan(x[0]).all() and abs(np.nanmean(x[:30], axis=0)).max() < 1e-6
    base = delivered.predict_windows(model, win, usable, te.participant_id.to_numpy())
    assert np.isnan(base[0]) and np.corrcoef(base[1:], p[1:])[0, 1] > 0.5


def test_measures_model_reads_the_training_trials_only_and_skips_a_trial_without_a_measure():
    (tr, _, _), (te, _, _) = split_people()
    te = te.copy()
    te.loc[te.index[2], "s3"] = np.nan
    p = measures_model(tr, te, columns=("dhr", "eda", "s3"))
    assert np.isnan(p[2]) and np.isfinite(np.delete(p, 2)).all()
    hit = (np.delete(p, 2) > 0.5) == (np.delete(te.y.to_numpy(), 2) == 1)
    assert hit.mean() > 0.6                                               # s3 follows the rating in table(..., True)


def test_main_refuses_to_run_twice(tmp_path):
    out = tmp_path / "holdout.json"
    out.write_text("{}")
    with pytest.raises(SystemExit, match="run once"):
        main(["--sessions", "a", "--held", "b", "--split", "c", "--out", str(out)])
