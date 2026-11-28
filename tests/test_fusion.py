"""Tests of analysis/representation/fusion.py: the multimodal model and its paired comparison with the delivered one."""
import sys

import numpy as np
import pandas as pd
import pytest

from conftest import ROOT

torch = pytest.importorskip("torch")
sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
from fusion import (BODY_FS, DIM, MODALITIES, POST, PRE, centre_rows, loo_loss, paired_difference, run,  # noqa: E402
                    trial_windows)


def session(pid="P000", n_trials=30, seed=0, effect=None):
    """A session of noise; `effect` (one value per trial) is added to every signal during the video."""
    rng = np.random.default_rng(seed)
    T = n_trials * 22 + 30
    onset = 10 + 22 * np.arange(n_trials)
    fast = {k: rng.standard_normal(T * BODY_FS) for k in ("h", "resp", "eda")}
    clean = rng.standard_normal((T, 20))
    for a, e in zip(onset, np.zeros(n_trials) if effect is None else effect):
        clean[a:a + POST] += e
        for v in fast.values():
            v[a * BODY_FS:(a + POST) * BODY_FS] += e
    return {"pid": pid, "session": f"{pid}_day-1", "onset": onset.astype(float), "clean": clean.astype("float32"),
            "bad": np.zeros(T * BODY_FS, bool), "eda_bad": np.zeros(T * BODY_FS, bool),
            **{k: v.astype("float32") for k, v in fast.items()}}


def test_trial_windows_cover_the_seconds_before_the_video_and_the_video_only():
    s = session()
    s["clean"][:] = np.arange(len(s["clean"]))[:, None]
    s["h"][:] = np.arange(len(s["h"])) / BODY_FS
    win, ok = trial_windows(s, s["onset"])
    assert ok.all() and set(win) == set(MODALITIES)
    assert win["brain"].shape == (30, 20, PRE + POST - 1) and win["heart"].shape == (30, 1, (PRE + POST) * BODY_FS)
    a = int(s["onset"][3])
    assert win["brain"][3, 0, 0] == a - PRE and win["brain"][3, 0, -1] == a + POST - 2     # row j covers j..j+2 s
    assert win["heart"][3, 0, 0] == a - PRE and win["heart"][3, 0, -1] == a + POST - 1 / BODY_FS


def test_trial_windows_drop_a_trial_at_an_edge_or_on_an_unusable_sample():
    s = session()
    a = int(s["onset"][5])
    s["bad"][(a + 2) * BODY_FS] = True
    s["eda_bad"][(int(s["onset"][7]) - 1) * BODY_FS] = True
    onsets = np.concatenate([[2.0], s["onset"], [len(s["clean"]) - 3.0]])
    win, ok = trial_windows(s, onsets)
    assert list(np.flatnonzero(~ok)) == [0, 6, 8, 31]
    assert len(win["eda"]) == len(onsets) and np.isfinite(win["eda"]).all()


def test_loo_loss_is_lower_when_the_modalities_agree():
    g = torch.Generator().manual_seed(0)
    base = torch.nn.functional.normalize(torch.randn(24, DIM, generator=g), dim=1)
    group, t = torch.tensor([0] * 12 + [1] * 12), torch.tensor(np.log(10.0))
    agree = loo_loss([base, base, base, base], group, t)
    shuffled = loo_loss([base, base[torch.randperm(24, generator=g)], base, base.flip(0)], group, t)
    assert agree < 0.2 * shuffled


def test_centre_rows_z_scores_within_each_participant_and_zeroes_a_constant_column():
    x = np.array([[1.0, 5.0], [3.0, 5.0], [10.0, 1.0], [30.0, 3.0]])
    out = centre_rows(x, np.array(["a", "a", "b", "b"]))
    assert np.allclose(out[:, 0], [-1, 1, -1, 1] / np.sqrt(2)) and np.allclose(out[:2, 1], 0)


def test_paired_difference_sees_a_better_model_and_not_two_equal_ones():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 4000).astype(float)
    who = np.repeat(np.arange(100), 40)
    good, poor = y + rng.standard_normal(4000), y + 3 * rng.standard_normal(4000)
    proba = lambda s: 1 / (1 + np.exp(-(s - 0.5)))   # noqa: E731
    d = paired_difference(y, proba(good), proba(poor), who, n_boot=300)
    assert d["difference"] > 0.05 and d["ci"][0] > 0
    same = paired_difference(y, proba(poor), proba(poor), who, n_boot=300)
    assert same["difference"] == 0 and same["ci"] == [0.0, 0.0]


def table(n_people, informative, seed=0):
    rng = np.random.default_rng(seed)
    sessions, rows = [], []
    for p in range(n_people):
        effect = rng.standard_normal(30)
        s = session(f"P{p:03d}", seed=seed * 1000 + p, effect=effect if informative else None)
        sessions.append(s)
        rows.append(pd.DataFrame({"participant_id": s["pid"], "session": s["session"], "onset": s["onset"],
                                  "video": [f"v{k}" for k in rng.permutation(30)],
                                  "y": (effect > np.median(effect)).astype(float), "arousal_c": effect,
                                  "dhr": rng.standard_normal(30), "eda": rng.standard_normal(30),
                                  "s3": informative * effect + 2 * rng.standard_normal(30)}))
    return pd.concat(rows, ignore_index=True), sessions


def test_run_learns_from_the_signals_and_applies_the_rule():
    trials, sessions = table(20, True)
    trials.loc[3, "y"] = np.nan                      # an unrated trial is left out of the scores
    res = run(trials, sessions, summaries=("dhr", "eda", "s3"), epochs=10, n_boot=200)
    m = res["models"]
    assert set(m) == {"heart_eda", "summaries", "brain", "body", "fusion", "fusion_summaries"}
    assert m["fusion"]["balanced_accuracy"] > 0.7 and abs(m["heart_eda"]["balanced_accuracy"] - 0.5) < 0.08
    assert m["fusion"]["n_trials"] == 599 and m["fusion"]["n_participants"] == 20
    d = res["differences"]
    assert set(d) == {"fusion_summaries_minus_heart_eda", "fusion_summaries_minus_summaries", "fusion_minus_heart_eda"}
    assert d["fusion_summaries_minus_heart_eda"]["ci"][0] > 0 and res["rule"]["replace_the_delivered_model"] is True
    assert res["exploratory"] is True and res["window_s"] == [-PRE, POST]


def test_run_stays_at_chance_and_keeps_the_delivered_model_without_information():
    trials, sessions = table(20, False, seed=1)
    res = run(trials, sessions, summaries=("dhr", "eda", "s3"), epochs=4, n_boot=200)
    assert abs(res["models"]["fusion"]["balanced_accuracy"] - 0.5) < 0.08
    assert res["rule"]["replace_the_delivered_model"] is False
