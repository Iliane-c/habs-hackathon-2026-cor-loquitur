"""Tests of analysis/representation/stack.py: simulated seed files only."""
import sys

import numpy as np

from conftest import ROOT

sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
import stack  # noqa: E402


def runs(who, y, rng, seeds=(1, 2)):
    return {k: {"y": y, "who": who, "fold": np.arange(len(y)) % 5, "fusion_pre": rng.random(len(y))} for k in seeds}


def test_stack_is_the_mean_of_four_members_and_the_rule_needs_a_positive_interval():
    rng = np.random.default_rng(0)
    who = np.repeat([f"P{i:03d}" for i in range(30)], 20)
    y = np.tile([0.0, 1.0], 300)
    x = rng.standard_normal((600, 3)) + y[:, None]
    out = stack.summarise(runs(who, y, rng), runs(who, y, rng), x, n_boot=50)
    assert set(out["models"]) == {"fusion", "body", "logistic", "boosting", "reference", "stack"}
    assert out["rule"]["passes_on_these_seeds"] == (out["stack_minus_reference"]["ci"][0] > 0)
    assert len(out["correlations"]) == 6


def test_stack_refuses_seed_files_of_other_groups():
    rng = np.random.default_rng(1)
    who = np.repeat([f"P{i:03d}" for i in range(10)], 4)
    y = np.tile([0.0, 1.0], 20)
    bad = runs(who, y, rng)
    bad[1]["fold"] = (bad[1]["fold"] + 1) % 5
    try:
        stack.summarise(runs(who, y, rng), bad, rng.standard_normal((40, 2)), n_boot=10)
    except AssertionError as err:
        assert "groups" in str(err)
    else:
        raise AssertionError("expected a refusal")


def test_the_combined_candidate_shifts_the_stack_by_the_median_of_each_session():
    rng = np.random.default_rng(2)
    who = np.repeat([f"P{i:03d}" for i in range(30)], 20)
    session = np.array([f"{p}_{k % 2}" for k, p in enumerate(who)])
    y = np.tile([0.0, 1.0], 300)
    x = rng.standard_normal((600, 3)) + y[:, None]
    out = stack.summarise(runs(who, y, rng), runs(who, y, rng), x, n_boot=50, session=session)
    assert out["candidate"] == "combined" and "combined_minus_reference" in out and "combined" in out["models"]


def test_trial_weights_grow_with_the_distance_to_the_median_and_average_one():
    rating = np.array([1.0, 2.0, 3.0, 0.0, 0.0, 4.0])
    who = np.array(["a", "a", "a", "b", "b", "b"])
    w = stack.trial_weights(rating, who, np.arange(6))
    assert np.isclose(w.mean(), 1) and w[1] == 0 and w[0] == w[2] and w[5] > w[0]


def test_trial_weighted_members_are_compared_with_the_same_members_unweighted():
    rng = np.random.default_rng(6)
    who = np.repeat([f"P{i:03d}" for i in range(20)], 20)
    y = np.tile([0.0, 1.0], 200)
    rating = y * 3 + rng.integers(0, 3, 400) - 2.5

    def emb_runs():
        return {k: {"y": y, "who": who, "fold": np.repeat(np.arange(20) % 5, 20), "fusion_pre": rng.random(400),
                    "rating": rating, "emb_fusion_pre": rng.standard_normal((5, 400, 4)) + y[None, :, None]}
                for k in (1, 2)}
    out = stack.summarise(emb_runs(), emb_runs(), rng.standard_normal((400, 3)), n_boot=20, session=who.copy(),
                          weigh_trials=True)
    assert out["candidate"] == "trial_weighted" and "trial_weighted_minus_unweighted" in out
    assert out["models"]["unweighted"]["balanced_accuracy"] > 0.6


def test_place_goes_from_zero_to_one_within_each_session():
    onset = np.array([30.0, 10.0, 20.0, 5.0, 50.0])
    session = np.array(["a", "a", "a", "b", "b"])
    assert np.allclose(stack.place(onset, session), [1.0, 0.0, 0.5, 0.0, 1.0])


def test_position_adds_the_place_and_is_compared_with_the_trial_weighted_model():
    rng = np.random.default_rng(7)
    who = np.repeat([f"P{i:03d}" for i in range(20)], 20)
    y = np.tile([0.0, 1.0], 200)
    r = runs(who, y, rng)
    for v in r.values():
        v["rating"] = y * 3 + rng.integers(0, 3, 400) - 2.5
        v["emb_fusion_pre"] = [rng.standard_normal((400, 4)) + y[:, None] for _ in range(5)]
    out = stack.summarise(r, r, rng.standard_normal((400, 3)), n_boot=20, session=who.copy(), weigh_trials=True,
                          position=rng.random(400))
    assert out["candidate"] == "position" and "position_minus_trial_weighted" in out
    assert {"trial_weighted", "position", "combined"} <= set(out["models"])


def test_the_fifth_member_needs_position():
    rng = np.random.default_rng(8)
    who = np.repeat([f"P{i:03d}" for i in range(10)], 4)
    y = np.tile([0.0, 1.0], 20)
    try:
        stack.summarise(runs(who, y, rng), runs(who, y, rng), rng.standard_normal((40, 2)), n_boot=10,
                        session=who, jepa=runs(who, y, rng))
    except AssertionError as err:
        assert "position" in str(err)
    else:
        raise AssertionError("expected a refusal")


def test_jepa_member_joins_position_and_needs_the_same_groups():
    rng = np.random.default_rng(6)
    who = np.repeat([f"P{i:03d}" for i in range(30)], 20)
    y = np.tile([0.0, 1.0], 300)
    x = rng.standard_normal((600, len(stack.decode.SETS["all"]))) + y[:, None]

    def seeded():
        r = runs(who, y, rng)
        for v in r.values():
            v["rating"] = y + rng.random(600)
            v["emb_fusion_pre"] = [rng.standard_normal((600, 4)) for _ in range(5)]
        return r
    fusion, body, jepa = seeded(), seeded(), seeded()
    out = stack.summarise(fusion, body, x, n_boot=50, session=who, weigh_trials=True,
                          position=rng.random(600), jepa=jepa)
    assert out["candidate"] == "jepa" and "jepa_minus_position" in out
    assert {"jepa_member", "fusion_member"} <= set(out["models"])
    jepa[1]["fold"] = (np.arange(600) + 1) % 5
    try:
        stack.summarise(fusion, body, x, n_boot=50, session=who, weigh_trials=True, position=rng.random(600), jepa=jepa)
    except AssertionError:
        return
    raise AssertionError("other groups were accepted")


def seeded_members(n_members=4, seed=7):
    rng = np.random.default_rng(seed)
    who = np.repeat([f"P{i:03d}" for i in range(30)], 20)
    y = np.tile([0.0, 1.0], 300)
    x = rng.standard_normal((600, len(stack.decode.SETS["all"]))) + y[:, None]

    def seeded():
        r = runs(who, y, rng)
        for v in r.values():
            v["rating"] = y + rng.random(600)
            v["emb_fusion_pre"] = [rng.standard_normal((600, 4)) for _ in range(5)]
        return r
    return who, x, rng, [seeded() for _ in range(n_members)]


def test_flow_candidates_beside_jepa():
    who, x, rng, (fusion, body, jepa, flow) = seeded_members()
    out = stack.summarise(fusion, body, x, n_boot=50, session=who, weigh_trials=True,
                          position=rng.random(600), jepa=jepa, flow=flow)
    assert {"jepa", "flow_instead", "flow_sixth"} <= set(out["models"])


def test_flow_needs_jepa_and_the_same_groups():
    import pytest
    who, x, rng, (fusion, body, jepa, flow) = seeded_members(seed=8)
    with pytest.raises(AssertionError):
        stack.summarise(fusion, body, x, n_boot=50, session=who, weigh_trials=True, position=rng.random(600), flow=flow)
    flow[1]["fold"] = (np.arange(600) + 1) % 5
    with pytest.raises(AssertionError):
        stack.summarise(fusion, body, x, n_boot=50, session=who, weigh_trials=True, position=rng.random(600),
                        jepa=jepa, flow=flow)


def test_peak_end_reads_the_peak_end_inputs_of_jepa_and_flow():
    who, x, rng, (fusion, body, jepa, flow) = seeded_members(seed=9)
    for runs_ in (jepa, flow):
        for v in runs_.values():
            v["emb_pe_fusion_pre"] = [e + y_shift for e, y_shift in
                                      zip(v["emb_fusion_pre"], [np.asarray(v["y"])[:, None]] * 5)]
    keep = {}
    out = stack.summarise(fusion, body, x, n_boot=50, session=who, weigh_trials=True, position=rng.random(600),
                          jepa=jepa, flow=flow, peak_end=True, keep=keep)
    assert "flow_sixth_pe" in out["models"]
    assert not np.allclose(keep["proba"]["flow_sixth_pe"], keep["proba"]["flow_sixth"])


def test_pretrain_seeds_peak_end_needs_embeddings():
    import pytest
    import pretrain_seeds
    base = ["--sessions", "s", "--extra", "e", "--split", "p", "--out", "o"]
    assert pretrain_seeds.options([*base, "--embeddings", "--jepa", "--peak-end"]).peak_end
    with pytest.raises((SystemExit, AssertionError)):
        pretrain_seeds.options([*base, "--peak-end"])
