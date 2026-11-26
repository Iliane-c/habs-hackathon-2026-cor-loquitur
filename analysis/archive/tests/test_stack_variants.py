"""Tests of analysis/archive/analysis/stack_variants.py (analysis/stack.py before 25 November 2026): simulated seed files only."""
import sys

import numpy as np

from conftest import ROOT

sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "analysis" / "archive" / "analysis"))
import stack_variants as stack  # noqa: E402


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


def test_weight_grid_sums_to_one():
    g = stack.weight_grid()
    assert len(g) == 286 and np.allclose(g.sum(1), 1)


def test_learned_weights_are_chosen_without_the_group_they_score():
    rng = np.random.default_rng(2)
    who = np.repeat([f"P{i:03d}" for i in range(30)], 20)
    y = np.tile([0.0, 1.0], 300)
    session = who.copy()
    good = np.clip(0.5 + 0.3 * (y - 0.5) + 0.1 * rng.standard_normal(600), 0, 1)
    members = np.vstack([good, rng.random(600), rng.random(600), rng.random(600)])
    group = np.repeat(np.arange(30) % 5, 20)
    p, w = stack.learned(members, y, who, session, group)
    assert np.isfinite(p).all() and w.shape == (5, 4)
    assert (w[:, 0] >= 0.5).all()
    out = stack.summarise(runs(who, y, rng), runs(who, y, rng), rng.standard_normal((600, 3)), n_boot=20,
                          session=session, weights=True)
    assert out["candidate"] == "weighted" and "weighted_minus_combined" in out


def test_logit_mean_is_compared_with_the_combined_model():
    rng = np.random.default_rng(3)
    who = np.repeat([f"P{i:03d}" for i in range(20)], 20)
    y = np.tile([0.0, 1.0], 200)
    out = stack.summarise(runs(who, y, rng), runs(who, y, rng), rng.standard_normal((400, 3)), n_boot=20,
                          session=who.copy(), logit=True)
    assert out["candidate"] == "logit" and "logit_minus_combined" in out


def test_ranked_regressions_are_compared_with_the_combined_model():
    rng = np.random.default_rng(4)
    who = np.repeat([f"P{i:03d}" for i in range(20)], 20)
    y = np.tile([0.0, 1.0], 200)
    rating = y * 3 + rng.integers(0, 3, 400)

    def emb_runs():
        return {k: {"y": y, "who": who, "fold": np.repeat(np.arange(20) % 5, 20), "fusion_pre": rng.random(400),
                    "rating": rating, "emb_fusion_pre": rng.standard_normal((5, 400, 4)) + y[None, :, None]}
                for k in (1, 2)}
    out = stack.summarise(emb_runs(), emb_runs(), rng.standard_normal((400, 3)), n_boot=20, session=who.copy(),
                          ranked=True)
    assert out["candidate"] == "ranked" and "ranked_minus_combined" in out
    assert out["models"]["ranked"]["balanced_accuracy"] > 0.6


def test_more_seeds_are_compared_with_the_combined_model():
    rng = np.random.default_rng(5)
    who = np.repeat([f"P{i:03d}" for i in range(20)], 20)
    y = np.tile([0.0, 1.0], 200)
    out = stack.summarise(runs(who, y, rng), runs(who, y, rng), rng.standard_normal((400, 3)), n_boot=20,
                          session=who.copy(), more=(runs(who, y, rng, (3, 4)), runs(who, y, rng, (3, 4))))
    assert out["candidate"] == "more" and "more_minus_combined" in out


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


def test_phasic_is_the_peak_after_the_onset_minus_the_last_second_before():
    eda = np.zeros((2, 1, 60))
    eda[0, 0, 24:44] = 2.0
    eda[1, 0, 16:20] = 1.0
    assert np.allclose(stack.phasic(eda), [2.0, -1.0])


def test_session_centred_inputs_are_compared_with_the_delivered_model():
    rng = np.random.default_rng(7)
    who = np.repeat([f"P{i:03d}" for i in range(20)], 20)
    y = np.tile([0.0, 1.0], 200)
    rating = y * 3 + rng.integers(0, 3, 400) - 2.5
    session = np.array([f"{p}_d{1 + (i % 20 >= 10)}" for i, p in enumerate(who)])

    def emb_runs():
        return {k: {"y": y, "who": who, "fold": np.repeat(np.arange(20) % 5, 20), "fusion_pre": rng.random(400),
                    "rating": rating, "emb_fusion_pre": rng.standard_normal((5, 400, 4)) + y[None, :, None]}
                for k in (1, 2)}
    out = stack.summarise(emb_runs(), emb_runs(), rng.standard_normal((400, 3)), n_boot=20, session=session,
                          weigh_trials=True, session_centre=True)
    assert out["candidate"] == "session_centred" and "session_centred_minus_trial_weighted" in out


def test_place_goes_from_zero_to_one_within_each_session():
    onset = np.array([30.0, 10.0, 20.0, 5.0, 50.0])
    session = np.array(["a", "a", "a", "b", "b"])
    assert np.allclose(stack.place(onset, session), [1.0, 0.0, 0.5, 0.0, 1.0])


def test_previous_takes_the_trial_before_in_its_session():
    p = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    onset = np.array([30.0, 10.0, 20.0, 5.0, 50.0])
    session = np.array(["a", "a", "a", "b", "b"])
    assert np.allclose(stack.previous(p, onset, session), [0.3, 0.2, 0.2, 0.4, 0.4])


def test_partial_centring_is_chosen_in_an_inner_loop_against_the_delivered_model():
    rng = np.random.default_rng(8)
    who = np.repeat([f"P{i:03d}" for i in range(20)], 20)
    y = np.tile([0.0, 1.0], 200)
    rating = y * 3 + rng.integers(0, 3, 400) - 2.5
    session = np.array([f"{p}_d{1 + (i % 20 >= 10)}" for i, p in enumerate(who)])

    def emb_runs():
        return {k: {"y": y, "who": who, "fold": np.repeat(np.arange(20) % 5, 20), "fusion_pre": rng.random(400),
                    "rating": rating, "emb_fusion_pre": rng.standard_normal((5, 400, 4)) + y[None, :, None]}
                for k in (1, 2)}
    out = stack.summarise(emb_runs(), emb_runs(), rng.standard_normal((400, 3)), n_boot=20, session=session,
                          weigh_trials=True, position=rng.random(400), partial=True)
    assert out["candidate"] == "partial" and "partial_minus_position" in out
    assert set(out["alpha_per_group"]) <= {0.0, 0.25, 0.5}


def test_partial_shift_keeps_the_delivered_shift_as_one_choice():
    rng = np.random.default_rng(9)
    who = np.repeat([f"P{i:03d}" for i in range(20)], 20)
    y = np.tile([0.0, 1.0], 200)
    rating = y * 3 + rng.integers(0, 3, 400) - 2.5
    session = np.array([f"{p}_d{1 + (i % 20 >= 10)}" for i, p in enumerate(who)])

    def emb_runs():
        return {k: {"y": y, "who": who, "fold": np.repeat(np.arange(20) % 5, 20), "fusion_pre": rng.random(400),
                    "rating": rating, "emb_fusion_pre": rng.standard_normal((5, 400, 4)) + y[None, :, None]}
                for k in (1, 2)}
    out = stack.summarise(emb_runs(), emb_runs(), rng.standard_normal((400, 3)), n_boot=20, session=session,
                          weigh_trials=True, position=rng.random(400), partial_shift=True)
    assert out["candidate"] == "partial_shift" and set(out["b_per_group"]) <= {0.0, 0.25, 0.5, 0.75, 1.0}


def test_shrunk_shift_keeps_the_delivered_shift_as_one_choice():
    rng = np.random.default_rng(10)
    who = np.repeat([f"P{i:03d}" for i in range(20)], 20)
    y = np.tile([0.0, 1.0], 200)
    rating = y * 3 + rng.integers(0, 3, 400) - 2.5
    session = np.array([f"{p}_d{1 + (i % 20 >= 10)}" for i, p in enumerate(who)])

    def emb_runs():
        return {k: {"y": y, "who": who, "fold": np.repeat(np.arange(20) % 5, 20), "fusion_pre": rng.random(400),
                    "rating": rating, "emb_fusion_pre": rng.standard_normal((5, 400, 4)) + y[None, :, None]}
                for k in (1, 2)}
    out = stack.summarise(emb_runs(), emb_runs(), rng.standard_normal((400, 3)), n_boot=20, session=session,
                          weigh_trials=True, position=rng.random(400), shrink=True)
    assert out["candidate"] == "shrunk" and set(out["k_per_group"]) <= {0, 4, 8, 16, 32}


def test_neighbours_average_the_previous_and_next_trial_by_onset():
    p = np.array([0.1, 0.9, 0.5, 0.3])
    onset = np.array([3.0, 1.0, 2.0, 5.0])
    session = np.array(["a", "a", "a", "b"])
    assert np.allclose(stack.neighbours(p, onset, session), [0.5, 0.5, 0.5, 0.3])


def test_smoothing_keeps_the_delivered_model_as_one_choice():
    rng = np.random.default_rng(11)
    who = np.repeat([f"P{i:03d}" for i in range(20)], 20)
    y = np.tile([0.0, 1.0], 200)
    rating = y * 3 + rng.integers(0, 3, 400) - 2.5
    session = np.array([f"{p}_d{1 + (i % 20 >= 10)}" for i, p in enumerate(who)])

    def emb_runs():
        return {k: {"y": y, "who": who, "fold": np.repeat(np.arange(20) % 5, 20), "fusion_pre": rng.random(400),
                    "rating": rating, "emb_fusion_pre": rng.standard_normal((5, 400, 4)) + y[None, :, None]}
                for k in (1, 2)}
    out = stack.summarise(emb_runs(), emb_runs(), rng.standard_normal((400, 3)), n_boot=20, session=session,
                          weigh_trials=True, position=rng.random(400), smooth=rng.random(400))
    assert out["candidate"] == "smoothed" and set(out["l_per_group"]) <= {0.0, 0.1, 0.2, 0.3, 0.4}


def test_a_neighbour_too_far_in_time_is_not_used():
    p = np.array([0.1, 0.9, 0.5])
    onset = np.array([0.0, 20.0, 500.0])
    out = stack.neighbours(p, onset, np.array(["a"] * 3), max_gap=120.0)
    assert np.allclose(out, [0.9, 0.1, 0.5])


def test_auxiliary_predictions_never_see_the_test_rows():
    rng = np.random.default_rng(12)
    who = np.repeat([f"P{i}" for i in range(10)], 10)
    x = rng.standard_normal((100, 3))
    targets = np.column_stack([x[:, 0], np.where(np.arange(100) < 50, np.nan, x[:, 1])])
    train, test = np.arange(80), np.arange(80, 100)
    out = stack.auxiliary(x, targets, who, train, test)
    targets[test] = 99.0
    assert np.allclose(out, stack.auxiliary(x, targets, who, train, test))
    assert np.corrcoef(out[test, 0], x[test, 0])[0, 1] > 0.9


def test_the_auxiliary_candidate_is_compared_with_position():
    rng = np.random.default_rng(13)
    who = np.repeat([f"P{i:03d}" for i in range(20)], 20)
    y = np.tile([0.0, 1.0], 200)
    rating = y * 3 + rng.integers(0, 3, 400) - 2.5
    session = np.array([f"{p}_d{1 + (i % 20 >= 10)}" for i, p in enumerate(who)])

    def emb_runs():
        return {k: {"y": y, "who": who, "fold": np.repeat(np.arange(20) % 5, 20), "fusion_pre": rng.random(400),
                    "rating": rating, "emb_fusion_pre": rng.standard_normal((5, 400, 4)) + y[None, :, None]}
                for k in (1, 2)}
    out = stack.summarise(emb_runs(), emb_runs(), rng.standard_normal((400, 3)), n_boot=20, session=session,
                          weigh_trials=True, position=rng.random(400), aux=rng.standard_normal((400, 2)))
    assert out["candidate"] == "auxiliary" and "auxiliary_minus_position" in out


def test_the_exploration_trials_only_train():
    rng = np.random.default_rng(14)
    who = np.repeat([f"P{i:03d}" for i in range(20)], 20)
    y = np.tile([0.0, 1.0], 200)
    rating = y * 3 + rng.integers(0, 3, 400) - 2.5
    session = np.array([f"{p}_d{1 + (i % 20 >= 10)}" for i, p in enumerate(who)])
    yx = np.tile([0.0, 1.0], 50)
    whox = np.repeat([f"X{i}" for i in range(5)], 20)

    def emb_runs():
        return {k: {"y": y, "who": who, "fold": np.repeat(np.arange(20) % 5, 20), "fusion_pre": rng.random(400),
                    "rating": rating, "emb_fusion_pre": rng.standard_normal((5, 400, 4)) + y[None, :, None],
                    "x_y": yx, "x_who": whox, "emb_x_fusion_pre": rng.standard_normal((5, 100, 4)) + yx[None, :, None]}
                for k in (1, 2)}
    labelled = {"x": rng.standard_normal((100, 3)), "y": yx, "who": whox, "position": rng.random(100),
                "rating": yx * 3 - 1.5}
    out = stack.summarise(emb_runs(), emb_runs(), rng.standard_normal((400, 3)), n_boot=20, session=session,
                          weigh_trials=True, position=rng.random(400), labelled=labelled)
    assert out["candidate"] == "labelled_extra" and out["n_trials"] == 400
    assert out["models"]["labelled_extra"]["balanced_accuracy"] > 0.6


def test_pooled_views_take_the_peak_and_the_end_then_centre():
    from stack_variants import pool_views
    rng = np.random.default_rng(0)
    views = rng.standard_normal((5, 8, 3))
    shifts = np.array([0.0, -2, 2, 4, 6])
    who = np.repeat(["a", "b"], 4)
    from fusion import centre_rows
    assert np.allclose(pool_views(views, shifts, who, 4, 0), centre_rows(views[3], who))
    assert np.allclose(pool_views(views, shifts, who, 4, 1), centre_rows(views[[0, 2, 3]].max(axis=0), who))
    assert np.allclose(pool_views(views, shifts, who, 6, 0.5),
                       centre_rows(0.5 * views[[0, 2, 3, 4]].max(axis=0) + 0.5 * views[4], who))


def test_late_measures_follow_the_rules_of_each_signal():
    import pandas as pd
    t = pd.DataFrame({"session": ["s"] * 3, "trial_ix": [0, 1, 2], "keep_hr": [True, True, False],
                      "ecg_ok": [True, True, True], "hr_pre": [70.0, 70, 70], "hr_late": [75.0, 99, 75],
                      "n_rr_late": [10.0, 10, 10]})
    periph = pd.DataFrame({"session": ["s"] * 3, "trial_ix": [0, 1, 2], "resp_rate_pre": [12.0, 12, 2],
                           "resp_rate_late": [15.0, 14, 12], "resp_amp_pre": [1.0, 1, 1], "resp_amp_late": [2.0, 1, 1],
                           "eda_tonic_pre": [1.0, 1, 1], "eda_tonic_late": [1.5, 2, 3], "eda_ok": [True, False, True]})
    v = stack.late_measures(t, periph)
    assert v[0, 0] == 5 and np.isnan(v[1, 0]) and np.isnan(v[2, 0])          # too large a change, no keep_hr
    assert v[0, 1] == 3 and np.isclose(v[0, 2], np.log(2)) and np.isnan(v[2, 1])   # implausible rate
    assert v[0, 3] == 0.5 and np.isnan(v[1, 3])


def test_onset_phases_follow_the_breath_and_the_beat():
    t = np.arange(0, 120, 0.25)
    resp = np.cos(2 * np.pi * 0.25 * t)             # peak every 4 s
    beats = np.arange(0, 120, 1.0)
    v = stack.onset_phases(np.array([40.0, 42.0, 40.5, 500.0]), t, resp, beats)
    assert v[0, 0] > 0.9 and v[1, 0] < -0.9          # at a peak, then half a breath later
    assert np.isclose(v[2, 2], -1) and np.isclose(v[0, 2], 1)   # half way between beats, on a beat
    assert np.isnan(v[3]).all()                      # after the recording


def test_similar_participants_weigh_more():
    who = np.repeat(["a", "b", "c"], 4)
    x = np.r_[np.ones(4) * [1, -1, 1, -1], np.ones(4) * [1.1, -1.1, 1.1, -1.1], np.ones(4) * [5, -5, 5, -5]][:, None]
    ids, prof = stack.profiles(x, who)
    assert list(ids) == ["a", "b", "c"]
    s = stack.similarity(prof, 0, np.array([1, 2]))
    assert s[0] > s[1]


def test_pseudo_rows_take_both_ends_in_equal_numbers():
    p = np.array([0.5, 0.9, 0.1, 0.6, 0.4, 0.8, 0.2, 0.55, 0.45, 0.7])
    rows, lab = stack.pseudo_rows(p, 0.2)
    assert sorted(rows[lab == 1]) == [1, 5] and sorted(rows[lab == 0]) == [2, 6]
    assert len(stack.pseudo_rows(p[:2], 0.2)[0]) == 0


def test_signed_logistic_keeps_the_bounded_coefficients_non_negative():
    rng = np.random.default_rng(4)
    x = rng.standard_normal((400, 3))
    y = (x[:, 0] - x[:, 1] + rng.standard_normal(400) > 0).astype(float)
    m = stack.SignedLogistic([1]).fit(x, y)
    assert m.theta_[1] >= 0 and m.theta_[0] > 0
    free = stack.fit_proba("logistic", x, y, np.arange(300), np.arange(300, 400))
    kept = stack.fit_proba("logistic_signed", x, y, np.arange(300), np.arange(300, 400), up=[0])
    assert np.array_equal(free, kept)  # the signs already hold: decode.py's fit is kept exactly


def test_signed_candidate_is_compared_with_position():
    rng = np.random.default_rng(5)
    who = np.repeat([f"P{i:03d}" for i in range(30)], 20)
    y = np.tile([0.0, 1.0], 300)
    x = rng.standard_normal((600, len(stack.decode.SETS["all"]))) + y[:, None]
    r = runs(who, y, rng)
    for v in r.values():
        v["rating"] = y + rng.random(600)
        v["emb_fusion_pre"] = [rng.standard_normal((600, 4)) for _ in range(5)]
    out = stack.summarise(r, r, x, n_boot=50, session=who, weigh_trials=True,
                          position=rng.random(600), signed=True)
    assert out["candidate"] == "signed" and "signed_minus_position" in out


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
