"""Tests of analysis/hypotheses/confirm.py (H1 and H2 mixed models) on simulated trials only."""
import json
import sys
import warnings

import numpy as np
import pandas as pd
import pytest
from statsmodels.regression.mixed_linear_model import MixedLM
from statsmodels.tools.sm_exceptions import ConvergenceWarning

from conftest import ROOT

sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
import confirm  # noqa: E402
from confirm import (add_centred, bayes_factor_bic, coverage, cross_pair_null, donor_sampler,  # noqa: E402
                     fit_h1, fit_h2, fit_h3, h2_rule, h3_rule, hr_plausible, load_trials, session_leak)


def simulate_trials(n_participants=60, trials=40, beta_arousal_w=0.03, beta_between=0.5, seed=0,
                    beta_valence_w=0.0, n_videos=60):
    """Per-trial exponents with a planted within-person arousal slope and a between-person confound.

    Participants differ in mean arousal; their exponent intercept follows that mean with slope
    `beta_between` (a between-person effect that must not leak into arousal_w). Each trial is
    one of `n_videos` videos with its own small offset; every participant has a small random slope.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_participants):
        m_a, m_v = rng.normal(0, 1.0), rng.normal(0, 1.0)
        intercept = 1.5 + beta_between * m_a + rng.normal(0, 0.1)
        slope = beta_arousal_w + rng.normal(0, 0.005)
        videos = rng.choice(n_videos, size=trials, replace=False)
        a_dev, v_dev = rng.normal(0, 1.5, trials), rng.normal(0, 1.5, trials)
        for k in range(trials):
            rows.append({"participant_id": f"P{p:03d}", "day": 1, "cohort": p % 2 + 1,
                         "video": f"v{videos[k]}", "order": k, "keep_eeg": True, "keep_hr": True,
                         "arousal": 5 + m_a + a_dev[k], "valence": 5 + m_v + v_dev[k],
                         "emg_all_video": rng.normal(), "hr_video": rng.normal(70, 5),
                         "video_effect": np.sin(videos[k]) * 0.05,
                         "noise": rng.normal(0, 0.2), "a_dev": a_dev[k], "v_dev": v_dev[k],
                         "intercept": intercept, "slope": slope})
    t = pd.DataFrame(rows)
    t["exp_0_all_video"] = (t.intercept + t.slope * t.a_dev + beta_valence_w * t.v_dev
                            + t.video_effect + t.noise)
    t["session"] = t.participant_id + "_day-1"
    t["hr_pre"] = t.hr_video - np.random.default_rng(seed + 1000).normal(0, 3, len(t))
    t["n_rr_pre"], t["n_rr_video"], t["rr_rejected_fraction"] = 10, 30, 0.0
    return add_centred(t.drop(columns=["video_effect", "noise", "a_dev", "v_dev", "intercept", "slope"]))


@pytest.fixture
def split():
    return {"exploration": ["P900", "P901"], "confirmation": [f"P{i:03d}" for i in range(10)]}


def write_session(folder, t, pid, day=1, leak=None):
    """One session table and its json, named as extraction.extract writes them."""
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"{pid}_day-{day}"
    t.assign(participant_id=pid, day=day).to_csv(folder / f"{stem}.csv.gz", index=False, compression="gzip")
    (folder / f"{stem}.json").write_text(json.dumps({"leak": leak or {"Fz": 0.1, "Cz": 0.3, "Pz": None}}))


def test_h1_recovers_planted_within_person_effect():
    t = simulate_trials(n_participants=60, trials=40, beta_arousal_w=0.03, beta_between=0.5, seed=0)
    r = fit_h1(t, covariates=())
    assert r["ci"]["arousal_w"][0] < 0.03 < r["ci"]["arousal_w"][1] and r["p"]["arousal_w"] < 0.01
    assert r["model"] == "complet" and r["converged"] and r["n_participants"] == 60 and r["n_trials"] == 2400
    assert r["supported"] is True
    lo, hi = r["h1b"]["ci"]
    assert lo < r["h1b"]["estimate"] < hi and lo > 0 and r["h1b"]["supported"] is True   # valence_w: 0
    assert r["formula"].startswith("exp_0_all_video ~ arousal_w") and r["re_formula"] == "~arousal_w"
    assert {"cov_re", "scale"} <= set(r["variance"])


def test_h1b_is_sign_aligned():
    # a negative arousal slope and a positive valence slope of equal size: |b_a| - |b_v| ~ 0
    t = simulate_trials(60, 40, beta_arousal_w=-0.03, beta_valence_w=0.03, seed=0)
    r = fit_h1(t, covariates=())
    assert r["supported"] is True and r["h1b"]["ci"][0] < 0 < r["h1b"]["ci"][1]
    assert r["h1b"]["supported"] is False


def test_h1_does_not_confuse_between_and_within():
    t = simulate_trials(60, 40, beta_arousal_w=0.0, beta_between=0.5, seed=1)
    assert fit_h1(t, covariates=())["p"]["arousal_w"] > 0.01


def test_h1_default_covariates_run():
    r = fit_h1(simulate_trials(30, 20, seed=2))
    assert np.isfinite(r["beta"]["arousal_w"]) and r["n_trials"] == 600


def test_participant_without_rated_trials_is_dropped_and_counted():
    t = simulate_trials(30, 20, seed=3)
    t.loc[t.participant_id == "P000", "arousal"] = np.nan
    t = add_centred(t)
    t.loc[(t.participant_id == "P001") & (t.order < 5), "keep_eeg"] = False   # partial: stays in
    r = fit_h1(t, covariates=())
    assert r["n_participants"] == 29 and r["n_trials"] == 600 - 20 - 5
    assert r["dropped"] == {"P000": "missing in every remaining trial (keep_eeg): arousal"}


def test_drop_reason_names_the_real_cause():
    t = simulate_trials(30, 20, seed=3)
    t.loc[t.participant_id == "P000", "cohort"] = np.nan
    t.loc[t.participant_id == "P001", "keep_eeg"] = False
    r = fit_h1(t)
    assert r["dropped"] == {"P000": "missing in every remaining trial (keep_eeg): cohort",
                            "P001": "no trial with keep_eeg"}


def test_bf01_error_is_nan_and_warned(monkeypatch):
    def broken(full, null):
        raise ValueError("different random-effects structures")

    monkeypatch.setattr(confirm, "bayes_factor_bic", broken)
    r = fit_h1(simulate_trials(30, 20, seed=4), covariates=())
    assert np.isnan(r["bf01_arousal"]) and np.isfinite(r["beta"]["arousal_w"])
    assert any("BF01 not computed: different random-effects" in w for w in r["warnings"])
    r3 = fit_h3(simulate_h3(30, 20, seed=4), covariates=())
    assert np.isnan(r3["bf01"]) and any("BF01 not computed" in w for w in r3["warnings"])


def test_non_convergence_falls_back_and_is_reported(monkeypatch):
    original = MixedLM.fit

    def fit(self, *args, **kwargs):          # the random-slope model "fails", the fallback does not
        res = original(self, *args, **kwargs)
        if self.k_re > 1:
            warnings.warn("forced failure", ConvergenceWarning)
        return res

    monkeypatch.setattr(MixedLM, "fit", fit)
    r = fit_h1(simulate_trials(30, 20, seed=4), covariates=())
    assert r["model"] == "repli" and r["converged"] and any("forced failure" in w for w in r["warnings"])


def test_fit_error_falls_back_and_is_reported(monkeypatch):
    original = MixedLM.fit

    def fit(self, *args, **kwargs):          # the random-slope model raises, the fallback does not
        if self.k_re > 1:
            raise np.linalg.LinAlgError("Singular matrix")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(MixedLM, "fit", fit)
    r = fit_h1(simulate_trials(30, 20, seed=4), covariates=())
    assert r["model"] == "repli" and r["converged"] and "lbfgs: LinAlgError: Singular matrix" in r["warnings"]
    assert np.isfinite(r["beta"]["arousal_w"]) and np.isfinite(r["bf01_arousal"])


def test_both_fits_failing_is_loud(monkeypatch):
    def fit(self, *args, **kwargs):
        raise ValueError("broken design")

    monkeypatch.setattr(MixedLM, "fit", fit)
    with pytest.warns(RuntimeWarning, match="did not converge"):
        r = fit_h1(simulate_trials(10, 10, seed=4), covariates=())
    assert r["converged"] is False and r["model"] == "repli" and r["result"] is None
    assert np.isnan(r["beta"]["arousal_w"]) and r["warnings"].count("lbfgs: ValueError: broken design") == 2


def test_centring_uses_the_fitted_trials():
    t = simulate_trials(30, 20, seed=9)
    t.loc[t.order.isin([0, 1, 2]) & (t.arousal > 5), "exp_0_all_video"] = np.nan   # unbalanced loss
    r = fit_h1(t, covariates=())
    used = r["result"].model.data.frame
    assert len(used) == r["n_trials"] < 600
    g = used.groupby("participant_id")
    assert np.allclose(g.arousal_w.mean(), 0) and np.allclose(g.valence_w.mean(), 0)
    assert np.allclose(g.arousal_b.first(), g.arousal.mean())


def test_load_trials_fills_missing_cohort(tmp_path, split):
    t = simulate_trials(2, 5, seed=6)
    write_session(tmp_path, t[t.participant_id == "P000"].assign(cohort=np.nan), "P000")
    write_session(tmp_path, t[t.participant_id == "P001"], "P001")
    csv = tmp_path / "participants.csv"
    csv.write_text("cohort,participant_id,age,gender\n2,P000,30,Female\nTESTSUBJECT,P001,31,Male\n")
    out = load_trials(tmp_path, split, "confirmation", participants=csv)
    assert (out[out.participant_id == "P000"].cohort == 2).all()
    assert (out[out.participant_id == "P001"].cohort == 2).all()      # present in the table: kept


def test_load_trials_refuses_other_subset(tmp_path, split):
    t = simulate_trials(2, 5, seed=5)
    write_session(tmp_path, t[t.participant_id == "P000"], "P000")
    write_session(tmp_path, t[t.participant_id == "P001"], "P900")
    with pytest.raises(ValueError, match="P900"):
        load_trials(tmp_path, split, "confirmation")


def test_load_trials_keeps_subset_and_centres(tmp_path, split):
    t = simulate_trials(2, 5, seed=6)
    for p in ("P000", "P001"):
        write_session(tmp_path, t[t.participant_id == p], p)
    out = load_trials(tmp_path, split, "confirmation")
    assert len(out) == 10 and set(out.session) == {"P000_day-1", "P001_day-1"}
    g = out.groupby("participant_id")
    assert np.allclose(g.arousal_w.mean(), 0) and np.allclose(g.arousal_b.first(), g.arousal.mean())
    assert session_leak(tmp_path).to_dict() == {"P000_day-1": pytest.approx(0.2), "P001_day-1": pytest.approx(0.2)}


def test_load_trials_ignores_peripheral_tables(tmp_path, split):
    t = simulate_trials(1, 5, seed=6)
    write_session(tmp_path, t, "P000")
    pd.DataFrame({"participant_id": "P000", "day": 1, "marker": range(5), "resp_rate_video": 15.0}).to_csv(
        tmp_path / "P000_day-1.periph.csv.gz", index=False, compression="gzip")
    pd.DataFrame({"participant_id": "P000", "day": 1, "marker": range(5), "sacc_n_video": 20.0}).to_csv(
        tmp_path / "P000_day-1.extra.csv.gz", index=False, compression="gzip")
    out = load_trials(tmp_path, split, "confirmation")
    assert len(out) == 5 and set(out.session) == {"P000_day-1"}


def test_bf01_from_real_fits_follows_the_planted_effect():
    no_effect = fit_h1(simulate_trials(60, 40, beta_arousal_w=0.0, seed=1), covariates=())
    effect = fit_h1(simulate_trials(60, 40, beta_arousal_w=0.03, seed=0), covariates=())
    assert no_effect["bf01_arousal"] > 1 > effect["bf01_arousal"]
    assert no_effect["bf01_converged"] and effect["bf01_converged"]


@pytest.mark.filterwarnings("ignore:The MLE may be on the boundary")   # the REML fit is a deliberate foil
def test_bayes_factor_bic_refuses_incomparable_fits():
    t = simulate_trials(20, 15, seed=8)
    full = fit_h1(t, covariates=())["result"]
    fewer = fit_h1(t[t.order > 0], covariates=())["result"]
    with pytest.raises(ValueError, match="different trials"):
        bayes_factor_bic(full, fewer)
    data = full.model.data.frame
    reml = MixedLM.from_formula("exp_0_all_video ~ valence_w", data, groups="participant_id",
                                re_formula="~arousal_w").fit(reml=True, method=["lbfgs", "powell"])
    with pytest.raises(ValueError, match="maximum likelihood"):
        bayes_factor_bic(full, reml)
    intercept_only = MixedLM.from_formula("exp_0_all_video ~ valence_w", data,
                                          groups="participant_id").fit(reml=False, method=["lbfgs", "powell"])
    with pytest.raises(ValueError, match="random-effects"):
        bayes_factor_bic(full, intercept_only)


def test_h2_rule_requires_both_controls():
    assert h2_rule({"beta": 0.02, "ci": (0.01, 0.03)}, {"beta": 0.02, "ci": (-0.01, 0.05)}, h1_sign=1) is False
    assert h2_rule({"beta": 0.02, "ci": (0.01, 0.03)}, {"beta": 0.03, "ci": (0.01, 0.05)}, h1_sign=1) is True
    assert h2_rule({"beta": 0.02, "ci": (0.01, 0.03)}, {"beta": 0.03, "ci": (0.01, 0.05)}, h1_sign=-1) is False


def test_fit_h2_supported_when_effect_is_not_cardiac():
    t = simulate_trials(40, 30, beta_arousal_w=0.04, seed=7)
    clean = t[t.participant_id.isin([f"P{i:03d}" for i in range(30)])].copy()
    leak = pd.Series(np.linspace(0.1, 0.5, 40), index=sorted(t.session.unique()))
    r = fit_h2(t, clean, leak)
    assert r["supported"] is True and r["c"]["available"] is False and r["h1_significant"] is True
    assert r["a_before"]["n_participants"] == r["a_after"]["n_participants"] == 30
    assert r["b"]["n_participants"] == 40


def test_h2_a_before_uses_the_cleaned_sessions():
    t = simulate_trials(40, 30, beta_arousal_w=0.04, seed=7)
    clean = t[t.participant_id.isin([f"P{i:03d}" for i in range(30)])].copy()
    day2 = t[t.participant_id.isin(["P000", "P001"])].assign(session=lambda d: d.participant_id + "_day-2")
    leak = pd.Series(0.2, index=sorted(set(t.session) | set(day2.session)))
    r = fit_h2(pd.concat([t, day2], ignore_index=True), clean, leak)
    assert r["a_before"]["n_trials"] == r["a_after"]["n_trials"] == 900
    assert r["sessions"] == {"n_main": 30, "n_clean": 30, "only_main": [], "only_clean": []}


@pytest.mark.filterwarnings("ignore:invalid value encountered in sqrt:RuntimeWarning")   # statsmodels
def test_hr_plausibility_excludes_from_h2b():
    t = simulate_trials(40, 30, beta_arousal_w=0.04, seed=7)
    t.loc[t.participant_id == "P039", "rr_rejected_fraction"] = 0.2
    clean = t[t.participant_id.isin([f"P{i:03d}" for i in range(30)])].copy()
    r = fit_h2(t, clean, pd.Series(0.2, index=sorted(t.session.unique())))
    assert r["b"]["n_participants"] == 39
    assert r["b"]["dropped"] == {"P039": "missing in every remaining trial (keep_eeg): hr_video"}


def simulate_h3(n_participants=60, trials=30, coupling=0.02, video_coupling=0.0, n_videos=40, seed=0):
    """Trials with a heart-rate change dhr = shared video response + own trial response.

    `coupling` ties the exponent to the trial's own dhr (a person-level brain-heart coupling);
    `video_coupling` ties it only to the video's shared response, the same for every viewer.
    """
    rng = np.random.default_rng(seed)
    h_video = rng.normal(0, 3, n_videos)
    rows = []
    for p in range(n_participants):
        intercept = 1.5 + rng.normal(0, 0.1)
        for k, v in enumerate(rng.choice(n_videos, size=trials, replace=False)):
            dhr = h_video[v] + rng.normal(0, 2)
            hr_pre = rng.normal(70, 5)
            rows.append({"participant_id": f"P{p:03d}", "day": 1, "cohort": p % 2 + 1, "video": f"v{v}",
                         "order": k, "keep_eeg": True, "keep_hr": True, "ecg_ok": True,
                         "rr_rejected_fraction": 0.0, "n_rr_pre": 10, "n_rr_video": 30,
                         "emg_all_video": rng.normal(), "hr_pre": hr_pre, "hr_video": hr_pre + dhr,
                         "exp_0_all_video": intercept + coupling * dhr + video_coupling * h_video[v]
                         + rng.normal(0, 0.2)})
    t = pd.DataFrame(rows)
    t["session"] = t.participant_id + "_day-1"
    return t


def test_h3_recovers_coupling_and_excludes_bad_sessions():
    t = simulate_h3(60, 30, coupling=0.02, seed=2)
    t.loc[t.participant_id == "P000", "ecg_ok"] = False
    t.loc[(t.participant_id == "P001") & (t.order < 4), "keep_hr"] = False
    r = fit_h3(t, covariates=())
    assert r["ci"][0] < 0.02 < r["ci"][1] and r["p"] < 0.01
    assert r["model"] == "complet" and r["converged"] and r["n_participants"] == 59
    assert r["n_trials"] == 59 * 30 - 4 and "P000" in r["dropped"]
    used = r["result"].model.data.frame
    assert np.allclose(used.groupby("participant_id").dhr_w.mean(), 0)


def test_hr_plausibility_rules_exclude_and_count():
    t = simulate_h3(30, 20, seed=2)
    t.loc[t.participant_id == "P002", "rr_rejected_fraction"] = 0.2             # whole session
    first = t.order == 0
    t.loc[(t.participant_id == "P003") & first, "hr_video"] += 25                # |dhr| > 20
    t.loc[(t.participant_id == "P004") & first, "n_rr_pre"] = 2
    t.loc[(t.participant_id == "P005") & first, "n_rr_video"] = 4
    ok, counts = hr_plausible(t)
    assert int((~ok).sum()) == 23
    assert counts == {"sessions_rr_rejected_fraction": 1, "trials_rr_rejected_fraction": 20, "trials_dhr": 1,
                      "trials_n_rr_pre": 1, "trials_n_rr_video": 1, "trials_any": 23}
    r = fit_h3(t, covariates=())
    assert r["n_trials"] == 600 - 23 and r["n_participants"] == 29
    assert r["dropped"] == {"P002": "no trial with keep_eeg and keep_hr and ecg_ok and hr plausible"}
    assert cross_pair_null(t, n_perm=3, covariates=())["n_trials"] == 600 - 23


def test_h3_rule_needs_mixed_ci_and_cross_pair_p():
    assert h3_rule({"ci": (0.01, 0.03)}, {"p": 0.01}) is True
    assert h3_rule({"ci": (-0.03, -0.01)}, {"p": 0.04}) is True
    assert h3_rule({"ci": (0.01, 0.03)}, {"p": 0.2}) is False
    assert h3_rule({"ci": (-0.01, 0.03)}, {"p": 0.01}) is False


def test_cross_pair_null_beats_person_level_coupling():
    r = cross_pair_null(simulate_h3(40, 25, coupling=0.03, seed=1), n_perm=60, seed=0, covariates=())
    assert r["p"] < 0.05 and len(r["betas"]) == 60 and r["n_skipped"] == 0
    assert abs(r["beta"] - 0.03) < 0.01


def test_cross_pair_null_ignores_a_video_only_effect():
    t = simulate_h3(40, 25, coupling=0.0, video_coupling=0.03, seed=2)
    r = cross_pair_null(t, n_perm=60, seed=0, covariates=())
    assert r["p"] > 0.05


def test_trials_without_shared_video_are_skipped_and_counted():
    t = simulate_h3(20, 15, seed=3)
    t.loc[(t.participant_id == "P000") & (t.order < 3), "video"] = "solo0"    # only P000 saw it
    t.loc[(t.participant_id == "P001") & (t.order == 0), "video"] = "solo1"
    r = cross_pair_null(t, n_perm=5, seed=0, covariates=())
    assert r["n_skipped"] == 4 and r["n_trials"] == 20 * 15 - 4


def test_donors_share_the_video_and_come_from_another_participant():
    video = np.array(["b", "a", "c", "b", "a", "d", "b", "c", "a", "b"])
    person = np.array(["P2", "P1", "P3", "P1", "P2", "P2", "P1", "P3", "P1", "P3"])
    keep, draw = donor_sampler(video, person)
    assert keep.tolist() == [True, True, False, True, True, False, True, False, True, True]  # c, d: one viewer
    kept = np.flatnonzero(keep)
    seen = {i: set() for i in kept}
    rng = np.random.default_rng(0)
    for _ in range(300):
        donors = draw(rng)
        assert len(donors) == len(kept)
        assert (video[donors] == video[kept]).all() and (person[donors] != person[kept]).all()
        for i, d in zip(kept, donors):
            seen[i].add(int(d))
    # every eligible donor is reachable: e.g. trial 0 (b, P2) draws from trials 3, 6 and 9
    assert seen[0] == {3, 6, 9} and seen[1] == {4} and seen[9] == {0, 3, 6}


def test_cross_pair_null_without_donors_is_a_clear_error():
    t = simulate_h3(1, 10, seed=6)                                  # one participant: no cross pair
    with pytest.raises(ValueError, match="no trials left for the cross-pair null"):
        cross_pair_null(t, n_perm=5, covariates=())


def write_h3_sessions(folder, t, ecg_ok=True):
    for pid, g in t.groupby("participant_id"):
        write_session(folder, g, pid)
        js = folder / f"{pid}_day-1.json"
        js.write_text(json.dumps({**json.loads(js.read_text()), "ecg_ok": ecg_ok, "rr_rejected_fraction": 0.0}))


def cli_fixture(tmp_path):
    """Simulated confirmation folder (12 participants, 4 cleaned), split, clean subset; returns CLI args."""
    t = simulate_h3(12, 15, coupling=0.02, n_videos=15, seed=4)          # every video is shared
    t["arousal"], t["valence"] = np.random.default_rng(0).normal(5, 2, (2, len(t)))
    t.loc[(t.participant_id == "P005") & (t.order == 0), "video"] = "solo"    # no cross pair
    cleaned = ["P000", "P001", "P002", "P003"]
    write_h3_sessions(tmp_path / "sessions", t)
    write_h3_sessions(tmp_path / "sessions_clean", t[t.participant_id.isin(cleaned)])
    pids = sorted(t.participant_id.unique())
    split = {"exploration": ["P900"], "confirmation": pids, "sessions": {p: [1] for p in pids}}
    (tmp_path / "split.json").write_text(json.dumps(split))
    (tmp_path / "clean.json").write_text(json.dumps({"participants": cleaned}))
    return ["--sessions", str(tmp_path), "--split", str(tmp_path / "split.json"),
            "--clean-subset", str(tmp_path / "clean.json"), "--n-perm", "5"]


@pytest.mark.filterwarnings("ignore:invalid value encountered in sqrt:RuntimeWarning")   # statsmodels, tiny data
def test_cli_writes_one_json_safe_result(tmp_path):
    args, out = cli_fixture(tmp_path), tmp_path / "results.json"
    with pytest.warns(RuntimeWarning, match="H1 model did not converge"):   # expected on 180 trials
        confirm.main([*args, "--out", str(out)])

    def no_nan(token):
        raise AssertionError(f"not JSON-safe: {token}")
    r = json.loads(out.read_text(encoding="utf-8"), parse_constant=no_nan)
    assert {"h1", "h2", "h3", "cross_pair_null", "code_version", "settings"} <= set(r)
    assert r["settings"]["primary_region"] == "all" and len(r["cross_pair_null"]["betas"]) == 5
    assert r["h3"]["n_participants"] == 12 and "result" not in r["h3"]
    assert {"beta", "ci", "p", "bf01", "converged", "model", "warnings"} <= set(r["h3"])
    assert {"supported", "a_after", "b"} <= set(r["h2"]) and "bf01_arousal" in r["h1"]
    assert r["h3"]["n_trials_mixed"] == 180 and r["h3"]["n_trials_null"] == 179
    assert r["cross_pair_null"]["n_skipped"] == 1
    assert any(w.startswith("cross-pair null: 1 trials skipped") for w in r["h3"]["warnings"])
    assert r["status"] == "complete" and isinstance(r["h3"]["supported"], bool)
    assert {"supported", "h1b"} <= set(r["h1"]) and "h1_significant" in r["h2"]
    for m in (r["h1"], r["h3"], r["h2"]["b"]):
        assert {"formula", "re_formula", "variance"} <= set(m)
    assert len(r["deviations"]) >= 3 and set(r["sha256"]) == {"split", "settings", "clean_subset"}
    assert r["coverage"]["sessions"] == {"expected": 12, "found": 12, "failed": 0, "periph_failed": 0,
                                            "missing": []}
    assert r["coverage"]["sessions_clean"] == {"expected": 4, "found": 4, "failed": 0, "periph_failed": 0,
                                               "missing": []}
    assert set(r["hr_plausibility"]) == {"rules", "excluded"}
    assert r["hr_plausibility"]["excluded"]["trials_any"] == 0


def test_coverage_counts_failures_and_download_batches(tmp_path):
    for stem in ("P000_day-1", "P000_day-2"):
        (tmp_path / f"{stem}.csv.gz").write_bytes(b"")
    (tmp_path / "failed.tsv").write_text("stem\terror\ttime\nP001_day-1\tValueError: x\tt\n"
                                         "batch:P002,P003\tdownload OSError: y\tt\nP001_day-1\tagain\tt\n")
    expected = {"P000_day-1", "P000_day-2", "P001_day-1", "P001_day-2", "P002_day-1", "P003_day-1", "P004_day-1"}
    assert coverage(tmp_path, expected) == {"expected": 7, "found": 2, "failed": 3, "periph_failed": 0,
                                            "missing": ["P001_day-2", "P004_day-1"]}


def test_coverage_ignores_peripheral_failures_and_counts_stems_once(tmp_path):
    (tmp_path / "P000_day-1.csv.gz").write_bytes(b"")
    (tmp_path / "failed.tsv").write_text(
        "stem\terror\ttime\nP000_day-1\tperiph ValueError: x\tt\nP001_day-1\tperiph OSError: y\tt\n"
        "P002_day-1\tValueError: z\tt\nP002_day-1\tperiph OSError: w\tt\nP000_day-1\tValueError: late\tt\n")
    expected = {"P000_day-1", "P001_day-1", "P002_day-1", "P003_day-1"}
    assert coverage(tmp_path, expected) == {"expected": 4, "found": 1, "failed": 1, "periph_failed": 3,
                                            "missing": ["P001_day-1", "P003_day-1"]}


def test_cli_refuses_partial_tables_unless_allowed(tmp_path):
    args, out = cli_fixture(tmp_path), tmp_path / "r.json"
    for f in (tmp_path / "sessions_clean").glob("P003_day-1.*"):
        f.unlink()
    with pytest.raises(SystemExit, match="sessions_clean: 3 found, 4 expected, 0 failed"):
        confirm.main([*args, "--out", str(out)])
    assert not out.exists()
    with pytest.warns(RuntimeWarning):
        confirm.main([*args, "--out", str(out), "--allow-partial"])
    assert json.loads(out.read_text(encoding="utf-8"))["coverage"]["sessions_clean"]["missing"] == ["P003_day-1"]


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_cli_keeps_finished_sections_when_a_later_step_fails(tmp_path, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("H3 crashed")

    monkeypatch.setattr(confirm, "fit_h3", broken)
    args, out = cli_fixture(tmp_path), tmp_path / "r.json"
    with pytest.raises(RuntimeError, match="H3 crashed"):
        confirm.main([*args, "--out", str(out)])
    r = json.loads(out.read_text(encoding="utf-8"))
    assert r["status"] == "partial" and {"h1", "h2", "coverage"} <= set(r) and "h3" not in r


def test_cli_refuses_exploration_participants(tmp_path):
    t = simulate_h3(3, 5, seed=5)
    t["arousal"], t["valence"] = 5.0, 5.0
    write_h3_sessions(tmp_path / "sessions", t)
    write_h3_sessions(tmp_path / "sessions_clean", t[t.participant_id == "P000"])
    split = {"exploration": ["P002"], "confirmation": ["P000", "P001"], "sessions": {"P000": [1], "P001": [1]}}
    (tmp_path / "split.json").write_text(json.dumps(split))
    (tmp_path / "clean.json").write_text(json.dumps({"participants": ["P000"]}))
    with pytest.raises(ValueError, match="P002"):
        confirm.main(["--sessions", str(tmp_path), "--split", str(tmp_path / "split.json"),
                      "--clean-subset", str(tmp_path / "clean.json"), "--out", str(tmp_path / "r.json")])
    assert not (tmp_path / "r.json").exists()
