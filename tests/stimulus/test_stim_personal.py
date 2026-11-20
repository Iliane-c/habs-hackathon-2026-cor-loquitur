import json

import numpy as np
import pandas as pd

from stimulus import cli, personal


def _trials(seed=0, n_people=80, n_videos=60):
    """A brain signal that follows the person's own arousal, a body signal that follows the clip's."""
    rng = np.random.default_rng(seed)
    clip = pd.Series(rng.normal(0, 1.5, n_videos), index=[f"v{k}" for k in range(n_videos)])
    rows = []
    for p in range(n_people):
        bias = rng.normal(0, 1)
        for v in rng.choice(clip.index, 30, replace=False):
            own = rng.normal(0, 1)
            rows.append({"participant_id": f"P{p}", "video": v, "rating_arousal": 5 + bias + clip[v] + own,
                         "brain": 0.4 * own + rng.normal(0, 1), "body": 0.4 * clip[v] + rng.normal(0, 1),
                         "order": len(rows) % 30})
    return pd.DataFrame(rows), clip


def test_parts_are_centred_within_person_and_add_up():
    t, clip = _trials()
    d = personal.decompose(t, clip, "rating_arousal")
    assert d.groupby("participant_id")[["clip_part", "personal_part"]].mean().abs().max().max() < 1e-9
    centred = d.rating_arousal - d.groupby("participant_id").rating_arousal.transform("mean")
    assert np.allclose(d.clip_part + d.personal_part, centred)


def test_each_signal_is_assigned_to_its_own_part():
    t, clip = _trials()
    res = personal.analyse(personal.decompose(t, clip, "rating_arousal"), ["brain", "body"], "brain",
                           None, n_boot=200, seed=0)
    assert res["brain"]["follows_person"] and not res["brain"]["follows_clip"]
    assert res["body"]["follows_clip"] and not res["body"]["follows_person"]
    assert res["brain"]["role"] == "primary" and res["brain"]["personal_minus_clip"]["ci"][0] > 0


def test_order_covariate_runs_and_keeps_the_verdict():
    t, clip = _trials(seed=1)
    res = personal.analyse(personal.decompose(t, clip, "rating_arousal"), ["brain"], "brain", "order", 100, 0)
    assert res["brain"]["follows_person"]


def test_cli_joins_the_labels_and_keeps_evaluation_raters(dataset, tmp_path):
    labels = pd.read_csv(dataset / "labels_train.csv", na_values=["TESTSUBJECT"]).dropna(subset=["rating_arousal"])
    rng = np.random.default_rng(0)
    team = labels[["participant_id", "day", "start_marker"]].rename(columns={"start_marker": "marker"})
    team = team.assign(exponent=rng.normal(size=len(team)), hr_change=rng.normal(size=len(team)))
    team.to_csv(tmp_path / "trials.csv", index=False)
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"min_raters": 3, "n_boot": 50}))
    out = tmp_path / "out"
    cli.main(["personal", "--data", str(dataset), "--out", str(out), "--config", str(cfg),
              "--split", str(tmp_path / "split.json"), "--trials", str(tmp_path / "trials.csv"),
              "--signals", "exponent,hr_change"])
    q3 = json.loads((out / "q3_personal_raters.json").read_text())
    assert set(q3["signals"]) == {"exponent", "hr_change"}
    assert q3["signals"]["exponent"]["n_participants"] == 10          # confirmation raters only
    assert (out / "personal.manifest.json").exists()


def test_cli_reads_the_team_sessions_through_their_loader(dataset, tmp_path, monkeypatch):
    labels = pd.read_csv(dataset / "labels_train.csv", na_values=["TESTSUBJECT"]).dropna(subset=["rating_arousal"])
    rng = np.random.default_rng(1)
    team = labels[["participant_id", "video", "rating_arousal"]].rename(columns={"rating_arousal": "arousal"})
    team = team.assign(**{s: rng.normal(size=len(team)) for s in personal.TEAM_SIGNALS})
    monkeypatch.setattr(personal, "team_trials", lambda sessions, split, participants: team)
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"min_raters": 3, "n_boot": 50}))
    out = tmp_path / "out"
    cli.main(["personal", "--data", str(dataset), "--out", str(out), "--config", str(cfg),
              "--split", str(tmp_path / "split.json"), "--sessions", str(tmp_path)])
    q3 = json.loads((out / "q3_personal_raters.json").read_text())
    assert list(q3["signals"]) == list(personal.TEAM_SIGNALS) and q3["primary_signal"] == "exponent"


def test_a_physical_covariate_takes_over_a_clip_effect_it_explains():
    t, clip = _trials(seed=2)
    t["motion"] = t.video.map(clip) + np.random.default_rng(2).normal(0, 0.3, len(t))   # a clip property tied to arousal
    t["body"] = 0.6 * t.motion + np.random.default_rng(3).normal(0, 1, len(t))          # the body follows motion only
    d = personal.decompose(t, clip, "rating_arousal")
    plain = personal.analyse(d, ["body"], "body", None, 200, 0)["body"]
    ctrl = personal.analyse(d, ["body"], "body", None, 200, 0, covariates=("motion",))["body"]
    assert plain["follows_clip"] and not ctrl["follows_clip"]
