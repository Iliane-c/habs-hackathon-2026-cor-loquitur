"""Tests of the shared clip's-part definition (stimulus/targets.py) and of analysis/reproduce/two_parts.py:
simulated ratings only."""
import sys

import numpy as np
import pandas as pd

from conftest import ROOT

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
from stimulus import targets  # noqa: E402

PEOPLE = [f"P{i:03d}" for i in range(30)]


def synthetic_labels(seed: int, repeats: bool = True) -> pd.DataFrame:
    """30 people rate 12 clips each from 16; some see a clip twice; ratings 1 to 9."""
    rng = np.random.default_rng(seed)
    clip_level = rng.normal(0, 1.5, 16)
    rows = []
    for p in PEOPLE:
        bias = rng.normal(0, 1)
        clips = rng.choice(16, 12, replace=False)
        for c in clips:
            for _ in range(2 if repeats and rng.random() < 0.15 else 1):
                r = float(np.clip(np.round(5 + bias + clip_level[c] + rng.normal(0, 1)), 1, 9))
                rows.append({"participant_id": p, "video": f"v{c:02d}", "rating_arousal": r})
    return pd.DataFrame(rows)


def old_clip_targets_target(labels: pd.DataFrame, participants, rating: str = "rating_arousal") -> pd.Series:
    """stimulus/targets.clip_targets before 25 November 2026 (center=True, min_raters=1), its `target`."""
    d = labels[labels.participant_id.isin(set(participants)) & labels[rating].notna()]
    d = d[["participant_id", "video", rating]]
    per_person = d.groupby(["participant_id", "video"])[rating].mean()
    per_person = per_person - per_person.groupby(level="participant_id").transform("mean")
    return per_person.groupby(level="video").mean()


def old_shared_part(labels: pd.DataFrame) -> pd.DataFrame:
    """analysis/components.shared_part before 25 November 2026."""
    d = labels.assign(r=pd.to_numeric(labels.rating_arousal, errors="coerce")).dropna(subset=["r"])
    d = d.drop_duplicates(["participant_id", "video"]).copy()
    d["c"] = d.r - d.groupby("participant_id").r.transform("mean")
    tot, n = d.groupby("video").c.transform("sum"), d.groupby("video").c.transform("count")
    d = d[n > 1]
    d["s"] = (tot[n > 1] - d.c) / (n[n > 1] - 1)
    return d[["participant_id", "video", "s"]].reset_index(drop=True)


def test_clip_part_reproduces_the_exploration_definition():
    labels = synthetic_labels(seed=0)
    new = targets.clip_part(labels, PEOPLE, leave_out_self=False, repeats="mean").set_index("video").clip_part
    old = old_clip_targets_target(labels, PEOPLE)
    assert np.allclose(new.sort_index().to_numpy(), old.sort_index().to_numpy())
    assert list(new.sort_index().index) == list(old.sort_index().index)


def test_clip_part_reproduces_the_others_definition():
    labels = synthetic_labels(seed=1)
    new = targets.clip_part(labels, PEOPLE, leave_out_self=True, repeats="first")
    old = old_shared_part(labels)
    m = new.merge(old, on=["participant_id", "video"], validate="one_to_one")
    assert len(m) == len(old) == len(new) and np.allclose(m.clip_part, m.s)


def test_a_clip_with_one_rater_has_no_leave_one_out_part():
    labels = pd.DataFrame({"participant_id": ["A", "B", "B"], "video": ["v1", "v1", "v2"],
                           "rating_arousal": [3.0, 5.0, 7.0]})
    out = targets.clip_part(labels, ["A", "B"], leave_out_self=True, repeats="first")
    assert set(out.video) == {"v1"}


def test_ratings_as_text_or_blank_are_coerced_and_dropped():
    labels = pd.DataFrame({"participant_id": ["A", "A", "B", "B"], "video": ["v1", "v2", "v1", "v2"],
                           "rating_arousal": ["3", "", "5", "x"]})
    out = targets.clip_part(labels, ["A", "B"], leave_out_self=False)
    assert list(out.video) == ["v1"]


def test_clip_targets_is_unchanged():
    labels = synthetic_labels(seed=2)
    t = targets.clip_targets(labels, PEOPLE, min_raters=3)
    assert {"target", "target_sd", "n_raters", "n_trials"} <= set(t) and (t.n_raters >= 3).all()
    assert np.allclose(t.target.to_numpy(), old_clip_targets_target(labels, PEOPLE).loc[t.index].to_numpy())


def test_the_two_named_definitions():
    assert targets.EXPLORATION == {"raters": "exploration", "leave_out_self": False, "repeats": "mean"}
    assert targets.OTHERS == {"raters": "confirmation", "leave_out_self": True, "repeats": "first"}


def test_components_shared_part_is_the_others_definition():
    import components
    labels = synthetic_labels(seed=3)
    m = components.shared_part(labels).merge(old_shared_part(labels), on=["participant_id", "video"],
                                             suffixes=("_new", "_old"), validate="one_to_one")
    assert len(m) == len(old_shared_part(labels)) and np.allclose(m.s_new, m.s_old)


def synthetic_q3(seed: int):
    """20 people x 20 clips: trials with a rating and a model probability that follows the clip."""
    rng = np.random.default_rng(seed)
    clip = pd.Series(rng.normal(0, 1, 20), index=[f"v{c:02d}" for c in range(20)])
    rows = []
    for i in range(20):
        for k, v in enumerate(clip.index):
            rows.append({"participant_id": f"P{i:03d}", "session": f"P{i:03d}_d1", "trial_ix": k, "video": v,
                         "rating_arousal": 5 + clip[v] + rng.normal(0, 1)})
    trials = pd.DataFrame(rows)
    proba = trials[["session", "trial_ix"]].assign(
        model=0.5 + 0.1 * trials.video.map(clip).to_numpy() + rng.normal(0, 0.05, len(trials)))
    return trials, proba, clip


def synthetic_split(seed: int):
    """Exploration and confirmation raters who rate 12 clips the same way, plus the scored trials."""
    labels = synthetic_labels(seed, repeats=False)
    split = {"exploration": PEOPLE[:15], "confirmation": PEOPLE[15:]}
    scored = labels.loc[labels.participant_id.isin(split["confirmation"]), ["participant_id", "video"]]
    return labels, split, scored.drop_duplicates().reset_index(drop=True)


def _two_parts():
    sys.path.insert(0, str(ROOT / "analysis" / "reproduce"))
    import two_parts
    return two_parts


def test_model_slopes_stay_out_of_the_holm_correction_of_the_six_signals():
    trials, proba, clip = synthetic_q3(seed=3)
    r = _two_parts().model_slopes(trials, proba, clip, "rating_arousal", n_boot=50, seed=0)
    assert r["signals"]["model"]["clip"]["p_holm"] == r["signals"]["model"]["clip"]["p_boot"]
    assert r["signals"]["model"]["clip"]["slope"] > 0


def test_model_slopes_report_the_common_trials():
    trials, proba, clip = synthetic_q3(seed=4)
    proba = proba.iloc[: len(proba) // 2]
    r = _two_parts().model_slopes(trials, proba, clip, "rating_arousal", n_boot=50, seed=0)
    assert r["n_common_trials"] == len(proba)


def test_definition_agreement_is_high_when_both_groups_rate_alike():
    labels, split, scored = synthetic_split(seed=5)
    a = _two_parts().definition_agreement(labels, split, scored)
    assert 0.5 < a["r"] <= 1 and a["n_trials"] <= len(scored) and a["n_participants"] == 15
