"""What the model reads: the ceiling of the score, the clip's and the person's part, the delivered score.

    python analysis/readout.py COMMAND [options]      COMMAND: ceiling, components, two_parts, postprocess_score

It also holds the split of a rating into the clip's part and the person's part, and Q3 (DOC_CLIP_PART, DOC_Q3).

Each command is documented, with its rule, in its DOC_<COMMAND> string.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path
from dataclasses import dataclass, fields
from typing import Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [p for p in (str(ROOT), str(ROOT / "analysis")) if p not in sys.path]

from representation import (_stats, centre_rows, paired_difference, scored_measures,
                            load, _balanced, load_runs, _scored, position_of,
                            refit, sessions_of)  # noqa: E402
from measures import shift  # noqa: E402
from model.combined import SMOOTH, neighbours, shrunk_shift  # noqa: E402


# ====================================================================================================
# the clip's part and the person's part of a rating (used by two_parts and components)
# ====================================================================================================
DOC_CLIP_PART = """What each clip makes people feel, measured on a chosen group of raters only.

The clip mean of videos.csv (`mean_arousal`) is computed over everybody, so using it as a target
would leak the evaluation raters into training. Here the clip target is recomputed from a given
set of participants, and the exploration and confirmation raters are kept apart.

Viewers are not random: each participant's clips were chosen from their own theme-emotion
associations, so a clip's viewers share a disposition. Centring each person's ratings on their own
mean (`center_ratings`) removes how generously each viewer uses the scale before averaging.
"""

# The clip's part of a rating, as each analysis of the project defines it (see `clip_part`):
#   EXPLORATION  Q3 of this module (rule of 18 November 2026): the clip's mean among the exploration
#                raters, who are never scored; a clip seen twice by a rater counts once, averaged.
#   OTHERS       analysis/readout.py components (rule of 24 November 2026): the clip's mean among the OTHER
#                confirmation participants, the person left out; a clip seen twice counts once, the first.
# Both centre each rater's ratings on that rater's own mean first. Each analysis keeps the definition its
# rule fixed before it ran; analysis/readout.py two_parts measures how closely the two agree.
EXPLORATION = {"raters": "exploration", "leave_out_self": False, "repeats": "mean"}


OTHERS = {"raters": "confirmation", "leave_out_self": True, "repeats": "first"}


def person_centred(labels: pd.DataFrame, raters, rating: str = "rating_arousal",
                   repeats: str = "mean") -> pd.Series:
    """Each rater's rating of each clip, centred on that rater's mean over their clips.

    Index (participant_id, video). Ratings are read as numbers; blanks and text are dropped. A clip a rater
    saw several times counts once: `repeats="mean"` averages the views, `repeats="first"` keeps the first.
    """
    if repeats not in ("mean", "first"):
        raise ValueError(f"repeats must be 'mean' or 'first', got {repeats!r}")
    d = labels.loc[labels.participant_id.isin(set(raters)), ["participant_id", "video", rating]].copy()
    d[rating] = pd.to_numeric(d[rating], errors="coerce")
    d = d.dropna(subset=[rating])
    if repeats == "mean":
        per = d.groupby(["participant_id", "video"])[rating].mean()
    else:
        per = d.drop_duplicates(["participant_id", "video"]).set_index(["participant_id", "video"])[rating]
    return per - per.groupby(level="participant_id").transform("mean")


def clip_part(labels: pd.DataFrame, raters, *, rating: str = "rating_arousal", leave_out_self: bool = False,
              repeats: str = "mean") -> pd.DataFrame:
    """The clip's part of arousal: the mean person-centred rating of each clip among `raters`.

    Without `leave_out_self`: columns video, clip_part. With it: columns participant_id, video, clip_part,
    the mean over the OTHER raters of the clip, so a rater's own rating never enters their clip part;
    a clip with a single rater then has no value and is left out.
    """
    c = person_centred(labels, raters, rating, repeats)
    if not leave_out_self:
        return c.groupby(level="video").mean().rename("clip_part").reset_index()
    tot = c.groupby(level="video").transform("sum")
    n = c.groupby(level="video").transform("count")
    keep = n > 1
    out = (tot[keep] - c[keep]) / (n[keep] - 1)
    return out.rename("clip_part").reset_index()[["participant_id", "video", "clip_part"]]


def clip_targets(labels: pd.DataFrame, participants, rating: str = "rating_arousal",
                 center: bool = True, min_raters: int = 1) -> pd.DataFrame:
    """Per clip: mean rating over the given participants, with its sd and counts.

    A person who saw a clip several times counts once (their trials are averaged first), so the
    mean is over people, not trials; centring also uses these per-clip values, so a repeated clip
    does not weigh more in a person's mean. Clips rated by fewer than `min_raters` people are dropped.
    """
    d = labels[labels.participant_id.isin(set(participants)) & labels[rating].notna()]
    d = d[["participant_id", "video", rating]]
    if center:                                       # the EXPLORATION definition of clip_part
        per_person = person_centred(d, participants, rating, repeats="mean")
    else:
        per_person = d.groupby(["participant_id", "video"])[rating].mean()
    out = per_person.groupby(level="video").agg(target="mean", target_sd="std", n_raters="size")
    out["n_trials"] = d.groupby("video").size()
    return out[out.n_raters >= min_raters]


SENTINEL = "TESTSUBJECT"            # held-out participants carry this string in place of values


def load_labels(data_dir: Path) -> pd.DataFrame:
    """labels_train.csv with the held-out sentinel read as missing."""
    return pd.read_csv(Path(data_dir) / "labels_train.csv", na_values=[SENTINEL])


def rated(labels: pd.DataFrame, rating: str = "rating_arousal") -> pd.DataFrame:
    """Trials that carry a rating (drops the held-out participants)."""
    return labels[labels[rating].notna()].copy()


def load_split(path: Path) -> dict:
    """The frozen exploration / confirmation split of the team (analysis/config/split_v1.json)."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Config:
    rating: str = "rating_arousal"
    center_ratings: bool = True        # centre each person's ratings before averaging per clip
    min_raters: int = 5                # clips rated by fewer people are left out
    fit_subset: str = "exploration"    # split subset whose ratings give the clip's part
    eval_subset: str = "confirmation"  # split subset whose ratings are split in two
    n_boot: int = 2000
    seed: int = 0

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {f.name for f in fields(cls)}   # the frozen file also holds settings of archived analyses
        values = {k: v for k, v in raw.items() if k in known}
        return cls(**values)


DOC_Q3 = """Q3: do brain and body follow the part of arousal that the clip sets, or the person's own part?

Each rating of an evaluation trial (cfg.eval_subset) is split into two parts, in rating points:
  clip part      what the clip makes people feel: its mean among other raters (cfg.fit_subset,
                 person-centred as in clip_targets);
  personal part  the trial's rating minus its clip part.
Both parts are centred within each person, so only within-person variation is used, as in H1.

For each signal, z-scored within person, ordinary least squares
    signal ~ clip part + personal part [+ trial order in the session]
gives two slopes, in standard deviations of the signal per rating point. Their 95 % intervals come
from a pigeonhole bootstrap: each draw resamples participants and videos together and weighs every
trial by how often its participant and its video were drawn, so that neither ~250 people nor ~250
videos are treated as 20 000 independent trials.

Decision rule, written on 18 November 2026 before any run:
  - the EEG exponent is the primary signal; other signals are secondary, and the personal slopes
    and the clip slopes are each Holm-corrected over all signals given;
  - a signal "follows the person" when the interval of its personal slope excludes 0 and its
    Holm-corrected bootstrap p is below 0.05; "follows the clip" likewise for the clip slope;
  - personal minus clip slope is reported with its interval, as a description.
"""

TEAM_SIGNALS = ("exponent", "dhr", "eda", "d_resp_rate", "d_resp_amp", "pupil")   # exponent first: primary


def team_trials(sessions: Path, split: dict, participants: Path) -> pd.DataFrame:
    """The team's confirmation trials with the signals of analysis/measures.py multimodal, built by the team's own
    loaders (read only), so that Q3 uses exactly the trials and exclusions of H1, H3 and levels.py.

    `sessions` is the folder that holds `sessions/` (e.g. out/confirmation). Ratings are in `arousal`;
    the trial's order in the session, in `order`.
    """
    import hypotheses
    from measures import add_signals, load_peripheral

    folder = Path(sessions) / "sessions"
    t = hypotheses.load_trials(folder, split, "confirmation", participants)
    t["ecg_ok"] = t.session.map(hypotheses.session_ecg_ok(folder)).fillna(False).astype(bool)
    t["rr_rejected_fraction"] = t.session.map(hypotheses.session_rr_rejected(folder))
    t, _ = add_signals(t, load_peripheral(folder))
    return t


def _zscore_within(x: pd.Series, person: pd.Series) -> pd.Series:
    sd = x.groupby(person).transform("std")
    return _within_two_parts(x, person) / sd.where(sd > 0)


def decompose(trials: pd.DataFrame, clip_part: pd.Series, rating: str) -> pd.DataFrame:
    """Add `clip_part` and `personal_part` (both centred within person) to the trials.

    `clip_part` maps video -> clip value in rating points; trials of clips without a value are dropped.
    """
    d = trials.assign(_clip=trials.video.map(clip_part)).dropna(subset=["_clip", rating])
    d["clip_part"] = _within_two_parts(d._clip, d.participant_id)
    d["personal_part"] = _within_two_parts(d[rating] - d._clip, d.participant_id)
    return d.drop(columns="_clip")


def _wls(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    keep = w > 0
    sw = np.sqrt(w[keep])
    return np.linalg.lstsq(X[keep] * sw[:, None], y[keep] * sw, rcond=None)[0]


def slopes(d: pd.DataFrame, signal: str, order: str | None, n_boot: int, seed: int,
           covariates: tuple[str, ...] = ()) -> dict:
    """Clip and personal slopes of one signal, with pigeonhole-bootstrap intervals.

    `order` and `covariates` enter the regression centred within person."""
    extra = ([order] if order else []) + list(covariates)
    s = d.dropna(subset=[signal, "clip_part", "personal_part"] + extra).copy()
    s["_y"] = _zscore_within(s[signal], s.participant_id)
    s = s.dropna(subset=["_y"])
    X = np.column_stack([np.ones(len(s)), s.clip_part, s.personal_part]
                        + [_within_two_parts(s[c].astype(float), s.participant_id) for c in extra])
    y = s._y.to_numpy()
    est = _wls(X, y, np.ones(len(s)))[1:3]

    p_idx, people = pd.factorize(s.participant_id)
    v_idx, videos = pd.factorize(s.video)
    rng = np.random.default_rng(seed)
    boot = np.empty((n_boot, 2))
    for b in range(n_boot):
        cp = np.bincount(rng.integers(0, len(people), len(people)), minlength=len(people))
        cv = np.bincount(rng.integers(0, len(videos), len(videos)), minlength=len(videos))
        boot[b] = _wls(X, y, (cp[p_idx] * cv[v_idx]).astype(float))[1:3]

    def summary(k: int, value: float) -> dict:
        draws = boot[:, k]
        p = 2 * min((draws <= 0).mean(), (draws >= 0).mean())
        return {"slope": float(value), "ci": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))],
                "p_boot": float(max(p, 1 / n_boot))}

    diff = boot[:, 1] - boot[:, 0]
    return {"n_trials": int(len(s)), "n_participants": int(len(people)), "n_videos": int(len(videos)),
            "clip": summary(0, est[0]), "personal": summary(1, est[1]),
            "personal_minus_clip": {"difference": float(est[1] - est[0]),
                                    "ci": [float(np.quantile(diff, 0.025)), float(np.quantile(diff, 0.975))]}}


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm-adjusted p values, same keys."""
    names = sorted(pvalues, key=pvalues.get)
    m, out, running = len(names), {}, 0.0
    for k, name in enumerate(names):
        running = max(running, min(1.0, (m - k) * pvalues[name]))
        out[name] = running
    return out


def analyse(d: pd.DataFrame, signals: list[str], primary: str, order: str | None, n_boot: int, seed: int,
            covariates: tuple[str, ...] = ()) -> dict:
    """All signals, Holm correction over signals, and the verdicts of the decision rule."""
    out = {name: slopes(d, name, order, n_boot, seed, covariates) for name in signals}
    for part in ("clip", "personal"):
        adjusted = holm({name: r[part]["p_boot"] for name, r in out.items()})
        for name, r in out.items():
            r[part]["p_holm"] = adjusted[name]
    for name, r in out.items():
        r["role"] = "primary" if name == primary else "secondary"
        for part, key in (("personal", "follows_person"), ("clip", "follows_clip")):
            lo, hi = r[part]["ci"]
            r[key] = bool((lo > 0 or hi < 0) and r[part]["p_holm"] < 0.05)
    return out


# ====================================================================================================
# ceiling
# ====================================================================================================
DOC_CEILING = """How much of the rated arousal can any model predict? EXPLORATORY and descriptive, choices written
before the run (23 November); no delivery rule.

    python analysis/readout.py ceiling --sessions out/confirmation --split analysis/config/split_v1.json
        --fusion out/confirmation/pretrain_seeds_gpu --body out/confirmation/pretrain_seeds_combined_emb
        --out out/confirmation/ceiling.json

Reliability. Ratings of arousal are centred within the participant (confirmation participants, every
rated video). Videos come in themes of about three sibling videos (`video_theme`); for each participant,
every pair of different videos of the same theme gives one pair of centred ratings, marked same day or
different days. The Pearson correlation over all pairs (95 % interval by bootstrap of the participants)
bounds the reliability of a rating: sibling videos are not the same video, so it is an estimate of the
reliable part shared within a theme. The gap between same day and different days measures the state
of the day.

Ceiling. With rating = reliable part + noise and reliability r, the balanced accuracy (ratings split at
each participant's median, as the task) of a perfect predictor of the reliable part is simulated
(gaussian, CEILING_TRIALS trials per participant, n_sim participants), for r = the different-days
correlation and its interval bounds.

Shares. On the same centred ratings: r^2 of the mean centred rating of the video among the other
participants (the video reference; the video is never a model input), and r^2 of the out-of-fold
probability of `position` (analysis/representation.py stack, seeds 1 to 5), centred within the participant.

The output holds no value of a single participant or session.
"""


CEILING_TRIALS = 30


def _centred(labels: pd.DataFrame) -> pd.DataFrame:
    d = labels.assign(rating_arousal=pd.to_numeric(labels.rating_arousal, errors="coerce")).dropna(subset=["rating_arousal"]).copy()
    d["c"] = d.rating_arousal - d.groupby("participant_id").rating_arousal.transform("mean")
    return d


def sibling_pairs(labels: pd.DataFrame) -> pd.DataFrame:
    """One row per pair of different videos of a theme rated by one participant: participant, a, b
    (centred ratings), same_day."""
    rows = []
    for (pid, _), g in _centred(labels).groupby(["participant_id", "video_theme"]):
        g = g.drop_duplicates("video")
        for (_, x), (_, y) in itertools.combinations(g.iterrows(), 2):
            rows.append({"participant": pid, "a": x.c, "b": y.c, "same_day": bool(x.day == y.day)})
    return pd.DataFrame(rows, columns=["participant", "a", "b", "same_day"])


def _boot_r(d: pd.DataFrame, n_boot: int, rng) -> dict:
    ids = d.participant.unique()
    groups = {p: g for p, g in d.groupby("participant")}
    boot = []
    for _ in range(n_boot):
        s = pd.concat([groups[p] for p in rng.choice(ids, len(ids))])
        boot.append(np.corrcoef(s.a, s.b)[0, 1])
    return {"r": float(np.corrcoef(d.a, d.b)[0, 1]), "ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "n_pairs": int(len(d)), "n_participants": int(len(ids))}


def reliability(pairs: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> dict:
    """Pearson correlation of sibling pairs, same day and different days, bootstrap of the participants."""
    rng = np.random.default_rng(seed)
    return {"same_day": _boot_r(pairs[pairs.same_day], n_boot, rng),
            "other_day": _boot_r(pairs[~pairs.same_day], n_boot, rng)}


def ceiling_accuracy(rel: float, n_sim: int = 200, seed: int = 0) -> float:
    """Balanced accuracy of a perfect predictor of the reliable part when rating = reliable + noise."""
    rng = np.random.default_rng(seed)
    rel = float(np.clip(rel, 0, 1))
    acc = []
    for _ in range(n_sim):
        true = rng.standard_normal(CEILING_TRIALS)
        rating = np.sqrt(rel) * true + np.sqrt(1 - rel) * rng.standard_normal(CEILING_TRIALS)
        y, guess = rating > np.median(rating), true > np.median(true)
        acc.append(((guess & y).sum() / y.sum() + (~guess & ~y).sum() / (~y).sum()) / 2)
    return float(np.mean(acc))


def video_share(labels: pd.DataFrame) -> float:
    """r^2 of the centred rating and the mean centred rating of the video among the other participants."""
    d = _centred(labels)
    s, n = d.groupby("video").c.transform("sum"), d.groupby("video").c.transform("count")
    ok = n > 1
    other = (s - d.c)[ok] / (n - 1)[ok]
    return float(np.corrcoef(d.c[ok], other)[0, 1] ** 2)


def balanced_by_participant(y: np.ndarray, p: np.ndarray, who: np.ndarray) -> float:
    """Mean over participants of the balanced accuracy of p > 0.5 against y."""
    acc = []
    for w in np.unique(who):
        m = who == w
        t, g = y[m] > 0.5, p[m] > 0.5
        if t.any() and (~t).any():
            acc.append(((g & t).sum() / t.sum() + (~g & ~t).sum() / (~t).sum()) / 2)
    return float(np.mean(acc))


def main_ceiling(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=DOC_CEILING.splitlines()[0])
    p.add_argument("--sessions", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--fusion", required=True)
    p.add_argument("--body", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--extra", default=str(ROOT / "out" / "exploration_v2"))
    p.add_argument("--participants", default=str(ROOT / "data" / "participants_train.csv"))
    p.add_argument("--labels", default=str(ROOT / "data" / "labels_train.csv"))
    p.add_argument("--proba", default=str(ROOT / "out" / "confirmation" / "position.proba.npy"),
                   help="cached out-of-fold probabilities of `position` (analysis/reproduce.py model_findings)")
    a = p.parse_args(argv)
    conf = set(json.loads(Path(a.split).read_text(encoding="utf-8"))["confirmation"])
    labels = pd.read_csv(a.labels)
    labels = labels[labels.participant_id.isin(conf)]
    rel = reliability(sibling_pairs(labels))
    r, lo, hi = rel["other_day"]["r"], *rel["other_day"]["ci"]
    import representation
    trials, sessions, _ = representation.load(a.sessions, a.extra, a.split, a.participants)
    y, who, hand = representation.scored_measures(trials, sessions)
    fusion, body = representation.load_runs(a.fusion), representation.load_runs(a.body)
    first = next(iter(fusion.values()))
    keep = {}
    if Path(a.proba).exists():
        prob = pd.Series(np.load(a.proba))
    else:
        representation.summarise_stack(fusion, body, hand["measures"], keep=keep, session=representation.sessions_of(trials, sessions),
                        weigh_trials=True, position=representation.position_of(trials, sessions))
        prob = pd.Series(keep["proba"]["position"])
    assert len(prob) == len(who)
    rating = pd.Series(np.asarray(first["rating"], float))
    g = pd.Series(who)
    body_r = np.corrcoef(rating - rating.groupby(g).transform("mean"), prob - prob.groupby(g).transform("mean"))[0, 1]
    results = {"exploratory": True, "reliability": rel,
               "ceiling_balanced_accuracy": {"at_r": ceiling_accuracy(r), "at_ci": [ceiling_accuracy(lo), ceiling_accuracy(hi)]},
               "share_video_r2": video_share(labels), "share_body_r2": float(body_r ** 2),
               "model_balanced_accuracy": balanced_by_participant(y, prob.to_numpy(), who)}
    import hypotheses
    Path(a.out).write_text(json.dumps(hypotheses._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")
    print("wrote", a.out)
    print("same day", round(rel["same_day"]["r"], 3), [round(v, 3) for v in rel["same_day"]["ci"]],
          "other day", round(r, 3), [round(lo, 3), round(hi, 3)])
    print("ceiling", round(results["ceiling_balanced_accuracy"]["at_r"], 3),
          [round(v, 3) for v in results["ceiling_balanced_accuracy"]["at_ci"]],
          "video r2", round(results["share_video_r2"], 3), "body r2", round(results["share_body_r2"], 3))


# ====================================================================================================
# components
# ====================================================================================================
DOC_COMPONENTS = """Does the body read the arousal of the content, or the participant's own deviation from it?
EXPLORATORY, rule written before the run (24 November).

    python analysis/readout.py components --sessions out/confirmation --split analysis/config/split_v1.json
        --seeds out/confirmation/pretrain_seeds_gpu,out/confirmation/pretrain_seeds_combined_emb
        --seeds-new out/confirmation/pretrain_seeds_gpu_new,out/confirmation/pretrain_seeds_combined_emb_new
        --out out/confirmation/components.json

The ceiling (analysis/readout.py ceiling) showed that the mean rating of a video among the other participants
explains about a third of a centred rating, and the body model about 4 %. Here the centred rating c of
each scored trial (rating minus the participant's mean over their scored trials) is split into
- the shared part s: the mean centred rating of the same video among the OTHER confirmation participants
  (data/labels_train.csv, every rated video; the participant left out, at least one other rater),
  centred within the participant over their scored trials (the OTHERS definition of the project's shared
  clip_part; Q3 (DOC_Q3) uses its EXPLORATION definition);
- the personal part d = c - s.
The video is never an input of a model: it only splits the rating after the fact, as for the reference
0.697. The prediction p is the out-of-fold probability of `position` (analysis/representation.py stack), centred within
the participant.

Measures: r_shared = Pearson(p, s), r_personal = Pearson(p, d), and r_shared - r_personal, each with a
95 % interval by bootstrap of the participants (2 000 draws). Trials whose video has no other rater are
left out.

Rule. "The body follows the shared part more than the personal part" only if r_shared - r_personal is
positive with an interval excluding zero on seeds 1 to 5 AND on seeds 6 to 10; "the personal part more"
only if it is negative with an interval excluding zero on both; otherwise undetermined. Interpretation
note, written before: d also holds the unreliable part of the rating (about half of c, from the sibling
videos), which lowers r_personal; a larger r_shared therefore does not mean the body ignores the person.

The output holds no value of a single participant or session.
"""


def _within(v: np.ndarray, who: np.ndarray) -> np.ndarray:
    v = np.asarray(v, float)
    return v - pd.Series(v).groupby(np.asarray(who)).transform("mean").to_numpy()


def shared_part(labels: pd.DataFrame) -> pd.DataFrame:
    """participant_id, video, s: the mean centred rating of the video among the other participants.

    The OTHERS definition of the project's shared clip_part (the clip's part section above); Q3 (DOC_Q3)
    uses its EXPLORATION definition, and analysis/readout.py two_parts measures their agreement."""
    return clip_part(labels, labels.participant_id.unique(), leave_out_self=True,
                     repeats="first").rename(columns={"clip_part": "s"})


def split_rating(rating: np.ndarray, s_raw: np.ndarray, who: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The shared part (s_raw centred within the participant) and the personal part (centred rating - s)."""
    s = _within(s_raw, who)
    return s, _within(rating, who) - s


def _r(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a, b)[0, 1])


def compare(p: np.ndarray, s: np.ndarray, d: np.ndarray, who: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict:
    """Pearson of p (centred within the participant) with s and with d, and their difference, with
    intervals by bootstrap of the participants."""
    who = np.asarray(who)
    pc = _within(p, who)
    ids = np.unique(who)
    rows = {w: np.flatnonzero(who == w) for w in ids}
    rng = np.random.default_rng(seed)
    bs, bd = [], []
    for _ in range(n_boot):
        i = np.concatenate([rows[w] for w in rng.choice(ids, len(ids))])
        bs.append(_r(pc[i], s[i]))
        bd.append(_r(pc[i], d[i]))
    bs, bd = np.array(bs), np.array(bd)

    def ci(v):
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    rs, rd = _r(pc, s), _r(pc, d)
    return {"r_shared": {"r": rs, "ci": ci(bs)}, "r_personal": {"r": rd, "ci": ci(bd)},
            "shared_minus_personal": {"difference": rs - rd, "ci": ci(bs - bd)},
            "n_trials": int(len(p)), "n_participants": int(len(ids))}


def _proba(stack, trials, sessions, hand, fusion, body, cache: Path) -> np.ndarray:
    if cache.exists():
        return np.load(cache)
    keep = {}
    stack.summarise(fusion, body, hand["measures"], keep=keep, session=stack.sessions_of(trials, sessions),
                    weigh_trials=True, position=stack.position_of(trials, sessions))
    np.save(cache, keep["proba"]["position"])
    return keep["proba"]["position"]


def main_components(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=DOC_COMPONENTS.splitlines()[0])
    p.add_argument("--sessions", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--seeds", required=True, help="FUSION,BODY seed folders of seeds 1 to 5")
    p.add_argument("--seeds-new", required=True, help="FUSION,BODY seed folders of seeds 6 to 10")
    p.add_argument("--out", required=True)
    p.add_argument("--extra", default=str(ROOT / "out" / "exploration_v2"))
    p.add_argument("--participants", default=str(ROOT / "data" / "participants_train.csv"))
    p.add_argument("--labels", default=str(ROOT / "data" / "labels_train.csv"))
    a = p.parse_args(argv)
    sys.path.insert(0, str(ROOT / "analysis"))
    import hypotheses
    import representation
    import measures
    from representation import DELIVERED, all_windows
    trials, sessions, _ = representation.load(a.sessions, a.extra, a.split, a.participants)
    y, who, hand = representation.scored_measures(trials, sessions)
    t, _, usable = all_windows(trials, sessions)
    scored = usable & measures.scored_rows(t, (), [*DELIVERED, "y", "arousal_c"])
    tv = t.loc[scored, ["participant_id", "video"]].reset_index(drop=True)
    conf = set(json.loads(Path(a.split).read_text(encoding="utf-8"))["confirmation"])
    labels = pd.read_csv(a.labels)
    sh = shared_part(labels[labels.participant_id.isin(conf)])
    s_raw = tv.merge(sh, on=["participant_id", "video"], how="left", validate="many_to_one").s.to_numpy(float)
    keep_rows = np.isfinite(s_raw)
    results = {"exploratory": True, "n_trials_without_shared_part": int((~keep_rows).sum())}
    out = Path(a.out)
    for name, pair, cache in (("seeds_1_5", a.seeds, out.with_name("position.proba.npy")),
                              ("seeds_6_10", a.seeds_new, out.with_name("components_new.proba.npy"))):
        fusion, body = (representation.load_runs(f) for f in pair.split(","))
        first = next(iter(fusion.values()))
        assert np.array_equal(y, first["y"]) and np.array_equal(who, first["who"]), "not the trials of the seed files"
        prob = _proba(stack, trials, sessions, hand, fusion, body, cache)
        rating = np.asarray(first["rating"], float)
        w = who[keep_rows]
        s, d = split_rating(rating[keep_rows], s_raw[keep_rows], w)
        results[name] = compare(prob[keep_rows], s, d, w)
    lo = [results[k]["shared_minus_personal"]["ci"] for k in ("seeds_1_5", "seeds_6_10")]
    verdict = ("shared" if all(c[0] > 0 for c in lo) else "personal" if all(c[1] < 0 for c in lo) else "undetermined")
    results["rule"] = {"text": "shared (or personal) only if shared minus personal excludes zero on the same side "
                               "on seeds 1 to 5 and on seeds 6 to 10", "verdict": verdict}
    out.write_text(json.dumps(hypotheses._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")
    print("wrote", out)
    for k in ("seeds_1_5", "seeds_6_10"):
        r = results[k]
        print(k, "shared", round(r["r_shared"]["r"], 3), [round(v, 3) for v in r["r_shared"]["ci"]],
              "personal", round(r["r_personal"]["r"], 3), [round(v, 3) for v in r["r_personal"]["ci"]],
              "diff", round(r["shared_minus_personal"]["difference"], 3),
              [round(v, 3) for v in r["shared_minus_personal"]["ci"]])
    print("verdict", verdict)


# ====================================================================================================
# two_parts
# ====================================================================================================
DOC_TWO_PARTS = """The project's thread in one table: what reads the clip's part of arousal, and what reads the person's.

    python analysis/readout.py two_parts      # after model_findings; about twenty minutes on a CPU
    python analysis/reproduce.py figures        # draws analysis/figures/two_parts.png

Each rating is split into the clip's part (what the clip makes people feel) and the person's part (the
rating minus it), as Q3 does (DOC_Q3 above, rule of 18 November 2026).
This script, written on 25 November 2026 before its run, puts three things side by side:

  agreement  the two definitions of the clip's part the project uses (the clip's part section above): EXPLORATION,
             the clip's mean among the exploration raters (Q3), and OTHERS, among the other confirmation
             participants (analysis/readout.py components). Pearson correlation of the two, each centred within
             the participant, on the scored confirmation trials. Descriptive.
  q3         Q3 itself, as registered (DOC_Q3 above, settings of analysis/config/stimulus_v1.json).
             The slope of each of six signals on the two parts, Holm over the six; its verdicts are those of its rule.
  model      the delivered model's out-of-fold probability (`position`, seeds 1 to 5, the file
             position.proba.npy of model_findings) passed through the same regression, alone, on the
             trials it shares with Q3 (joined by session and trial). One reader, so no correction; it is
             descriptive and never enters the correction of the six signals.

The pupil stays among Q3's six signals: see PUPIL_NOTE. Only aggregate values are written
(out/reproduce/two_parts.json); no table of trials is written to disk.
"""


KEYS = ["session", "trial_ix"]
PUPIL_NOTE = ("The pupil stays in Q3: its rule, written on 18 November 2026, covers six signals with the pupil "
              "and corrects over the six, so removing it would change a rule after its run. On 25 November the "
              "organisers announced that the eye recordings are aligned neither with the other signals nor with "
              "the video timestamps: the pupil's line is read with that reserve. No model of the team reads the "
              "pupil, and no conclusion of the project rests on it.")


def _within_two_parts(v: pd.Series, who: pd.Series) -> pd.Series:
    return v - v.groupby(who).transform("mean")


def definition_agreement(labels: pd.DataFrame, split: dict, scored: pd.DataFrame) -> dict:
    """Pearson correlation of the EXPLORATION and OTHERS clip parts on the scored trials (participant_id,
    video), each centred within the participant over the trials that have both."""
    e = EXPLORATION
    expl = clip_part(labels, split[e["raters"]], leave_out_self=e["leave_out_self"], repeats=e["repeats"])
    o = OTHERS
    oth = clip_part(labels, split[o["raters"]], leave_out_self=o["leave_out_self"], repeats=o["repeats"])
    d = (scored.merge(expl.rename(columns={"clip_part": "expl"}), on="video", how="inner")
               .merge(oth.rename(columns={"clip_part": "others"}), on=["participant_id", "video"], how="inner"))
    x, y = _within_two_parts(d.expl, d.participant_id), _within_two_parts(d.others, d.participant_id)
    return {"r": float(np.corrcoef(x, y)[0, 1]), "n_trials": int(len(d)),
            "n_participants": int(d.participant_id.nunique())}


def model_slopes(trials: pd.DataFrame, proba: pd.DataFrame, clip: pd.Series, rating: str, n_boot: int,
                 seed: int) -> dict:
    """Q3's regression for the model's probability alone, on the trials it shares with Q3 (KEYS)."""
    d = trials.merge(proba[[*KEYS, "model"]], on=KEYS, how="inner", validate="one_to_one")
    parts = decompose(d, clip, rating)
    return {"n_common_trials": int(len(d)),
            "signals": analyse(parts, ["model"], "model", None, n_boot, seed)}


def _scored_trials(sessions: str, split: str, participants: str) -> pd.DataFrame:
    """session, trial_ix, participant_id, video of the scored trials, in the order of fusion.scored_measures."""
    import representation
    import measures
    from representation import DELIVERED, all_windows
    trials, sess, _ = representation.load(sessions, str(ROOT / "out" / "exploration_v2"), split, participants)
    t, _, usable = all_windows(trials, sess)
    scored = usable & measures.scored_rows(t, (), [*DELIVERED, "y", "arousal_c"])
    return t.loc[scored, ["session", "trial_ix", "participant_id", "video"]].reset_index(drop=True)


def main_two_parts(argv=None) -> None:
    p = argparse.ArgumentParser(description=DOC_TWO_PARTS.splitlines()[0])
    p.add_argument("--sessions", default=str(ROOT / "out" / "confirmation"))
    p.add_argument("--split", default=str(ROOT / "analysis" / "config" / "split_v1.json"))
    p.add_argument("--data", default=str(ROOT / "data"))
    p.add_argument("--proba", default=str(ROOT / "out" / "reproduce" / "position.proba.npy"),
                   help="out-of-fold probability of `position`, seeds 1 to 5 (model_findings)")
    p.add_argument("--out", default=str(ROOT / "out" / "reproduce"))
    a = p.parse_args(argv)
    config = ROOT / "analysis" / "config" / "stimulus_v1.json"               
    cfg = Config.load(config) if config.exists() else Config()
    split = load_split(Path(a.split))
    labels = rated(load_labels(Path(a.data)), cfg.rating)
    participants = str(Path(a.data) / "participants_train.csv")

    print("[1/3] Q3, as registered", flush=True)
    trials = team_trials(Path(a.sessions), split, Path(participants)).rename(columns={"arousal": cfg.rating})
    trials = trials[trials.participant_id.isin(set(split[cfg.eval_subset]))]
    clip = clip_targets(labels, split[cfg.fit_subset], cfg.rating, cfg.center_ratings, cfg.min_raters).target
    signals = list(TEAM_SIGNALS)
    q3 = analyse(decompose(trials, clip, cfg.rating), signals, signals[0], None, cfg.n_boot,
                          cfg.seed)

    print("[2/3] the model through the same regression", flush=True)
    scored = _scored_trials(a.sessions, a.split, participants)
    prob = np.load(a.proba)
    assert len(prob) == len(scored), "the probabilities are not those of the scored trials"
    model = model_slopes(trials, scored[KEYS].assign(model=prob), clip, cfg.rating, cfg.n_boot, cfg.seed)

    print("[3/3] agreement of the two definitions of the clip's part", flush=True)
    conf = scored[scored.participant_id.isin(set(split["confirmation"]))][["participant_id", "video"]]
    agreement = definition_agreement(labels, split, conf)

    res = {"exploratory": True, "written": "25 November 2026, before the run",
           "definitions": {"q3_and_model": "EXPLORATION", "components": "OTHERS"},
           "agreement": agreement, "q3": q3, "model": model, "pupil_note": PUPIL_NOTE}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "two_parts.json").write_text(json.dumps(res, indent=1, allow_nan=False), encoding="utf-8")
    m = model["signals"]["model"]
    print(f"\nagreement of the two definitions: r = {agreement['r']:.3f} ({agreement['n_trials']} trials)")
    print(f"model: clip part {m['clip']['slope']:+.3f} {m['clip']['ci']}, "
          f"person part {m['personal']['slope']:+.3f} {m['personal']['ci']} ({model['n_common_trials']} trials)")


# ====================================================================================================
# postprocess_score
# ====================================================================================================
DOC_POSTPROCESS_SCORE = """The score of the delivered model with its two last steps, smoothing and shrunk recentring. DESCRIPTIVE.

    python analysis/readout.py postprocess_score --out out/confirmation/postprocess_score.json    # seeds 1-5

analysis/representation.py stack scores the delivered model (`flow_sixth_pe`, 0.574) as the mean of its six
out-of-group probabilities shifted by the median of each session. The delivered model (model/combined.py,
`stacked`) does two more things: it smooths each probability with its neighbours (0.9 / 0.1, neighbours
within 120 s) and shrinks the session shift by n / (n + 32), then clips to [0, 1]. This script applies
those exact functions to the same out-of-group probabilities (same groups, seeds, trials and weights)
and reports four variants: neither step (should give back 0.574), smoothing only, shrinking only, both
(the delivered model). Paired differences against `neither`, participants resampled 2000 times. No rule:
both steps were delivered by decision; this only says what score the model as delivered reaches.
"""


O = ROOT / "out" / "confirmation"
SPLIT = ROOT / "analysis" / "config" / "split_v1.json"
EMG = ["emg_frontal_video", "emg_central_video", "emg_posterior_video"]   # as in delivered_figures


def variants(mean: np.ndarray, who: np.ndarray, session: np.ndarray, onset: np.ndarray) -> dict:
    smooth = (1 - SMOOTH) * mean + SMOOTH * neighbours(mean, onset, session)
    return {"neither": shift(mean, session),                              # stack, 0.574
            "smoothing": shift(smooth, session),
            "shrinking": np.clip(shrunk_shift(mean, who, session), 0, 1),
            "both": np.clip(shrunk_shift(smooth, who, session), 0, 1)}  # model/combined.py, stacked()


def main_postprocess_score(argv: Sequence[str] | None = None) -> None:
    a = argparse.ArgumentParser(description=DOC_POSTPROCESS_SCORE.splitlines()[0])
    a.add_argument("--out", default=str(O / "postprocess_score.json"))
    args = a.parse_args(argv)
    trials, sessions, _ = load(str(O), str(ROOT / "out" / "exploration_v2"), str(SPLIT),
                                        str(ROOT / "data" / "participants_train.csv"))
    _, who_m, hand = scored_measures(trials, sessions)
    t, _, scored = _scored(trials, sessions)
    emg = np.nan_to_num(centre_rows(t[EMG].to_numpy(float)[scored], who_m))
    xm = np.column_stack([hand["measures"], emg, position_of(trials, sessions)])
    session, onset = sessions_of(trials, sessions), t.onset.to_numpy(float)[scored]
    fusion, body = load_runs(O / "pretrain_seeds_gpu"), load_runs(O / "pretrain_seeds_combined_emb")
    jepa, flow = load_runs(O / "pretrain_seeds_jepa160_lag6_pe"), load_runs(O / "pretrain_seeds_flowcon160_lag6_pe")
    first = fusion[1]
    y, who, rating = np.asarray(first["y"], float), first["who"], np.asarray(first["rating"], float)
    assert np.array_equal(who, who_m) and len(session) == len(y) == len(onset), "not the trials of the seed files"
    members = [(fusion, True, "logistic", "emb_"), (body, True, "logistic", "emb_"),
               (fusion, False, "logistic", "emb_"), (fusion, False, "boosting", "emb_"),
               (jepa, True, "logistic", "emb_pe_"), (flow, True, "logistic", "emb_pe_")]   # flow_sixth_pe
    parts = [refit(runs, emb, kind, xm, True, y, who, rating, key) for runs, emb, kind, key in members]
    proba = variants(np.mean(parts, axis=0), who, session, onset)
    ids, codes = np.unique(who, return_inverse=True)
    draws = np.random.default_rng(0).integers(0, len(ids), (2000, len(ids)))
    res = {"n_trials": int(len(y)), "n_participants": int(len(ids)), "seeds": sorted(fusion), "variants": {}}
    for name, p in proba.items():
        s = _stats(y, p, codes, len(ids))
        res["variants"][name] = {"balanced_accuracy": float(_balanced(s, np.arange(len(ids)))),
                                 "ci": [float(q) for q in np.nanpercentile(_balanced(s, draws), [2.5, 97.5])]}
        if name != "neither":
            res["variants"][name]["minus_neither"] = paired_difference(y, p, proba["neither"], who, 2000, 0)
    Path(args.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


COMMANDS = {"ceiling": main_ceiling, "components": main_components, "two_parts": main_two_parts,
            "postprocess_score": main_postprocess_score}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        sys.exit(f"usage: python {sys.argv[0]} {{{'|'.join(COMMANDS)}}} [options]")
    command = sys.argv.pop(1)
    sys.argv[0] = f"{sys.argv[0]} {command}"
    COMMANDS[command]()
