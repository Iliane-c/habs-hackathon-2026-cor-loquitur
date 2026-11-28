"""Does the body read the arousal of the content, or the participant's own deviation from it?
EXPLORATORY, rule written before the run (24 November).

    python analysis/readout/components.py --sessions out/confirmation --split analysis/config/split_v1.json
        --seeds out/confirmation/pretrain_seeds_gpu,out/confirmation/pretrain_seeds_combined_emb
        --seeds-new out/confirmation/pretrain_seeds_gpu_new,out/confirmation/pretrain_seeds_combined_emb_new
        --out out/confirmation/components.json

The ceiling (analysis/readout/ceiling.py) showed that the mean rating of a video among the other participants
explains about a third of a centred rating, and the body model about 4 %. Here the centred rating c of
each scored trial (rating minus the participant's mean over their scored trials) is split into
- the shared part s: the mean centred rating of the same video among the OTHER confirmation participants
  (data/labels_train.csv, every rated video; the participant left out, at least one other rater),
  centred within the participant over their scored trials (the OTHERS definition of the project's shared
  stimulus/targets.clip_part; Q3 of the stimulus module uses its EXPLORATION definition);
- the personal part d = c - s.
The video is never an input of a model: it only splits the rating after the fact, as for the reference
0.697. The prediction p is the out-of-fold probability of `position` (analysis/representation/stack.py), centred within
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
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def _within(v: np.ndarray, who: np.ndarray) -> np.ndarray:
    v = np.asarray(v, float)
    return v - pd.Series(v).groupby(np.asarray(who)).transform("mean").to_numpy()


def shared_part(labels: pd.DataFrame) -> pd.DataFrame:
    """participant_id, video, s: the mean centred rating of the video among the other participants.

    The OTHERS definition of the project's shared clip_part (stimulus/targets.py); Q3 of the stimulus
    module uses its EXPLORATION definition, and analysis/reproduce/two_parts.py measures their agreement."""
    sys.path.insert(0, str(ROOT))
    from stimulus.targets import clip_part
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


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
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
    import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
    import confirm
    import stack
    from blend import SCORED
    from fusion import DELIVERED, all_windows
    trials, sessions, _ = stack.load_sessions(a.sessions, a.extra, a.split, a.participants)
    y, who, hand = stack.scored_measures(trials, sessions)
    t, _, usable = all_windows(trials, sessions)
    scored = usable & t[[*SCORED, *DELIVERED, "y", "arousal_c"]].notna().all(axis=1).to_numpy()
    tv = t.loc[scored, ["participant_id", "video"]].reset_index(drop=True)
    conf = set(json.loads(Path(a.split).read_text(encoding="utf-8"))["confirmation"])
    labels = pd.read_csv(a.labels)
    sh = shared_part(labels[labels.participant_id.isin(conf)])
    s_raw = tv.merge(sh, on=["participant_id", "video"], how="left", validate="many_to_one").s.to_numpy(float)
    keep_rows = np.isfinite(s_raw)
    results = {"exploratory": True, "n_trials_without_shared_part": int((~keep_rows).sum())}
    out = Path(a.out)
    for name, pair, cache in (("seeds_1_5", a.seeds, out.with_name("readability.proba.npy")),
                              ("seeds_6_10", a.seeds_new, out.with_name("components_new.proba.npy"))):
        fusion, body = (stack.load(f) for f in pair.split(","))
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
    out.write_text(json.dumps(confirm._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")
    print("wrote", out)
    for k in ("seeds_1_5", "seeds_6_10"):
        r = results[k]
        print(k, "shared", round(r["r_shared"]["r"], 3), [round(v, 3) for v in r["r_shared"]["ci"]],
              "personal", round(r["r_personal"]["r"], 3), [round(v, 3) for v in r["r_personal"]["ci"]],
              "diff", round(r["shared_minus_personal"]["difference"], 3),
              [round(v, 3) for v in r["shared_minus_personal"]["ci"]])
    print("verdict", verdict)


if __name__ == "__main__":
    main()
