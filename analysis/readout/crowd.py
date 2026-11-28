"""How many viewers' bodies does it take to rate a clip? EXPLORATORY, rule written before the run (25 November).

    python analysis/readout/crowd.py            # reads the cached out-of-fold probabilities of out/reproduce/

The body reads the clip's part of arousal more than the person's part (analysis/readout/components.py). Turned
around: averaging the model's output over N viewers of a clip should recover what the clip makes everyone
feel, as a crowd of raters would, without asking anyone.

For each clip, its viewers among the confirmation participants are split at random into
- a crowd of N viewers: x = mean of their out-of-fold probability (centred within each participant);
- the raters, every other viewer: y = mean of their centred rating (the clip's part, as in stimulus/targets.py).
r_body(N) = Pearson of x and y across clips. The same with x = mean centred rating of the crowd gives
r_human(N), the agreement of N human raters with the others, as a reference. Each of 500 draws redraws the
crowds and resamples the clips with replacement; a value is the mean over draws, its interval the 2.5 and
97.5 percentiles. A participant's repeated viewing of a clip counts once (the first).
The probability is the mean of the first four members with the position (out/reproduce/readability.proba.npy
for seeds 1 to 5, components_new.proba.npy for seeds 6 to 10), the input of the three findings of
analysis/reproduce/model_findings.py. The video is never an input: it only groups the trials after the fact.

Clips kept: those with at least NMAX + 10 viewers, NMAX = 30; if fewer than 50 clips qualify, NMAX = 20.
The same clips serve every N, N in {1, 2, 3, 5, 10, 15, 20, 30} up to NMAX. NREF = 20.

Rule.
- "A crowd's bodies rate the clip" only if r_body(NREF) is positive with an interval excluding zero on
  seeds 1 to 5 AND on seeds 6 to 10.
- "The crowd adds to one viewer" only if r_body(NREF) - r_body(1), paired within each draw, excludes zero
  above on both seed sets.
- Reported, without a decision: K, the smallest N whose r_body(N) reaches r_human(1) (how many bodies are
  worth one rating; "more than NMAX" if none), and N90, the smallest N reaching 90 % of r_body(NMAX).
Interpretation notes, written before:
- the model was trained on other viewers of the same clips (folds group participants, not clips), so the
  claim holds for these 256 clips, not for clips never seen; it is the same caveat as components.py, and
  averaging viewers may amplify it;
- part of what the body follows may be the clip's light and sound rather than its emotion (stimulus Q3c);
- y is itself a mean of a few dozen raters, so no r can reach 1.

The output holds no value of a single participant, session or clip.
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
GRID = (1, 2, 3, 5, 10, 15, 20, 30)
NREF = 20


def _within(v, who) -> np.ndarray:
    v = np.asarray(v, float)
    return v - pd.Series(v).groupby(np.asarray(who)).transform("mean").to_numpy()


def viewers(p: np.ndarray, rating: np.ndarray, who: np.ndarray, video: np.ndarray) -> dict:
    """{video: (centred probabilities, centred ratings)} of its viewers, a repeated viewing counted once."""
    t = pd.DataFrame({"who": who, "video": video, "p": _within(p, who), "c": _within(rating, who)})
    t = t.drop_duplicates(["who", "video"], keep="first")
    return {v: (g.p.to_numpy(), g.c.to_numpy()) for v, g in t.groupby("video", sort=True)}


def keep_clips(by_clip: dict, nmax: int = 30, min_clips: int = 50) -> tuple[list, int]:
    """The clips with at least nmax + 10 viewers, nmax lowered to 20 if fewer than min_clips qualify."""
    for n in (nmax, 20):
        clips = [v for v, (p, _) in by_clip.items() if len(p) >= n + 10]
        if len(clips) >= min_clips:
            return clips, n
    return clips, 20


def _r(a, b) -> float:
    return float(np.corrcoef(a, b)[0, 1])


def curve(by_clip: dict, clips: list, grid: Sequence[int], n_draws: int = 500, seed: int = 0) -> dict:
    """r_body(N) and r_human(N) per draw, each draw redrawing the crowds and resampling the clips."""
    rng = np.random.default_rng(seed)
    body = np.empty((n_draws, len(grid)))
    human = np.empty((n_draws, len(grid)))
    for d in range(n_draws):
        pick = rng.choice(len(clips), len(clips))
        for j, n in enumerate(grid):
            xb, xh, y = [], [], []
            for i in pick:
                p, c = by_clip[clips[i]]
                order = rng.permutation(len(p))
                crowd, rest = order[:n], order[n:]
                xb.append(p[crowd].mean())
                xh.append(c[crowd].mean())
                y.append(c[rest].mean())
            body[d, j], human[d, j] = _r(xb, y), _r(xh, y)
    return {"body": body, "human": human}


def summarise(draws: dict, grid: Sequence[int], nref: int = NREF) -> dict:
    def stat(v):
        return {"r": float(np.mean(v)), "ci": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]}
    body, human = draws["body"], draws["human"]
    mb, mh = body.mean(0), human.mean(0)
    j_ref, j1 = list(grid).index(nref), list(grid).index(1)
    reach = [n for n, r in zip(grid, mb) if r >= mh[j1]]
    n90 = next(n for n, r in zip(grid, mb) if r >= 0.9 * mb[-1])
    return {"grid": list(grid),
            "r_body": {str(n): stat(body[:, j]) for j, n in enumerate(grid)},
            "r_human": {str(n): stat(human[:, j]) for j, n in enumerate(grid)},
            "gain_ref_minus_1": stat(body[:, j_ref] - body[:, j1]),
            "K_bodies_worth_one_rating": reach[0] if reach else f"more than {grid[-1]}",
            "N90": n90}


def verdict(results: dict, nref: int = NREF) -> dict:
    sets = ("seeds_1_5", "seeds_6_10")
    rates = all(results[s]["r_body"][str(nref)]["ci"][0] > 0 for s in sets)
    adds = all(results[s]["gain_ref_minus_1"]["ci"][0] > 0 for s in sets)
    return {"crowd_rates_the_clip": rates, "crowd_adds_to_one_viewer": adds}


def main(argv: Sequence[str] | None = None) -> None:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--sessions", default=str(ROOT / "out" / "confirmation"))
    a.add_argument("--split", default=str(ROOT / "analysis" / "config" / "split_v1.json"))
    a.add_argument("--fusion", default=str(ROOT / "out" / "confirmation" / "pretrain_seeds_gpu"))
    a.add_argument("--proba", default=str(ROOT / "out" / "reproduce" / "readability.proba.npy"))
    a.add_argument("--proba-new", default=str(ROOT / "out" / "reproduce" / "components_new.proba.npy"))
    a.add_argument("--extra", default=str(ROOT / "out" / "exploration_v2"))
    a.add_argument("--participants", default=str(ROOT / "data" / "participants_train.csv"))
    a.add_argument("--draws", type=int, default=500)
    a.add_argument("--out", default=str(ROOT / "out" / "reproduce" / "crowd.json"))
    o = a.parse_args(argv)
    sys.path.insert(0, str(ROOT / "analysis"))
    import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
    import confirm
    import stack
    from blend import SCORED
    from fusion import DELIVERED, all_windows
    trials, sessions, _ = stack.load_sessions(o.sessions, o.extra, o.split, o.participants)
    y, who, _ = stack.scored_measures(trials, sessions)
    t, _, usable = all_windows(trials, sessions)
    scored = usable & t[[*SCORED, *DELIVERED, "y", "arousal_c"]].notna().all(axis=1).to_numpy()
    video = t.loc[scored, "video"].to_numpy()
    first = next(iter(stack.load(o.fusion).values()))
    assert np.array_equal(who, first["who"]) and len(video) == len(who), "not the trials of the seed files"
    rating = np.asarray(first["rating"], float)

    results: dict = {"exploratory": True}
    for name, path in (("seeds_1_5", o.proba), ("seeds_6_10", o.proba_new)):
        p = np.load(path)
        assert len(p) == len(who), f"{path} does not hold the scored trials"
        by_clip = viewers(p, rating, who, video)
        clips, nmax = keep_clips(by_clip)
        grid = [n for n in GRID if n <= nmax]
        results[name] = summarise(curve(by_clip, clips, grid, o.draws), grid)
        results[name].update(n_clips=len(clips), nmax=nmax, n_participants=int(len(np.unique(who))))
    results["rule"] = verdict(results)
    out = Path(o.out)
    out.write_text(json.dumps(confirm._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")
    print("wrote", out)
    for s in ("seeds_1_5", "seeds_6_10"):
        r = results[s]
        print(s, f"{r['n_clips']} clips, N up to {r['nmax']}")
        for n in r["grid"]:
            b, h = r["r_body"][str(n)], r["r_human"][str(n)]
            print(f"  N={n:>2}  body {b['r']:+.3f} [{b['ci'][0]:+.3f} ; {b['ci'][1]:+.3f}]"
                  f"   human {h['r']:+.3f} [{h['ci'][0]:+.3f} ; {h['ci'][1]:+.3f}]")
        print("  gain N=20 - N=1", r["gain_ref_minus_1"], " K", r["K_bodies_worth_one_rating"], " N90", r["N90"])
    print("rule", results["rule"])


if __name__ == "__main__":
    main()
