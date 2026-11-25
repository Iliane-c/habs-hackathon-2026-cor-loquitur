"""Three changes of the delivered model together, tested once on participants set aside. EXPLORATORY.

    python analysis/archive/analysis/holdout.py --sessions out/confirmation --held out/exploration_v2
        --split analysis/config/split_v1.json --out out/confirmation/holdout.json

Run after the one-shot confirmatory analysis: every number here is exploratory. On the
confirmation participants, three independent changes of the delivered model each moved the
balanced accuracy up by about half a point, with an interval that held zero:
  - a regression on the order of the ratings instead of two classes (analysis/ranking.py);
  - the mean of the ensemble and of the regression on the per-trial measures (analysis/blend.py);
  - a threshold at the participant's own median probability (analysis/threshold.py).
Putting them together and testing their sum on the same participants would be choosing after the
fact. The 63 exploration participants give a clean test: their ratings were used for no choice
about this model (the frozen settings were chosen on them without the ratings, and the alignment
read their signals, never their ratings). The test is run once: the script refuses to run again.

Both models are trained on the confirmation participants only and read the same encoders, those
of the delivered file (model/fusion_model.npz, five members):
  delivered   the delivered code as it is (model.fusion.predict_windows), threshold 0.5
  combined    per member, the pairwise regression fitted on the rated confirmation trials; the
              mean of the members; averaged, with equal weights, with the two-class regression
              on the per-trial measures (`all` of analysis/decode.py) fitted on the confirmation
              trials; then shifted by the median of the participant's trials
  ranking, blend, shift   each change alone on the delivered model: described, not in the rule
Scored trials: the rated trials of the exploration participants with a usable window and every
measure. Inputs and measures are centred within the participant, as at delivery.

What the test cannot do: 63 participants give an interval about twice as wide as the 215 of the
cross-validation; a gain of one point may not show. A result whose interval holds zero does not
say that the changes are useless. The encoders have seen the signals of these participants
during the alignment: both models share them, so the difference stays fair, but the levels are
a little flattering.

Rule, written before the run: the three changes are delivered together only if `combined` minus
`delivered` is positive and its interval excludes zero (participants resampled).
The output holds no value of a single participant or session.
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT))
import confirm  # noqa: E402
import decode  # noqa: E402
from align import load_session  # noqa: E402
from model import fusion as delivered  # noqa: E402
from fusion import MODALITIES, _logistic, _stats, all_windows, centre_rows, paired_difference  # noqa: E402
from pretrain_seeds import _balanced  # noqa: E402
from ranking import rank_scores  # noqa: E402
from threshold import shift  # noqa: E402

MEASURES = decode.SETS["all"]
CHANGES = ("combined", "ranking", "blend", "shift")


def evaluate(y: np.ndarray, who: np.ndarray, base: np.ndarray, rank: np.ndarray, measures: np.ndarray,
             n_boot: int = 2000, seed: int = 0) -> dict:
    """Scores of the delivered model, of each change and of the three together, and the rule.

    base, rank: probability of the delivered ensemble and of the ensemble of pairwise regressions;
    measures: probability of the regression on the per-trial measures. Same trials for all.
    """
    proba = {"delivered": base, "ranking": rank, "blend": (base + measures) / 2, "shift": shift(base, who),
             "combined": shift((rank + measures) / 2, who), "measures": measures}
    codes, ids = pd.factorize(who)
    draws = np.random.default_rng(seed).integers(0, len(ids), (n_boot, len(ids)))
    models = {}
    for name, p in proba.items():
        s = _stats(y, p, codes, len(ids))
        models[name] = {"balanced_accuracy": float(_balanced(s, np.arange(len(ids)))),
                        "ci": [float(q) for q in np.nanpercentile(_balanced(s, draws), [2.5, 97.5])]}
    diffs = {f"{a}_minus_delivered": paired_difference(y, proba[a], base, who, n_boot, seed) for a in CHANGES}
    return {"n_trials": int(len(y)), "n_participants": int(len(ids)), "share_high": float(np.mean(y)),
            "models": models, "differences": diffs,
            "rule": {"text": "deliver the three changes together only if combined minus delivered is positive and "
                             "its interval excludes zero",
                     "deliver_the_three_changes": bool(diffs["combined_minus_delivered"]["ci"][0] > 0)}}


def member_inputs(member: dict, win: dict, usable: np.ndarray, who: np.ndarray) -> np.ndarray:
    """Input of the regression of one member for every trial (NaN rows where unusable), centred as at delivery."""
    x = np.full((len(usable), len(member["coef"])), np.nan)
    if usable.any():
        e = delivered.embed(member, {m: win[m][usable] for m in MODALITIES})
        x[usable] = centre_rows(e, who[usable])
    return x


def rank_ensemble(model: dict, train: tuple, test: tuple) -> np.ndarray:
    """Mean over the members of the pairwise regression fitted on `train` and applied to `test`.

    train: (trials, windows, usable) of the training participants; test: the same for the others.
    NaN where the window of a test trial is unusable.
    """
    (tr, win_a, ok_a), (te, win_b, ok_b) = train, test
    who_a, who_b = tr.participant_id.to_numpy(), te.participant_id.to_numpy()
    rated = ok_a & tr.arousal.notna().to_numpy() & tr.y.notna().to_numpy()
    rows_a, rows_b = np.flatnonzero(rated), np.flatnonzero(ok_b)
    out = []
    for member in model["members"]:
        x = np.vstack([member_inputs(member, win_a, ok_a, who_a)[rows_a], member_inputs(member, win_b, ok_b, who_b)[rows_b]])
        p = np.full(len(te), np.nan)
        p[rows_b] = rank_scores(x, np.r_[tr.arousal.to_numpy(float)[rows_a], np.zeros(len(rows_b))],
                                np.r_[who_a[rows_a], who_b[rows_b]], np.arange(len(rows_a)),
                                len(rows_a) + np.arange(len(rows_b)))
        out.append(p)
    return np.mean(out, axis=0)


def measures_model(train: pd.DataFrame, test: pd.DataFrame, columns: Sequence[str] = MEASURES) -> np.ndarray:
    """Probability of the test trials from the two-class regression on the measures; NaN without every measure."""
    cols = list(columns)
    a = train.dropna(subset=[*cols, "y"])
    ok = test[cols].notna().all(axis=1).to_numpy()
    b = test[ok]
    x = np.vstack([centre_rows(a[cols].to_numpy(float), a.participant_id.to_numpy()),
                   centre_rows(b[cols].to_numpy(float), b.participant_id.to_numpy())])
    p = np.full(len(test), np.nan)
    p[ok] = _logistic(x, np.r_[a.y.to_numpy(float), np.zeros(len(b))], np.arange(len(a)), len(a) + np.arange(len(b)))
    return p


def _load(folder: Path, trials: pd.DataFrame) -> tuple:
    ecg_ok = confirm.session_ecg_ok(folder)
    sessions = [load_session(folder, stem, tr) for stem, tr in trials.groupby("session") if ecg_ok.get(stem, False)]
    return all_windows(trials, [s for s in sessions if s is not None])


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--sessions", required=True, help="output folder of the confirmation set")
    p.add_argument("--held", required=True, help="output folder of the exploration set, with its side tables")
    p.add_argument("--split", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default=str(delivered.MODEL_FILE))
    p.add_argument("--participants", default=str(ROOT / "data" / "participants_train.csv"))
    a = p.parse_args(argv)
    if Path(a.out).exists():
        raise SystemExit(f"{a.out} exists: this test is run once")
    model = delivered.load(Path(a.model))
    train_plain, _ = decode.prepare(a.sessions, a.split, a.participants, no_extra=True)      # as model/train_fusion.py
    train_full, _ = decode.prepare(a.sessions, a.split, a.participants)
    held, _ = decode.prepare(a.held, a.split, a.participants, subset="exploration")
    assert not set(held.participant_id) & set(train_full.participant_id), "a participant is in both sets"
    train = _load(Path(a.sessions) / "sessions", train_plain)
    te, win, usable = _load(Path(a.held) / "sessions", held)
    who = te.participant_id.to_numpy()
    base = delivered.predict_windows(model, win, usable, who)
    rank = rank_ensemble(model, train, (te, win, usable))
    measures = measures_model(train_full, te)
    rows = np.flatnonzero(np.isfinite(base) & np.isfinite(rank) & np.isfinite(measures) & te.y.notna().to_numpy())
    print(f"{len(rows)} scored trials of {len(set(who[rows]))} participants", flush=True)
    results = {"code_version": confirm.code_version(), "status": "complete", "exploratory": True,
               "held_out": "exploration", "members": len(model["members"]), "n_measures": len(MEASURES),
               "n_held_trials": int(len(te)), "n_held_trials_with_window": int(usable.sum()),
               **evaluate(te.y.to_numpy(float)[rows], who[rows], base[rows], rank[rows], measures[rows])}
    Path(a.out).write_text(json.dumps(confirm._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
