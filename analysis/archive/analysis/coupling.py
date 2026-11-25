"""Brain -> heart and heart -> brain: does each organ predict the other in people never seen, and
does that coupling change with rated arousal? EXPLORATORY (after the single confirmation run).

    python analysis/archive/analysis/coupling.py --sessions out/confirmation --split analysis/config/split_v1.json
        --out out/confirmation/coupling.json

Unit: one trial; every signal z-scored within its participant (decode.centre).
- brain_to_heart: ridge regression of the heart response `dhr` on the EEG (aperiodic exponent and
  offset per region, power per band and region).
- heart_to_brain: ridge regression of the whole-scalp exponent `exp_0_all_video` on the heart
  (dhr and the shape of the cardiac response, analysis/archive/analysis/heart_shape.py).
Both are scored by out-of-sample R^2, folds made of whole participants.
1. Better than what videos share? Cross-video null as for H3: each trial's predictors are taken
   from another participant who saw the same video, recentred, and the model is refitted.
2. Does the coupling change with arousal? R^2 in trials above minus below the participant's
   median rating, interval and two-sided p from resampling participants.
5. beyond_emg: 1 to 3 again with the muscle activity (emg_all_video) removed from both sides.
4. Artefact checks (artefact_checks): EEG families apart, cardiac leak, cleaned sessions.
3. Does one direction win? R^2 brain_to_heart minus heart_to_brain, same resampling.
Both signals come from the same 10 s window: "predicts", not "causes".
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "analysis"))
import confirm  # noqa: E402
from confirm import donor_sampler  # noqa: E402
from decode import APERIODIC, BAND, centre, splits  # noqa: E402
from heart_shape import SHAPE, add_shape  # noqa: E402

BRAIN = (*APERIODIC, *BAND)
HEART = ("dhr", *SHAPE)
TARGETS = {"brain_to_heart": (BRAIN, "dhr"), "heart_to_brain": (HEART, "exp_0_all_video")}
ALPHAS = np.logspace(-2, 4, 13)
EMG = ("emg_all_video",)            # muscle activity: raises the heart rate and blurs the EEG


def oof(data: pd.DataFrame, features: Sequence[str], target: str, seed: int = 0,
        control: Sequence[str] = ()) -> tuple[np.ndarray, np.ndarray]:
    """(centred target, out-of-fold prediction); folds of whole participants. With `control`, the
    predictors and the target are first freed of the (centred) control signals by a linear fit on the
    training participants, and the score is on the residual target."""
    c = centre(data, [*features, target, *control])
    X, y = c[list(features)].to_numpy(float), c[target].to_numpy(float)
    Z = c[list(control)].to_numpy(float)
    pred, out = np.zeros(len(y)), y.copy()
    for train, test in splits("participants", data.participant_id.to_numpy(), data.video.to_numpy(), y, seed):
        Xf, yf = X, y
        if len(control):
            M = np.column_stack([X, y])
            beta = np.linalg.lstsq(Z[train], M[train], rcond=None)[0]
            R = M - Z @ beta
            Xf, yf = R[:, :-1], R[:, -1]
            out[test] = yf[test]
        pred[test] = RidgeCV(alphas=ALPHAS).fit(Xf[train], yf[train]).predict(Xf[test])
    return out, pred


def _sums(y, pred, who, mask):
    """Per participant: squared error and squared target (the target has mean 0 within each person)."""
    k = int(who.max()) + 1
    return (np.bincount(who, ((y - pred) ** 2) * mask, k), np.bincount(who, (y ** 2) * mask, k))


def _r2(sse, sst):
    return float(1 - sse.sum() / sst.sum())


def r2_by(y: np.ndarray, pred: np.ndarray, who: np.ndarray, high: np.ndarray) -> dict:
    """Out-of-sample R^2 on all trials, those rated high and those rated low."""
    who = pd.factorize(who)[0]
    return {name: _r2(*_sums(y, pred, who, m.astype(float)))
            for name, m in (("all", np.ones(len(y))), ("high", high == 1), ("low", high == 0))}


def directed(data: pd.DataFrame, features: Sequence[str], target: str, seed: int = 0,
             control: Sequence[str] = ()) -> dict:
    y, pred = oof(data, features, target, seed, control)
    return {"features": list(features), "target": target, "r2": r2_by(y, pred, data.participant_id.to_numpy(),
                                                                       data.y.to_numpy()), "_y": y, "_pred": pred}


def cross_video_null(data: pd.DataFrame, features: Sequence[str], target: str, n_perm: int = 100,
                     seed: int = 0, control: Sequence[str] = ()) -> dict:
    """Is the out-of-sample R^2 above that obtained with predictors from another viewer of the same video?"""
    keep, draw = donor_sampler(data.video.to_numpy(), data.participant_id.to_numpy())
    d = data[keep].reset_index(drop=True)
    observed = directed(d, features, target, seed, control)["r2"]["all"]
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_perm):
        donors = draw(rng)
        swapped = d.copy()
        swapped[list(features)] = data[list(features)].to_numpy()[donors]
        null.append(directed(swapped, features, target, seed, control)["r2"]["all"])
    null = np.asarray(null)
    return {"observed": observed, "null_mean": float(null.mean()), "null_95": float(np.percentile(null, 95)),
            "p": float((1 + (null >= observed).sum()) / (1 + n_perm)), "n_perm": n_perm,
            "n_trials": int(len(d)), "n_skipped": int((~keep).sum())}


def _boot(parts: dict, who: np.ndarray, n_boot: int, seed: int, stat) -> dict:
    """Difference `stat` of R^2 values over participants resampled with replacement."""
    k = int(who.max()) + 1
    draws = np.random.default_rng(seed).integers(0, k, (n_boot, k))
    whole = stat({n: (a.sum(), b.sum()) for n, (a, b) in parts.items()})
    boot = np.array([stat({n: (a[i].sum(), b[i].sum()) for n, (a, b) in parts.items()}) for i in draws])
    p = min(1.0, max(2 * min(np.mean(boot <= 0), np.mean(boot >= 0)), 1 / n_boot))
    return {"difference": float(whole), "ci": [float(v) for v in np.percentile(boot, [2.5, 97.5])], "p": float(p)}


def r2s(s):
    return 1 - s[0] / s[1]


def run(trials: pd.DataFrame, n_perm: int = 100, n_boot: int = 2000, seed: int = 0,
        control: Sequence[str] = ()) -> dict:
    needed = sorted({*BRAIN, *HEART, "exp_0_all_video", "y", "video", *control})
    data = trials.dropna(subset=needed).reset_index(drop=True)
    who = pd.factorize(data.participant_id)[0]
    high = data.y.to_numpy()
    out = {"status": "complete", "exploratory": True, "n_trials": int(len(data)),
           "n_participants": int(data.participant_id.nunique()), "control": list(control), "same_window_warning":
           "brain and heart are measured in the same window: one predicts the other, nothing says which causes which"}
    sums = {}
    for name, (features, target) in TARGETS.items():
        d = directed(data, features, target, seed, control)
        y, pred = d.pop("_y"), d.pop("_pred")
        hi, lo = _sums(y, pred, who, (high == 1) * 1.0), _sums(y, pred, who, (high == 0) * 1.0)
        sums[name] = _sums(y, pred, who, np.ones(len(y)))
        d["arousal"] = _boot({"hi": hi, "lo": lo}, who, n_boot, seed, lambda s: r2s(s["hi"]) - r2s(s["lo"]))
        d["cross_video_null"] = cross_video_null(data, features, target, n_perm, seed, control)
        out[name] = d
    out["direction"] = _boot({"bh": sums["brain_to_heart"], "hb": sums["heart_to_brain"]}, who, n_boot, seed,
                             lambda s: r2s(s["bh"]) - r2s(s["hb"]))
    return out


def _arm(data, features, target, seed, who, high):
    """Per-participant sums of the out-of-sample fit, on all trials and on those rated high and low."""
    y, pred = oof(data, features, target, seed)
    return {k: _sums(y, pred, who, m * 1.0) for k, m in (("all", np.ones(len(y), bool)), ("hi", high == 1),
                                                         ("lo", high == 0))}


def artefact_checks(data: pd.DataFrame, leak: pd.Series, clean: pd.DataFrame, n_boot: int = 2000,
                    seed: int = 0) -> dict:
    """Could brain_to_heart be the heartbeat leaking into the EEG?
    - aperiodic_only / band_only: the EEG reduced to one family (bands are the most exposed);
    - leak: R^2 in sessions above minus below the median cardiac leak of the session (the artefact
      predicts a positive difference);
    - cleaned: aperiodic_only before and after the cardiac cleaning, same trials (the artefact
      predicts a drop)."""
    data = data.dropna(subset=sorted({*BRAIN, "dhr", "y", "video"})).reset_index(drop=True)
    who, high = pd.factorize(data.participant_id)[0], data.y.to_numpy()
    out = {}
    hilo = lambda s: r2s(s["hi"]) - r2s(s["lo"])  # noqa: E731
    for name, features in (("aperiodic_only", APERIODIC), ("band_only", BAND)):
        a = _arm(data, features, "dhr", seed, who, high)
        out[name] = {"features": list(features), "r2": {"all": r2s([v.sum() for v in a["all"]]),
                                                         "high": r2s([v.sum() for v in a["hi"]]),
                                                         "low": r2s([v.sum() for v in a["lo"]])},
                     "arousal": _boot({"hi": a["hi"], "lo": a["lo"]}, who, n_boot, seed, hilo)}
    y, pred = oof(data, BRAIN, "dhr", seed)
    lk = data.session.map(leak).to_numpy(float)
    above = lk > np.nanmedian(lk)
    parts = {"hi": _sums(y, pred, who, above * 1.0), "lo": _sums(y, pred, who, (~above & ~np.isnan(lk)) * 1.0)}
    out["leak"] = {**_boot(parts, who, n_boot, seed, hilo), "r2_high_leak": r2s([v.sum() for v in parts["hi"]]),
                   "r2_low_leak": r2s([v.sum() for v in parts["lo"]])}
    c = clean.dropna(subset=list(APERIODIC))
    both = data.merge(c, on=["session", "marker"], suffixes=("", "_clean"))
    both = both[both.groupby("participant_id").participant_id.transform("size") >= 10].reset_index(drop=True)
    w = pd.factorize(both.participant_id)[0]
    before = _sums(*oof(both, APERIODIC, "dhr", seed), w, np.ones(len(both)))
    after_data = both.assign(**{a: both[f"{a}_clean"] for a in APERIODIC})
    after = _sums(*oof(after_data, APERIODIC, "dhr", seed), w, np.ones(len(both)))
    out["cleaned"] = {"n_sessions": int(both.session.nunique()), "n_trials": int(len(both)),
                      "before": r2s([v.sum() for v in before]), "after": r2s([v.sum() for v in after]),
                      "difference": _boot({"b": before, "a": after}, w, n_boot, seed, lambda s: r2s(s["b"]) - r2s(s["a"]))}
    return out


def main(argv: Sequence[str] | None = None) -> None:
    from decode import prepare
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--sessions", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n-perm", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--participants", default=str(ROOT / "data" / "participants_train.csv"))
    a = p.parse_args(argv)
    trials, _ = prepare(a.sessions, a.split, a.participants)
    trials, counts = add_shape(trials, Path(a.sessions) / "sessions")
    results = {"code_version": confirm.code_version(), "seed": a.seed, "counts": counts,
               **run(trials, a.n_perm, seed=a.seed)}
    clean = confirm.load_trials(Path(a.sessions) / "sessions_clean", json.loads(Path(a.split).read_text(encoding="utf-8")),
                                "confirmation", a.participants)
    results["beyond_emg"] = run(trials, a.n_perm, seed=a.seed, control=EMG)
    results["artefact"] = artefact_checks(trials, confirm.session_leak(Path(a.sessions) / "sessions"),
                                          clean[["session", "marker", *APERIODIC]])
    Path(a.out).write_text(json.dumps(confirm._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
