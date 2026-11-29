"""Refit the regressions of the combined model with trials weighted by the distance of their rating to the
participant's median. Needs torch (Mantis) and the files of model/train_combined.py.

    python -m model.reweight_combined --sessions out/confirmation --split analysis/config/split_v1.json
        --heart-encoder out/ecg_emb --body-encoder out/mantis

The analysis/experiments/ scripts cited below are at the git tag archive-2026-11-28 (emg_member.py at
archive-2026-11-29).

Decision of 20 November 2026, by the author, WITHOUT a rule asking for it: analysis/representation/stack.py
--trial-weights gave +0.002 [-0.005 ; +0.008] on seeds 1 to 5 and +0.005 [-0.002 ; +0.012] on seeds 6 to
10, both positive but neither interval excluding zero (docs/RESULTS.md). The change is delivered as the
team delivered the order of the ratings and the blend on 14 November: by decision, with the expected
performance of the cross-validation and no claim that it beats the combined model.

The encoders of the ten members are kept as trained by model/train_combined.py; only what is fitted on
the ratings changes, as in the test: the two-class regression of each member, the logistic regression on
the measures (`blend`) and the boosting. Each training trial weighs |rating - median of the
participant's ratings|, scaled to a mean of 1 (a trial at the median weighs 0). No rating of a
held-out participant is read; predictions are unchanged in form (model/combined.py).
`--jepa` adds the fifth model of model/combined.py (see add_jepa). `--no-eyes` removes the eye data
from every model that read it (see drop_eyes).
`--jepa-lag N` replaces the jepa members by members that read the body N s after the brain (see lag_jepa;
6 s delivered on 27 November). `--fusion-c` chooses the C of every fusion regression by an inner
cross-validation (see tune_fusion_c; delivered on 27 November).
"""
import argparse
import datetime
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
import confirm  # noqa: E402
import decode  # noqa: E402
from align import DEVICE, load_session  # noqa: E402
from model import combined  # noqa: E402
from model import fusion as delivered  # noqa: E402
from model.train_fusion import MEASURES  # noqa: E402
from fusion import all_windows  # noqa: E402
from inputs import MODALITIES  # noqa: E402

HEAD = ("scaler_mean", "scaler_scale", "coef", "intercept")
JEPA_EPOCHS = 160
JEPA_SEEDS = (1, 2, 3, 4, 5)


def split(model: dict, group: str) -> list[tuple[dict, dict]]:
    """The (encoder, regression) pairs of a group of the loaded model, as combined.save takes them."""
    return [({k: v for k, v in m.items() if k not in HEAD}, {k: m[k] for k in HEAD})
            for m in model.get(group, {}).get("members", [])]


def weights_of(rating: np.ndarray, who: np.ndarray) -> np.ndarray:
    """|rating - median of the participant|, scaled to a mean of 1 (ones if all are 0)."""
    w = np.zeros(len(rating))
    for p in pd.unique(who):
        m = who == p
        w[m] = np.abs(rating[m] - np.median(rating[m]))
    return w / w.mean() if w.mean() > 0 else np.ones(len(rating))


C_GRID = (0.1, 0.3, 1.0, 3.0, 10.0)     # analysis/experiments/fusion_c.py MULTIPLIERS
C_INNER = 3


def head(x: np.ndarray, y: np.ndarray, w: np.ndarray, c: float = 1.0) -> dict:
    scaler = StandardScaler().fit(x)
    lr = LogisticRegression(C=c, max_iter=1000, class_weight="balanced").fit(scaler.transform(x), y, sample_weight=w)
    return {"scaler_mean": scaler.mean_, "scaler_scale": scaler.scale_, "coef": lr.coef_[0],
            "intercept": float(lr.intercept_[0])}


def choose_c(x: np.ndarray, y: np.ndarray, rating: np.ndarray, who: np.ndarray, seed: int = 0) -> float:
    """The C of C_GRID with the best balanced accuracy over C_INNER folds of whole participants, the weights
    recomputed on each inner training part; 1 on a tie (analysis/experiments/fusion_c.py, head `weighted`)."""
    people = np.unique(who)
    group = dict(zip(people, np.random.default_rng(seed).permutation(len(people)) % C_INNER))
    g = np.array([group[p] for p in who])
    acc = {}
    for c in C_GRID:
        hit = np.zeros(len(y), bool)
        for k in range(C_INNER):
            tr, te = g != k, g == k
            h = head(x[tr], y[tr], weights_of(rating[tr], who[tr]), c)
            z = (x[te] - h["scaler_mean"]) / h["scaler_scale"] @ h["coef"] + h["intercept"]
            hit[te] = (z > 0) == (y[te] == 1)
        acc[c] = 0.5 * (hit[y == 1].mean() + hit[y == 0].mean())
    return 1.0 if acc[1.0] == max(acc.values()) else max(acc, key=acc.get)


def refit_member(member: dict, trials: pd.DataFrame, win: dict, usable: np.ndarray,
                 moved: list[dict] | None = None, tune_c: bool = False) -> tuple[dict, dict]:
    """The encoder of a member unchanged, its regression refitted on the weighted rated trials; with `moved`,
    on the peak-end summary of the trial's window and of these (model/fusion.peak_end)."""
    enc = {k: v for k, v in member.items() if k not in HEAD}
    own = {m: win[m][usable] for m in MODALITIES}
    e = pd.DataFrame(delivered.embed(enc, own) if moved is None else
                     delivered.peak_end(enc, [own, *[{m: v[m][usable] for m in MODALITIES} for v in moved]]))
    e["participant_id"] = trials.participant_id.to_numpy()[usable]
    cols = [c for c in e if c != "participant_id"]
    rated = (trials.y.notna() & trials.arousal.notna()).to_numpy()[usable]
    x = decode.centre(e, cols)[cols].to_numpy(float)[rated]
    y = trials.y.to_numpy(float)[usable][rated]
    rating, who = trials.arousal.to_numpy(float)[usable][rated], e.participant_id.to_numpy()[rated]
    w = weights_of(rating, who)
    if not tune_c:
        return enc, head(x, y, w)
    c = choose_c(x, y, rating, who)
    return enc, {**head(x, y, w, c), "c": c}


def measures_data(trials: pd.DataFrame, features: Sequence[str]) -> tuple[pd.DataFrame, np.ndarray]:
    data = decode.centre(trials.dropna(subset=[*features, "y", "arousal"]).reset_index(drop=True), list(features))
    return data, weights_of(data.arousal.to_numpy(float), data.participant_id.to_numpy())


def refit_place(a) -> None:
    """Add `place` to the measures of `logistic` and `boosting` of the delivered (weighted) model; the
    members are kept. Decision of 21 November 2026 by the author, without a rule asking for it:
    analysis/representation/stack.py --position gave +0.002 [-0.004 ; +0.007] (seeds 1 to 5) and +0.005 [-0.001 ;
    +0.011] (seeds 6 to 10)."""
    model = combined.load(Path(a.model), Path(a.boosting))
    meta = model["meta"]
    assert "trial_weights" in meta and combined.PLACE not in meta["blend"]["features"], "not the weighted model"
    trials, _ = decode.prepare(a.sessions, a.split, a.participants)
    folder = Path(a.sessions) / "sessions"
    ecg_ok = confirm.session_ecg_ok(folder)
    sessions = [load_session(folder, stem, tr) for stem, tr in trials.groupby("session") if ecg_ok.get(stem, False)]
    trials, _, _ = all_windows(trials, [s for s in sessions if s is not None])
    trials[combined.PLACE] = combined.place(trials.onset.to_numpy(float), trials.session.to_numpy())
    features = [*meta["blend"]["features"], combined.PLACE]
    data, w = measures_data(trials, features)
    blend = {**meta["blend"], "features": features,
             **{k: (v.tolist() if hasattr(v, "tolist") else v)
                for k, v in head(data[features].to_numpy(float), data.y.to_numpy(float), w).items()}}
    boosting = decode._model("boosting").fit(data[features].to_numpy(float), data.y.to_numpy(float), sample_weight=w)
    meta = {**meta, "blend": blend, "date": datetime.date.today().isoformat(), "code_version": confirm.code_version(),
            "place": {"input": "rank of the onset in the session / (number of trials - 1), centred within the participant",
                      "decision": "delivered on 21 November 2026 by the author, without a rule asking for it",
                      "test": "analysis/representation/stack.py --position: +0.002 [-0.004 ; +0.007] (seeds 1-5), "
                              "+0.005 [-0.001 ; +0.011] (seeds 6-10)"}}
    combined.save(split(model, "fusion"), split(model, "body"), boosting, meta, Path(a.model), Path(a.boosting),
                  split(model, "jepa"))
    print(f"wrote {a.model} and {a.boosting} with {combined.PLACE}")


EMG = ("emg_frontal_video", "emg_central_video", "emg_posterior_video")


def refit_emg(a) -> None:
    """Add the muscle seen in the EEG (EMG) to the measures of `logistic` and `boosting` of the delivered
    model; the members are kept. Decision of 28 November 2026 by the author, without a rule asking for it:
    test 54 (mean log10 power 30-45 Hz during the video, three regions, extraction/aperiodic.emg_proxy)
    gave +0.001 [-0.003 ; +0.005] (seeds 1 to 5) and +0.003 [-0.001 ; +0.008] (seeds 6 to 10)."""
    model = combined.load(Path(a.model), Path(a.boosting))
    meta = model["meta"]
    assert combined.PLACE in meta["blend"]["features"] and not set(EMG) & set(meta["blend"]["features"]), \
        "not the delivered model, or the EMG is already in"
    trials, _ = decode.prepare(a.sessions, a.split, a.participants)
    folder = Path(a.sessions) / "sessions"
    ecg_ok = confirm.session_ecg_ok(folder)
    sessions = [load_session(folder, stem, tr) for stem, tr in trials.groupby("session") if ecg_ok.get(stem, False)]
    trials, _, _ = all_windows(trials, [s for s in sessions if s is not None])
    trials[combined.PLACE] = combined.place(trials.onset.to_numpy(float), trials.session.to_numpy())
    features = [*meta["blend"]["features"], *EMG]
    data, w = measures_data(trials, features)
    blend = {**meta["blend"], "features": features,
             **{k: (v.tolist() if hasattr(v, "tolist") else v)
                for k, v in head(data[features].to_numpy(float), data.y.to_numpy(float), w).items()}}
    boosting = decode._model("boosting").fit(data[features].to_numpy(float), data.y.to_numpy(float), sample_weight=w)
    meta = {**meta, "blend": blend, "date": datetime.date.today().isoformat(), "code_version": confirm.code_version(),
            "emg": {"input": "mean log10 EEG power 30-45 Hz during the video, frontal, central and posterior regions, "
                             "centred within the participant",
                    "decision": "delivered on 28 November 2026 by the author, without a rule asking for it",
                    "test": "test 54 (analysis/experiments/emg_member.py): +0.001 [-0.003 ; +0.005] (seeds 1-5), "
                            "+0.003 [-0.001 ; +0.008] (seeds 6-10)"}}
    combined.save(split(model, "fusion"), split(model, "body"), boosting, meta, Path(a.model), Path(a.boosting),
                  split(model, "jepa"))
    print(f"wrote {a.model} and {a.boosting} with {', '.join(EMG)} ({len(data)} trials)")


def moved_windows(trials: pd.DataFrame, sessions: list[dict], win: dict, body_of=None) -> list[dict]:
    """The windows of the trials moved by fusion.PEAK_END_SHIFTS, an unusable one replaced by the trial's own
    (`win`); with `body_of` (body_encoders.trial_body), the body windows of the moved trials too."""
    out = []
    for d in delivered.PEAK_END_SHIFTS:
        moved = trials.assign(onset=trials.onset + d)
        _, w, ok = all_windows(moved, sessions)
        if body_of is not None:
            w = {**w, **body_of(moved, sessions, w)[0]}
        out.append({m: np.where(ok.reshape(-1, *[1] * (v.ndim - 1)), w[m], v) for m, v in win.items()})
    return out


def refit_peak_end(a) -> None:
    """Refit the regression of every fusion and body member on the peak-end summary of the trial's window
    and of the windows moved by +2 and +4 s, with the trial weights; encoders, `logistic` and `boosting`
    kept. Decision of 22 November 2026 by the author, without a rule asking for it: thirty-fifth test of
    analysis/representation/stack.py, +0.002 [-0.005 ; +0.008] (seeds 1 to 5) and +0.002 [-0.005 ; +0.010] (6 to 10)."""
    import body_encoders
    import heart_encoder
    model = combined.load(Path(a.model), Path(a.boosting))
    meta = model["meta"]
    assert "trial_weights" in meta and "peak_end" not in meta, "not the weighted model, or already peak-end"
    folder = Path(a.sessions) / "sessions"
    trials, _ = decode.prepare(a.sessions, a.split, a.participants)
    ecg_ok = confirm.session_ecg_ok(folder)
    sessions = [load_session(folder, stem, tr) for stem, tr in trials.groupby("session") if ecg_ok.get(stem, False)]
    sessions = [s for s in sessions if s is not None]
    trials, win, usable = all_windows(trials, sessions)
    print(f"{len(sessions)} sessions", flush=True)
    fusion_members = [refit_member(m, trials, win, usable, moved_windows(trials, sessions, win))
                      for m in model["fusion"]["members"]]
    print("fusion refitted", flush=True)
    heart_encoder.attach(sessions, a.heart_encoder)
    body_encoders.attach(sessions, body_encoders.embedder(body_encoders.load_model(a.body_encoder, DEVICE), DEVICE))
    body, _ = body_encoders.trial_body(trials, sessions, win)
    body_win = {**win, **body}
    body_moved = moved_windows(trials, sessions, body_win, body_encoders.trial_body)
    body_members = [refit_member(m, trials, body_win, usable, body_moved) for m in model["body"]["members"]]
    print("body refitted", flush=True)
    meta = {**meta, "date": datetime.date.today().isoformat(), "code_version": confirm.code_version(),
            "peak_end": {"input": "mean of the maximum of the embeddings of the windows moved by 0, +2, +4 s "
                                  "and of the +4 s one, for every fusion and body member",
                         "shifts_s": list(delivered.PEAK_END_SHIFTS),
                         "decision": "delivered on 22 November 2026 by the author, without a rule asking for it",
                         "test": "analysis/representation/stack.py, thirty-fifth test: +0.002 [-0.005 ; +0.008] (seeds 1-5), "
                                 "+0.002 [-0.005 ; +0.010] (seeds 6-10)"}}
    combined.save(fusion_members, body_members, model["boosting"], meta, Path(a.model), Path(a.boosting),
                  split(model, "jepa"))
    print(f"wrote {a.model} and {a.boosting} with the peak-end summary")


def add_jepa(a) -> None:
    """Add the fifth model `jepa` (model/combined.py) to the delivered model; the ten members, `logistic`
    and `boosting` kept. Five members (JEPA_SEEDS): encoders trained by analysis/representation/jepa.py for JEPA_EPOCHS
    epochs on the windows taken every 5 s through the recordings of the training and exploration
    participants (no rating read), as those of `fusion` (model/train_combined.py), then the weighted
    two-class regression on the trial's own window (refit_member). Decision of 24 November 2026 by the
    author, without a rule asking for it: forty-third test of analysis/representation/stack.py, +0.001 [-0.004 ; +0.006]
    (seeds 1 to 5) and +0.000 [-0.005 ; +0.006] (seeds 6 to 10)."""
    import torch
    import jepa
    from pretrain import dense_windows, load_extra
    model = combined.load(Path(a.model), Path(a.boosting))
    meta = model["meta"]
    assert "peak_end" in meta and "jepa" not in meta, "not the delivered peak-end model, or already with jepa"
    folder = Path(a.sessions) / "sessions"
    trials, _ = decode.prepare(a.sessions, a.split, a.participants)
    ecg_ok = confirm.session_ecg_ok(folder)
    sessions = [load_session(folder, stem, tr) for stem, tr in trials.groupby("session") if ecg_ok.get(stem, False)]
    sessions = [s for s in sessions if s is not None]
    trials, win, usable = all_windows(trials, sessions)
    allowed = set(json.loads(Path(a.split).read_text())["exploration"])
    extra = [s for s in load_extra(Path(a.extra) / "sessions") if s["pid"] in allowed]
    assert not {s["pid"] for s in extra} & set(trials.participant_id), "an exploration participant is trained on"
    print(f"{len(sessions)} sessions, {len(extra)} extra sessions", flush=True)
    align = [dense_windows(s) for s in [*sessions, *extra]]
    members = []
    for k in JEPA_SEEDS:
        torch.manual_seed(k)
        enc = jepa.train_jepa(align, JEPA_EPOCHS, np.random.default_rng(k))
        weights = {f"{m}.{n}": v.numpy() for m, e in enc.items() for n, v in e.state_dict().items()}
        members.append(refit_member({**weights, **{h: None for h in HEAD}}, trials, win, usable))
        print(f"jepa member {k} done, spread {jepa.COLLAPSE[-1]}", flush=True)
    assert not jepa.collapsed(jepa.COLLAPSE[-len(JEPA_SEEDS):]), "a jepa member collapsed"
    lg = members[0][1]
    meta = {**meta, "date": datetime.date.today().isoformat(), "code_version": confirm.code_version(),
            "models": [*meta["models"], "jepa"],
            "jepa": {"input": "embeddings of the trial's own window by encoders trained by the joint-embedding "
                              "predictive objective of analysis/representation/jepa.py (EMA targets 0.99 -> 1, predictor, 2 - 2 cos)",
                     "epochs": JEPA_EPOCHS, "member_seeds": list(JEPA_SEEDS),
                     "spread": jepa.COLLAPSE[-len(JEPA_SEEDS):], "collapse_level": jepa.COLLAPSE_LEVEL,
                     "decision": "delivered on 24 November 2026 by the author, without a rule asking for it",
                     "test": "analysis/representation/stack.py, forty-third test: +0.001 [-0.004 ; +0.006] (seeds 1-5), "
                             "+0.000 [-0.005 ; +0.006] (seeds 6-10)"}}
    combined.save(split(model, "fusion"), split(model, "body"), model["boosting"], meta, Path(a.model),
                  Path(a.boosting), members)
    print(f"wrote {a.model} and {a.boosting} with jepa")


def lag_jepa(a) -> None:
    """Replace the five `jepa` members of the delivered model by members whose JEPA reads the heart, the
    breathing and the skin `a.jepa_lag` s after the brain (inputs.lagged), in the training windows, in the
    refit and at prediction (model/combined.predict, `jepa_win`); everything else kept. Forty-seventh test
    (analysis/experiments/jepa_lag_long.py): delivered only if the author decides it after seeds 6 to 10."""
    import torch
    import jepa
    from inputs import lagged, lagged_windows
    from pretrain import dense_windows, load_extra
    model = combined.load(Path(a.model), Path(a.boosting))
    meta = model["meta"]
    assert "jepa" in meta and not meta["jepa"].get("lag_s"), "not the delivered five-model file, or already lagged"
    folder = Path(a.sessions) / "sessions"
    trials, _ = decode.prepare(a.sessions, a.split, a.participants)
    ecg_ok = confirm.session_ecg_ok(folder)
    sessions = [load_session(folder, stem, tr) for stem, tr in trials.groupby("session") if ecg_ok.get(stem, False)]
    sessions = [s for s in sessions if s is not None]
    trials, win, usable = all_windows(trials, sessions)
    by_session = {s["session"]: s for s in sessions}
    for name, tr in trials.groupby("session", sort=False):
        w, _ = lagged_windows(by_session[name], tr.onset.to_numpy(float), a.jepa_lag)
        for m in win:
            win[m][tr.index.to_numpy()] = w[m]
    allowed = set(json.loads(Path(a.split).read_text())["exploration"])
    extra = [s for s in load_extra(Path(a.extra) / "sessions") if s["pid"] in allowed]
    assert not {s["pid"] for s in extra} & set(trials.participant_id), "an exploration participant is trained on"
    align = [dense_windows(lagged(s, a.jepa_lag)) for s in [*sessions, *extra]]
    members = []
    for k in JEPA_SEEDS:
        torch.manual_seed(k)
        enc = jepa.train_jepa(align, JEPA_EPOCHS, np.random.default_rng(k))
        weights = {f"{m}.{n}": v.numpy() for m, e in enc.items() for n, v in e.state_dict().items()}
        members.append(refit_member({**weights, **{h: None for h in HEAD}}, trials, win, usable))
        print(f"lagged jepa member {k} done, spread {jepa.COLLAPSE[-1]}", flush=True)
    assert not jepa.collapsed(jepa.COLLAPSE[-len(JEPA_SEEDS):]), "a jepa member collapsed"
    meta = {**meta, "date": datetime.date.today().isoformat(), "code_version": confirm.code_version(),
            "jepa": {**meta["jepa"], "lag_s": a.jepa_lag, "spread": jepa.COLLAPSE[-len(JEPA_SEEDS):],
                     "input": f"embeddings of the trial's window, the body read {a.jepa_lag} s after the brain "
                              "(inputs.lagged_windows), by encoders trained by analysis/representation/jepa.py on lagged windows",
                     "test": "analysis/experiments/jepa_lag_long.py, forty-seventh test"}}
    combined.save(split(model, "fusion"), split(model, "body"), model["boosting"], meta, Path(a.model),
                  Path(a.boosting), members)
    print(f"wrote {a.model} and {a.boosting} with the jepa lagged by {a.jepa_lag} s")


def tune_fusion_c(a) -> None:
    """Refit the regression of every fusion member on its peak-end summary as before, with its C chosen by
    choose_c on the training participants; encoders and every other model kept. Fifty-first test
    (analysis/experiments/fusion_c.py --head weighted): +0.0017 [-0.0001 ; +0.0037] on seeds 1 to 5, -0.0006 [-0.0026 ;
    +0.0012] on seeds 6 to 10; delivered on 27 November 2026 by the author, without a rule asking for it."""
    model = combined.load(Path(a.model), Path(a.boosting))
    meta = model["meta"]
    assert "peak_end" in meta and "fusion_c" not in meta, "not the peak-end model, or C already chosen"
    folder = Path(a.sessions) / "sessions"
    trials, _ = decode.prepare(a.sessions, a.split, a.participants)
    ecg_ok = confirm.session_ecg_ok(folder)
    sessions = [load_session(folder, stem, tr) for stem, tr in trials.groupby("session") if ecg_ok.get(stem, False)]
    sessions = [s for s in sessions if s is not None]
    trials, win, usable = all_windows(trials, sessions)
    moved = moved_windows(trials, sessions, win)
    members, chosen = [], []
    for m in model["fusion"]["members"]:
        enc, h = refit_member(m, trials, win, usable, moved, tune_c=True)
        chosen.append(h.pop("c"))
        members.append((enc, h))
        print(f"fusion member refitted, C = {chosen[-1]}", flush=True)
    meta = {**meta, "date": datetime.date.today().isoformat(), "code_version": confirm.code_version(),
            "fusion_c": {"grid": list(C_GRID), "inner_folds": C_INNER, "chosen": chosen,
                         "decision": "delivered on 27 November 2026 by the author, without a rule asking for it",
                         "test": "analysis/experiments/fusion_c.py --head weighted: +0.0017 [-0.0001 ; +0.0037] (seeds 1-5), "
                                 "-0.0006 [-0.0026 ; +0.0012] (seeds 6-10)"}}
    combined.save(members, split(model, "body"), model["boosting"], meta, Path(a.model), Path(a.boosting),
                  split(model, "jepa"))
    print(f"wrote {a.model} and {a.boosting} with the C of the fusion chosen")


def drop_eyes(a) -> None:
    """Refit `logistic` and `boosting` of the combined model, and the regression on the measures (`blend`) of
    the fallback model/fusion_model.npz, without the eye data (decode.EYE_DATA: pupil, blinks, saccades,
    gaze dispersion). Since 25 November 2026 the organisers ask not to use it: it is aligned neither with the
    other signals nor with the video timestamps. The encoders and the regressions on the embeddings never
    read it and are kept. The combined model keeps `place` and the trial weights; the fallback keeps its
    unweighted regression (model/model.fit). `a.results`: the two result files of analysis/representation/stack.py
    --position --jepa run with the eye-free measures, recorded as the expected performance."""
    model = combined.load(Path(a.model), Path(a.boosting))
    meta = model["meta"]
    assert "no_eye_data" not in meta and "jepa" in meta, "not the delivered five-model file, or already without eyes"
    trials, _ = decode.prepare(a.sessions, a.split, a.participants)
    folder = Path(a.sessions) / "sessions"
    ecg_ok = confirm.session_ecg_ok(folder)
    sessions = [load_session(folder, stem, tr) for stem, tr in trials.groupby("session") if ecg_ok.get(stem, False)]
    trials, _, _ = all_windows(trials, [s for s in sessions if s is not None])
    trials[combined.PLACE] = combined.place(trials.onset.to_numpy(float), trials.session.to_numpy())
    features = [f for f in meta["blend"]["features"] if f not in decode.EYE_DATA]
    assert set(meta["blend"]["features"]) - set(features) <= set(decode.EYE_DATA) and combined.PLACE in features
    data, w = measures_data(trials, features)
    blend = {**meta["blend"], "features": features,
             **{k: (v.tolist() if hasattr(v, "tolist") else v)
                for k, v in head(data[features].to_numpy(float), data.y.to_numpy(float), w).items()}}
    boosting = decode._model("boosting").fit(data[features].to_numpy(float), data.y.to_numpy(float), sample_weight=w)
    results = [json.loads(Path(f).read_text(encoding="utf-8")) for f in a.results]
    scores = [{k: r["jepa_models"][k] for k in ("position", "jepa")} for r in results]
    note = ("gaze and pupil are aligned neither with the other signals nor with the video timestamps "
            "(announcement of the organisers, 25 November 2026)")
    meta = {**meta, "blend": blend, "date": datetime.date.today().isoformat(), "code_version": confirm.code_version(),
            "no_eye_data": {"removed": [f for f in decode.EYE_DATA if f in meta["blend"]["features"]], "why": note,
                            "cross_validated_without_eyes": {"seeds 1-5": scores[0], "seeds 6-10": scores[1],
                                                             "sources": [Path(f).name for f in a.results]}}}
    combined.save(split(model, "fusion"), split(model, "body"), boosting, meta, Path(a.model), Path(a.boosting),
                  split(model, "jepa"))
    print(f"wrote {a.model} and {a.boosting} without eye data ({len(features)} measures)")
    fallback = Path(a.model).with_name(delivered.MODEL_FILE.name)
    with np.load(fallback, allow_pickle=False) as f:
        arrays = {k: f[k] for k in f.files}
    fmeta = json.loads(str(arrays.pop("meta")))
    if fmeta.get("blend"):
        old = fmeta["blend"]["features"]
        fmeta["blend"] = two_signals_fit(trials, [f for f in old if f not in decode.EYE_DATA])
        fmeta["no_eye_data"] = {"removed": [f for f in decode.EYE_DATA if f in old], "why": note,
                                "date": datetime.date.today().isoformat()}
        np.savez_compressed(fallback, meta=np.array(json.dumps(fmeta, ensure_ascii=False)), **arrays)
        print(f"wrote {fallback} without eye data")


def two_signals_fit(trials: pd.DataFrame, features: Sequence[str]) -> dict:
    from model import model as two_signals
    return two_signals.fit(trials, features)


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--sessions", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--heart-encoder", required=True)
    p.add_argument("--body-encoder", required=True)
    p.add_argument("--model", default=str(combined.MODEL_FILE))
    p.add_argument("--boosting", default=str(combined.BOOSTING_FILE))
    p.add_argument("--participants", default=str(ROOT / "data" / "participants_train.csv"))
    p.add_argument("--place", action="store_true", help="only add the place in the session (see refit_place)")
    p.add_argument("--peak-end", action="store_true", help="only refit the members on the peak-end summary")
    p.add_argument("--jepa", action="store_true", help="only add the fifth model jepa (see add_jepa)")
    p.add_argument("--extra", help="with --jepa or --jepa-lag: the exploration sessions, as model/train_combined.py")
    p.add_argument("--jepa-lag", type=int, help="only replace the jepa members by lagged ones (see lag_jepa)")
    p.add_argument("--no-eyes", nargs=2, dest="results", metavar="RESULT",
                   help="remove the eye data (see drop_eyes): the two result files of stack.py without eyes")
    p.add_argument("--fusion-c", action="store_true", help="only choose the C of the fusion regressions (see tune_fusion_c)")
    p.add_argument("--emg", action="store_true", help="only add the muscle seen in the EEG to the measures (see refit_emg)")
    a = p.parse_args(argv)
    if a.emg:
        return refit_emg(a)
    if a.fusion_c:
        return tune_fusion_c(a)
    if a.results:
        return drop_eyes(a)
    if a.jepa:
        assert a.extra, "--jepa needs --extra"
        return add_jepa(a)
    if a.jepa_lag:
        return lag_jepa(a)
    if a.peak_end:
        return refit_peak_end(a)
    if a.place:
        return refit_place(a)
    import body_encoders
    import heart_encoder
    model = combined.load(Path(a.model), Path(a.boosting))
    meta = model["meta"]
    assert "trial_weights" not in meta, "the delivered model is already reweighted"
    folder = Path(a.sessions) / "sessions"
    trials, _ = decode.prepare(a.sessions, a.split, a.participants)
    ecg_ok = confirm.session_ecg_ok(folder)
    sessions = [load_session(folder, stem, tr) for stem, tr in trials.groupby("session") if ecg_ok.get(stem, False)]
    sessions = [s for s in sessions if s is not None]
    trials, win, usable = all_windows(trials, sessions)
    print(f"{len(sessions)} sessions", flush=True)

    fusion_members = [refit_member(m, trials, win, usable) for m in model["fusion"]["members"]]
    print("fusion refitted", flush=True)
    heart_encoder.attach(sessions, a.heart_encoder)
    body_encoders.attach(sessions, body_encoders.embedder(body_encoders.load_model(a.body_encoder, DEVICE), DEVICE))
    body, _ = body_encoders.trial_body(trials, sessions, win)
    body_members = [refit_member(m, trials, {**win, **body}, usable) for m in model["body"]["members"]]
    print("body refitted", flush=True)

    features = list(meta["blend"]["features"])
    data, w = measures_data(trials, features)
    blend = {**meta["blend"], **{k: (v.tolist() if hasattr(v, "tolist") else v)
                                 for k, v in head(data[features].to_numpy(float), data.y.to_numpy(float), w).items()}}
    boosting = decode._model("boosting").fit(data[features].to_numpy(float), data.y.to_numpy(float), sample_weight=w)

    meta = {**meta, "blend": blend, "date": datetime.date.today().isoformat(), "code_version": confirm.code_version(),
            "trial_weights": {"rule": "|rating - median of the participant|, mean 1, on every regression and the boosting",
                              "decision": "delivered on 20 November 2026 by the author, without a rule asking for it",
                              "test": "analysis/representation/stack.py --trial-weights: +0.002 [-0.005 ; +0.008] (seeds 1-5), "
                                      "+0.005 [-0.002 ; +0.012] (seeds 6-10)",
                              "encoders": "unchanged, from model/train_combined.py"}}
    meta["expected"] = {**meta["expected"], "note": "that of the combined model; the weights were not shown to beat it"}
    assert MEASURES == features or set(features) <= set(MEASURES)
    combined.save(fusion_members, body_members, boosting, meta, Path(a.model), Path(a.boosting))
    print(f"wrote {a.model} and {a.boosting}")


if __name__ == "__main__":
    main()
