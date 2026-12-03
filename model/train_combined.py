"""Train the delivered combined model (model/combined.py) in one pass. Needs torch and a GPU (several hours).

    python -m model.train_combined --sessions out/confirmation --split analysis/config/split_v1.json
        --extra out/exploration_v2 --heart-encoder out/ecg_emb --heart-weights out/hubert_ecg
        --body-encoder out/mantis --rule out/confirmation/combined.json out/confirmation/combined_new.json

The combined model met its rule on 19 November 2026 (analysis/representation.py stack --session-shift:
combined minus the blend delivered before positive with an interval excluding zero on seeds 1 to 5 AND on
seeds 6 to 10); the script refuses to run unless both result files say so. It applies, on every training
participant of the confirmation set, the recipe as delivered on 28 November:
  fusion   five encoders (seeds 1 to 5) aligned on windows taken every 5 s through the recordings of the
           training and exploration participants (no rating read); the regression reads the peak-end
           summary of the trial's window and of the windows moved by +2 and +4 s, its C chosen by an inner
           cross-validation over C_GRID (27 Nov);
  body     the same, the heart read by HuBERT-ECG (Coppola et al. 2024, CC BY-NC 4.0) and the breathing and
           the skin by Mantis (Feofanov et al. 2025, Apache-2.0), both frozen, negatives from every session
           except the same video; C = 1;
  jepa     five encoders trained by analysis/representation.py (160 epochs) on the same recordings, the
           body read JEPA_LAG s after the brain (24 and 27 Nov); the regression reads the trial's own window;
  flow     five encoders trained by analysis/representation.py with the loss of fusion added (test 60,
           160 epochs), read as `jepa` (30 Nov, the rule of test 60 not met);
  logistic and boosting on the per-trial measures without the eye data (25 Nov), plus `place` (21 Nov) and
           the muscle seen in the EEG (EMG, 28 Nov).
Every regression and the boosting weigh a trial by |rating - median of the participant's ratings|, scaled
to a mean of 1 (20 Nov). Each change after the rule was a decision of the author, no rule met; its test is
in docs/RESULTS.md and in model/MODEL_CARD.md. The model of 28 November was built by these steps applied
one after the other (model/reweight_combined.py, git tag archive-2026-11-29). The weights of the pre-trained
encoders are not in the files; no participant data.
"""
import argparse
import datetime
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))
import hypotheses
import measures
from representation import DEVICE, EPOCHS, load_session  # noqa: E402
from model import combined  # noqa: E402
from model import fusion as delivered  # noqa: E402
from representation import all_windows, train_encoders  # noqa: E402
from representation import MODALITIES  # noqa: E402

MEASURES = measures.DECODE_SETS["all"]
SEEDS = (1, 2, 3, 4, 5)
HEAD = ("scaler_mean", "scaler_scale", "coef", "intercept")
EMG = ("emg_frontal_video", "emg_central_video", "emg_posterior_video")
FEATURES = [*MEASURES, combined.PLACE, *EMG]
JEPA_EPOCHS, JEPA_LAG = 160, 6
C_GRID, C_INNER = (0.1, 0.3, 1.0, 3.0, 10.0), 3


def fit(trials: pd.DataFrame, win: dict, usable: np.ndarray, epochs: int = EPOCHS, seed: int = 0,
        align: list[dict] | None = None, cross_session: bool = False) -> tuple[dict, dict]:
    """Encoder weights (analysis/representation/fusion.train_encoders, no rating read) and the two-class
    regression on the embeddings of the rated trials, centred within each participant.

    `align`: the windows of the alignment, one dict per session; by default the usable trial windows.
    `cross_session`: the negatives come from every session of the batch except the same video (each dict of
    `align` then holds `v`).
    """
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    sess = trials.session.to_numpy()
    data = align if align is not None else [{m: torch.from_numpy(win[m][usable & (sess == s)]) for m in MODALITIES}
                                            for s in pd.unique(sess[usable])]
    enc = train_encoders(data, epochs, np.random.default_rng(seed), **({"cross_session": True} if cross_session else {}))
    weights = {f"{m}.{k}": v.numpy() for m, e in enc.items() for k, v in e.state_dict().items()}
    e = pd.DataFrame(delivered.embed(weights, {m: win[m][usable] for m in MODALITIES}))
    e["participant_id"] = trials.participant_id.to_numpy()[usable]
    cols = [c for c in e if c != "participant_id"]
    rated = trials.y.notna().to_numpy()[usable]
    x, y = measures.centre(e, cols)[cols].to_numpy(float)[rated], trials.y.to_numpy(float)[usable][rated]
    scaler = StandardScaler().fit(x)
    lr = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced").fit(scaler.transform(x), y)
    return weights, {"scaler_mean": scaler.mean_, "scaler_scale": scaler.scale_, "coef": lr.coef_[0],
                     "intercept": float(lr.intercept_[0]), "n_trials": int(rated.sum()),
                     "n_participants": int(e.participant_id[rated].nunique()), "n_alignment_sessions": len(data)}


def weights_of(rating: np.ndarray, who: np.ndarray) -> np.ndarray:
    """|rating - median of the participant|, scaled to a mean of 1 (ones if all are 0)."""
    w = np.zeros(len(rating))
    for p in pd.unique(who):
        m = who == p
        w[m] = np.abs(rating[m] - np.median(rating[m]))
    return w / w.mean() if w.mean() > 0 else np.ones(len(rating))


def head(x: np.ndarray, y: np.ndarray, w: np.ndarray, c: float = 1.0) -> dict:
    scaler = StandardScaler().fit(x)
    lr = LogisticRegression(C=c, max_iter=1000, class_weight="balanced").fit(scaler.transform(x), y, sample_weight=w)
    return {"scaler_mean": scaler.mean_, "scaler_scale": scaler.scale_, "coef": lr.coef_[0],
            "intercept": float(lr.intercept_[0])}


def choose_c(x: np.ndarray, y: np.ndarray, rating: np.ndarray, who: np.ndarray, seed: int = 0) -> float:
    """The C of C_GRID with the best balanced accuracy over C_INNER folds of whole participants, the weights
    recomputed on each inner training part; 1 on a tie."""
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
    """The encoder of a member unchanged, its regression fitted on the weighted rated trials; with `moved`,
    on the peak-end summary of the trial's window and of these (model/fusion.peak_end)."""
    enc = {k: v for k, v in member.items() if k not in HEAD}
    own = {m: win[m][usable] for m in MODALITIES}
    e = pd.DataFrame(delivered.embed(enc, own) if moved is None else
                     delivered.peak_end(enc, [own, *[{m: v[m][usable] for m in MODALITIES} for v in moved]]))
    e["participant_id"] = trials.participant_id.to_numpy()[usable]
    cols = [c for c in e if c != "participant_id"]
    rated = (trials.y.notna() & trials.arousal.notna()).to_numpy()[usable]
    x = measures.centre(e, cols)[cols].to_numpy(float)[rated]
    y = trials.y.to_numpy(float)[usable][rated]
    rating, who = trials.arousal.to_numpy(float)[usable][rated], e.participant_id.to_numpy()[rated]
    w = weights_of(rating, who)
    if not tune_c:
        return enc, head(x, y, w)
    c = choose_c(x, y, rating, who)
    return enc, {**head(x, y, w, c), "c": c}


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


def jepa_members(trials, sessions, extra, win, usable, kind: str = "jepa") -> tuple[list, list]:
    """Five JEPA members (`kind="flow"`: flow members, analysis/representation.py with the loss of
    fusion added, test 60) reading the body JEPA_LAG s after the brain, in training and in their regression;
    the regression reads the peak-end summary of the trial's window and of the windows moved by
    PEAK_END_SHIFTS."""
    import torch
    import representation as rep
    from representation import dense_windows, lagged, lagged_windows
    collapse = rep.COLLAPSE if kind == "jepa" else rep.FLOW_COLLAPSE      # spreads of the encoders trained
    collapsed = rep.collapsed if kind == "jepa" else rep.collapsed_flow
    win = {m: v.copy() for m, v in win.items()}
    by_session = {s["session"]: s for s in sessions}
    for name, tr in trials.groupby("session", sort=False):
        w, _ = lagged_windows(by_session[name], tr.onset.to_numpy(float), JEPA_LAG)
        for m in win:
            win[m][tr.index.to_numpy()] = w[m]
    align = [dense_windows(lagged(s, JEPA_LAG)) for s in [*sessions, *extra]]
    trained = []
    for k in SEEDS:
        torch.manual_seed(k)
        rng = np.random.default_rng(k)
        if kind == "jepa":
            enc = rep.train_jepa(align, JEPA_EPOCHS, rng)
        else:
            enc = rep.train_flow(align, JEPA_EPOCHS, rng, contrast=True)
        weights = {f"{m}.{n}": v.numpy() for m, e in enc.items() for n, v in e.state_dict().items()}
        trained.append(weights)
        print(f"{kind} encoder {k} done, spread {collapse[-1]}", flush=True)
    del align                                 # the moved windows below do not fit in memory beside it
    moved = [{m: v.copy() for m, v in win.items()} for _ in delivered.PEAK_END_SHIFTS]
    for name, tr in trials.groupby("session", sort=False):
        rows = tr.index.to_numpy()
        for d, mv in zip(delivered.PEAK_END_SHIFTS, moved):     # an unusable moved window: the trial's own
            w, ok = lagged_windows(by_session[name], tr.onset.to_numpy(float) + d, JEPA_LAG)
            for m in mv:
                mv[m][rows] = np.where(ok.reshape(-1, *[1] * (w[m].ndim - 1)), w[m], win[m][rows])
    members = [refit_member(weights, trials, win, usable, moved) for weights in trained]
    spread = collapse[-len(SEEDS):]
    assert not collapsed(spread), f"a {kind} member collapsed"
    return members, spread


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--sessions", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--extra", required=True)
    p.add_argument("--heart-encoder", required=True, help="folder of the embeddings of analysis/representation.py heart_encoder")
    p.add_argument("--heart-weights", help="folder of the HuBERT-ECG weights (only recorded in meta)")
    p.add_argument("--body-encoder", required=True, help="folder of the Mantis weights")
    p.add_argument("--rule", nargs=2, required=True, help="the two result files of analysis/representation.py stack --session-shift")
    p.add_argument("--out", default=str(combined.MODEL_FILE))
    p.add_argument("--boosting-out", default=str(combined.BOOSTING_FILE))
    p.add_argument("--participants", default=str(ROOT / "data" / "participants_train.csv"))
    a = p.parse_args(argv)
    rule = [json.loads(Path(f).read_text(encoding="utf-8")) for f in a.rule]
    if not all(r.get("status") == "complete" and r.get("candidate") == "combined" and r["rule"]["passes_on_these_seeds"]
               for r in rule):
        raise SystemExit("the rule of analysis/representation.py stack does not ask for the combined model")
    import representation
    import representation
    from representation import dense_windows, load_extra
    folder = Path(a.sessions) / "sessions"
    trials, _ = measures.prepare(a.sessions, a.split, a.participants)
    ecg_ok = hypotheses.session_ecg_ok(folder)
    sessions = [load_session(folder, stem, tr) for stem, tr in trials.groupby("session") if ecg_ok.get(stem, False)]
    sessions = [s for s in sessions if s is not None]
    trials, win, usable = all_windows(trials, sessions)
    allowed = set(json.loads(Path(a.split).read_text())["exploration"])
    extra = [s for s in load_extra(Path(a.extra) / "sessions") if s["pid"] in allowed]
    assert not {s["pid"] for s in extra} & set(trials.participant_id), "an exploration participant is trained on"
    print(f"{len(sessions)} sessions, {len(extra)} extra sessions", flush=True)

    align = [dense_windows(s) for s in [*sessions, *extra]]
    encoders, lg = [], None
    for k in SEEDS:
        weights, lg = fit(trials, win, usable, seed=k, align=align)
        encoders.append(weights)
        print(f"fusion encoder {k} done", flush=True)
    del align                                 # the windows below do not fit in memory beside it
    moved = moved_windows(trials, sessions, win)
    fusion_members, chosen = [], []
    for weights in encoders:
        enc, h = refit_member(weights, trials, win, usable, moved, tune_c=True)
        chosen.append(h.pop("c"))
        fusion_members.append((enc, h))
        print(f"fusion member refitted, C = {chosen[-1]}", flush=True)
    del moved, encoders

    jepa, spread = jepa_members(trials, sessions, extra, win, usable)
    flow, flow_spread = jepa_members(trials, sessions, extra, win, usable, "flow")

    representation.attach(sessions, a.heart_encoder), representation.attach(extra, a.heart_encoder)
    embed = representation.embedder(representation.load_model_body_encoders(a.body_encoder, DEVICE), DEVICE)
    representation.attach_body_encoders(sessions, embed), representation.attach_body_encoders(extra, embed)
    body_win = {**win, **representation.trial_body(trials, sessions, win)[0]}
    align = [representation.dense_with(s, videos=True) for s in [*sessions, *extra]]
    encoders = []
    for k in SEEDS:
        encoders.append(fit(trials, body_win, usable, seed=k, align=align, cross_session=True)[0])
        print(f"body encoder {k} done", flush=True)
    del align
    body_moved = moved_windows(trials, sessions, body_win, representation.trial_body)
    body_members = [refit_member(weights, trials, body_win, usable, body_moved) for weights in encoders]
    del body_moved, encoders

    trials[combined.PLACE] = combined.place(trials.onset.to_numpy(float), trials.session.to_numpy())
    data = measures.centre(trials.dropna(subset=[*FEATURES, "y", "arousal"]).reset_index(drop=True), FEATURES)
    w = weights_of(data.arousal.to_numpy(float), data.participant_id.to_numpy())
    x, y = data[FEATURES].to_numpy(float), data.y.to_numpy(float)
    blend = {"features": FEATURES, **{k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in head(x, y, w).items()},
             "n_trials": len(data), "n_participants": int(data.participant_id.nunique())}
    boosting = measures._model("boosting").fit(x, y, sample_weight=w)

    r = rule[0]
    by_author = "by the author, without a rule asking for it; test in docs/RESULTS.md"
    meta = {"model": "combined", "date": datetime.date.today().isoformat(), "code_version": hypotheses.code_version(),
            "decision": "the combined model delivered on 19 November 2026 by the rule of analysis/representation.py stack (--session-shift); the later changes, up to the sixth model flow (30 Nov) and the peak-end summary in jepa and flow (1 Dec), by the author's decision, no rule met",
            "member_seeds": list(SEEDS), "uses_video": False,
            "target": "video rated above the participant's own median arousal",
            "models": ["fusion", "body", "logistic", "boosting", "jepa", "flow"], "then": "shift by the median of the session",
            "expected": {"balanced_accuracy": r["models"]["combined"]["balanced_accuracy"],
                         "ci": r["models"]["combined"]["ci"], "scheme": "participants", "seeds": "1 to 5",
                         "source": Path(a.rule[0]).name,
                         "minus_reference": [x["combined_minus_reference"] for x in rule],
                         "delivered_now": {"balanced_accuracy": 0.5710, "ci": [0.5605, 0.5814], "seeds": "1 to 5", "source": "analysis/readout.py postprocess_score (out/confirmation/postprocess_score.json)"},
                         "note": "balanced_accuracy: that of the combined model, delivered by its rule; delivered_now: the model delivered now, whose later changes were not shown to beat it"},
            "encoders": {"heart": "HuBERT-ECG base, Edoardo-BS/hubert-ecg-base (CC BY-NC 4.0), Coppola et al. 2024, "
                                  "doi:10.1101/2024.11.14.24317328",
                         "general": "Mantis-8M, paris-noah/Mantis-8M (Apache-2.0), Feofanov et al. 2025, "
                                    "arXiv:2502.15637",
                         "frozen": True, "in_the_file": False},
            "blend": blend,
            "trained_on": {"subset": "confirmation", "n_participants": lg["n_participants"], "n_trials": lg["n_trials"],
                           "n_alignment_sessions": lg["n_alignment_sessions"]},
            "fallback": "the mean of the models a trial has; without the pre-trained encoders, no `body`; 0.5 without any",
            "trial_weights": {"rule": "|rating - median of the participant|, mean 1, on every regression and the "
                                      "boosting", "decision": f"20 November 2026, {by_author}"},
            "place": {"input": "rank of the onset in the session / (number of trials - 1), centred within the "
                               "participant", "decision": f"21 November 2026, {by_author}"},
            "peak_end": {"input": "mean of the maximum of the embeddings of the windows moved by 0, +2, +4 s and of "
                                  "the +4 s one, for every fusion and body member",
                         "shifts_s": list(delivered.PEAK_END_SHIFTS), "decision": f"22 November 2026, {by_author}"},
            "jepa": {"input": f"embeddings of the trial's window, the body read {JEPA_LAG} s after the brain "
                              "(inputs.lagged_windows), by encoders trained by analysis/representation.py",
                     "epochs": JEPA_EPOCHS, "member_seeds": list(SEEDS), "lag_s": JEPA_LAG, "spread": spread, "peak_end": True,
                     "decision": f"24 and 27 November 2026, {by_author}"},
            "flow": {"input": "as `jepa`, by encoders trained by analysis/representation.py with the loss of "
                              "fusion added (--flow-contrast)", "epochs": JEPA_EPOCHS, "member_seeds": list(SEEDS),
                     "lag_s": JEPA_LAG, "spread": flow_spread, "peak_end": True,
                     "decision": f"30 November 2026, {by_author}; test 60 did not meet its rule on seeds 1 to 5"},
            "no_eye_data": {"why": "gaze and pupil are aligned neither with the other signals nor with the video "
                                   "timestamps (announcement of the organisers, 25 November 2026)"},
            "fusion_c": {"grid": list(C_GRID), "inner_folds": C_INNER, "chosen": chosen,
                         "decision": f"27 November 2026, {by_author}"},
            "emg": {"input": "mean log10 EEG power 30-45 Hz during the video, frontal, central and posterior "
                             "regions, centred within the participant", "decision": f"28 November 2026, {by_author}"}}
    combined.save(fusion_members, body_members, boosting, meta, Path(a.out), Path(a.boosting_out), jepa, flow)
    print(f"wrote {a.out} and {a.boosting_out} ({len(FEATURES)} measures)")


if __name__ == "__main__":
    main()
