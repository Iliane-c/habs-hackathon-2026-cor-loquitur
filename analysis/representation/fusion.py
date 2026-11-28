"""A multimodal model of rated arousal, compared trial by trial with the delivered one. EXPLORATORY.

    python analysis/representation/fusion.py --sessions out/confirmation --split analysis/config/split_v1.json
        --out out/confirmation/fusion.json

Run after the one-shot confirmatory analysis: every number here is exploratory. Nothing is tuned:
the settings are those of analysis/representation/align.py, and the rule below was written before the run.

Target and protocol: those of analysis/measures/decode.py (`personal`): is the video rated above the
participant's own median arousal? Whole participants are left out, in five groups; every score is
computed on participants that no part of the model has seen.

Window: from PRE = 5 s before the onset of the video to its end (POST = 10 s). The seconds before
are a baseline, as in the delivered model; nothing after the video is read, so the rating screen
is never seen. Four modalities, each z-scored within its session (see analysis/representation/align.py):
  brain   the 20 band x region powers of the EEG after the heartbeat template is subtracted
  heart   R-R intervals at BODY_FS Hz
  resp    respiration at BODY_FS Hz
  eda     skin conductance at BODY_FS Hz
A trial is used when its window is inside the recording and touches no unusable sample.

Step 1, without any rating: one convolutional encoder per modality (analysis/representation/align.py), trained so
that the embedding of each modality matches the mean embedding of the three others at the same
moment (symmetric InfoNCE, `one against the others`, as SleepFM); the negatives are the other
windows of the same session. All the usable windows of the training participants are used.
Step 2, with the ratings of the training participants only: the embeddings, z-scored within each
participant (no rating used), go into the logistic regression of analysis/measures/decode.py (C = 1,
balanced class weights).

Models, all scored on the same trials (usable window, every summary present, a rating):
  heart_eda          the delivered model: heart-rate change and skin conductance response
  summaries          the logistic regression on every hand-made summary (`all` of decode.py)
  brain, body        the embedding of the EEG alone; of the heart, respiration and skin together
  fusion             the four embeddings
  fusion_summaries   the four embeddings and the summaries: the candidate
Reported for each: what analysis/measures/decode.py reports (balanced accuracy with a 95 % interval from
resampling participants, fold-wise AUC...). `differences`: balanced accuracy of one model minus
another on the same trials, with the interval of the difference (participants resampled).

Rule, written before the run: the delivered model is replaced only if `fusion_summaries` minus
`heart_eda` is positive and its interval excludes zero. `fusion_summaries` minus `summaries` says
whether the learned part adds anything to the hand-made summaries.
The output holds no value of a single participant or session.
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
sys.path.insert(0, str(ROOT))
import confirm  # noqa: E402
import decode  # noqa: E402
from align import (DEVICE, DIM, EPOCHS, K_FOLDS, SESSIONS_PER_BATCH, WINDOWS_PER_SESSION, Encoder,  # noqa: E402
                   load_session)
from inputs import BODY_FS, MODALITIES, POST, PRE, trial_windows  # noqa: E402,F401

DELIVERED = ("dhr", "eda")
PROBES = {"brain": ("brain",), "body": ("heart", "resp", "eda"), "fusion": MODALITIES}
COMPARISONS = (("fusion_summaries", "heart_eda"), ("fusion_summaries", "summaries"), ("fusion", "heart_eda"))


def loo_loss(z: Sequence[torch.Tensor], group: torch.Tensor, log_t: torch.Tensor,
             time: torch.Tensor | None = None, video: torch.Tensor | None = None,
             bias: torch.Tensor | None = None) -> torch.Tensor:
    """Mean over modalities of the symmetric InfoNCE between one embedding and the mean of the others.

    z: one windows x DIM tensor of unit rows per modality; windows of different groups (sessions)
    are never compared. `time` (s, the start of each window): two other windows of a group that
    overlap (less than PRE + POST s apart) are not compared either (analysis/representation/negatives.py). `video` (an
    integer per window, -1 for none): windows of different groups are compared when both have a video and
    the videos differ, so the negatives come from several sessions; two people who saw the same video are
    never compared, since their responses are alike (part 12.1 of analysis/archive/journal/ETAT_DE_L_ART_MODELE_DETAIL.md). `bias`: the loss is
    the sigmoid loss of SigLIP (Zhai et al. 2023) instead of the softmax one: each allowed pair is judged
    alone, +1 for the pair of the same window, -1 for the others, logit = similarity x temperature + bias,
    summed over the allowed pairs and divided by the number of windows.
    """
    total, apart, target = sum(z), group[:, None] != group[None, :], torch.arange(len(group), device=group.device)
    if video is not None:
        known = (video[:, None] >= 0) & (video[None, :] >= 0)
        apart = apart & ~(known & (video[:, None] != video[None, :]))
    if time is not None:
        near = (time[:, None] - time[None, :]).abs() < PRE + POST
        apart = apart | (near & ~torch.eye(len(group), dtype=torch.bool, device=group.device))
    loss = 0.0
    if bias is not None:
        sign = 2 * torch.eye(len(group), device=group.device) - 1
        for zm in z:
            logits = zm @ F.normalize(total - zm, dim=1).T * log_t.exp() + bias
            loss = loss + F.softplus(-sign * logits).masked_fill(apart, 0.0).sum() / len(group)
        return loss / len(z)
    for zm in z:
        logits = (zm @ F.normalize(total - zm, dim=1).T * log_t.exp()).masked_fill(apart, -1e9)
        loss = loss + (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2
    return loss / len(z)


SIGMOID_BIAS = -10.0            # starting bias of the sigmoid loss (SigLIP)
SCHEDULE_DECAY = 0.05           # weight decay with `schedule` (analysis/representation/negatives.py)
WARMUP = 0.1                    # share of the steps where the step rises linearly, with `schedule`


def warmup_cosine(step: int, total: int, warmup: float = WARMUP) -> float:
    """Factor of the step of the optimiser: a linear rise over the first `warmup` of the steps, then a cosine
    down to zero at the last step."""
    rise = max(1, int(total * warmup))
    if step < rise:
        return (step + 1) / rise
    return 0.5 * (1 + np.cos(np.pi * (step - rise) / max(1, total - rise)))


def train_encoders(data: list[dict[str, torch.Tensor]], epochs: int, rng: np.random.Generator,
                   exclude_overlap: bool = False, schedule: bool = False,
                   cross_session: bool = False, sigmoid: bool = False) -> dict[str, Encoder]:
    """One encoder per modality, fitted on the windows of the training sessions (one dict per session).
    `exclude_overlap`: each dict also holds `t`, the start of its windows, and overlapping windows are not
    negatives of each other (loo_loss). `schedule`: the step rises then follows a cosine (warmup_cosine)
    and the weight decay is SCHEDULE_DECAY. `cross_session`: each dict also holds `v`, the video of its
    windows, and the negatives come from all the sessions of the batch (loo_loss). `sigmoid`: the sigmoid
    loss, with a learned bias starting at SIGMOID_BIAS."""
    data = [d for d in data if len(d["brain"]) >= 4]
    # a body modality given with several channels (analysis/representation/heart_encoder.py) gets the encoder of the brain
    enc = {m: Encoder(data[0][m].shape[1], 3, 1) if m == "brain" or data[0][m].shape[1] > 1 else Encoder(1, 7, 2)
           for m in MODALITIES}
    enc = {m: e.to(DEVICE) for m, e in enc.items()}
    log_t = nn.Parameter(torch.tensor(np.log(10.0), dtype=torch.float32, device=DEVICE))
    bias = nn.Parameter(torch.tensor(SIGMOID_BIAS, dtype=torch.float32, device=DEVICE)) if sigmoid else None
    opt = torch.optim.AdamW([*(p for e in enc.values() for p in e.parameters()), log_t,
                             *([bias] if sigmoid else [])], 1e-3,
                            weight_decay=SCHEDULE_DECAY if schedule else 1e-4)
    total = epochs * -(-len(data) // SESSIONS_PER_BATCH)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: warmup_cosine(step, total)) if schedule else None
    for _ in range(epochs):
        order = rng.permutation(len(data))
        for i in range(0, len(order), SESSIONS_PER_BATCH):
            picks, group = [], []
            for j, k in enumerate(order[i:i + SESSIONS_PER_BATCH]):
                n = len(data[k]["brain"])
                pick = torch.from_numpy(rng.choice(n, min(WINDOWS_PER_SESSION, n), replace=False))
                picks.append((k, pick)), group.extend([j] * len(pick))
            z = [enc[m](torch.cat([data[k][m][pick] for k, pick in picks]).to(DEVICE)) for m in MODALITIES]
            time = torch.cat([data[k]["t"][pick] for k, pick in picks]).to(DEVICE) if exclude_overlap else None
            video = torch.cat([data[k]["v"][pick] for k, pick in picks]).to(DEVICE) if cross_session else None
            loss = loo_loss(z, torch.tensor(group, device=DEVICE), log_t, time, video, bias)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if sched is not None:
                sched.step()
            with torch.no_grad():
                log_t.clamp_(0, np.log(100.0))
    return {m: e.cpu().eval() for m, e in enc.items()}


@torch.no_grad()
def embed(enc: dict[str, Encoder], win: dict[str, np.ndarray], batch: int = 2048) -> dict[str, np.ndarray]:
    return {m: np.concatenate([enc[m](torch.from_numpy(win[m][i:i + batch])).numpy()
                               for i in range(0, len(win[m]), batch)]) for m in MODALITIES}


def centre_rows(x: np.ndarray, participants: np.ndarray) -> np.ndarray:
    """Each column z-scored within its participant (sample sd); a constant column becomes 0."""
    d = pd.DataFrame(np.asarray(x, float)).assign(participant_id=np.asarray(participants))
    return decode.centre(d, [c for c in d if c != "participant_id"]).drop(columns="participant_id").to_numpy()


def _stats(y: np.ndarray, proba: np.ndarray, codes: np.ndarray, n: int) -> np.ndarray:
    hit = (proba > 0.5) == (y == 1)
    return np.stack([np.bincount(codes, (y == c) * w, n) for c in (1, 0) for w in (hit, 1.0)])


def paired_difference(y: np.ndarray, proba_a: np.ndarray, proba_b: np.ndarray, participants: np.ndarray,
                      n_boot: int = 2000, seed: int = 0) -> dict:
    """Balanced accuracy of a minus b on the same trials, with a 95 % interval (participants resampled)."""
    codes, ids = pd.factorize(participants)
    draws = np.random.default_rng(seed).integers(0, len(ids), (n_boot, len(ids)))

    def balanced(stats, rows):
        tp, pos, tn, neg = (stats[k][rows].sum(axis=-1) for k in range(4))
        with np.errstate(invalid="ignore", divide="ignore"):
            return 0.5 * (tp / pos + tn / neg)
    a, b, everybody = _stats(y, proba_a, codes, len(ids)), _stats(y, proba_b, codes, len(ids)), np.arange(len(ids))
    boot = balanced(a, draws) - balanced(b, draws)
    return {"difference": float(balanced(a, everybody) - balanced(b, everybody)),
            "ci": [float(q) for q in np.nanpercentile(boot, [2.5, 97.5])]}


def all_windows(trials: pd.DataFrame, sessions: list[dict]) -> tuple[pd.DataFrame, dict[str, np.ndarray], np.ndarray]:
    """The trials of the given sessions (index reset), their windows per modality and the usable ones."""
    by_session = {s["session"]: s for s in sessions}
    trials = trials[trials.session.isin(by_session)].reset_index(drop=True)
    win = {m: [] for m in MODALITIES}
    usable = np.zeros(len(trials), bool)
    order = []
    for name, tr in trials.groupby("session", sort=False):
        w, ok = trial_windows(by_session[name], tr.onset.to_numpy(float))
        usable[tr.index.to_numpy()] = ok
        order.append(tr.index.to_numpy())
        for m in MODALITIES:
            win[m].append(w[m])
    order = np.concatenate(order)
    return trials, {m: np.concatenate(v)[np.argsort(order)] for m, v in win.items()}, usable


def _logistic(x: np.ndarray, y: np.ndarray, train: np.ndarray, test: np.ndarray) -> np.ndarray:
    if len(np.unique(y[train])) < 2 or np.ptp(x[train], axis=0).max() == 0:
        return np.full(len(test), 0.5)
    return decode._model("logistic").fit(x[train], y[train]).predict_proba(x[test])[:, 1]


def run(trials: pd.DataFrame, sessions: list[dict], summaries: Sequence[str] = decode.SETS["all"],
        epochs: int = EPOCHS, n_boot: int = 2000, seed: int = 0) -> dict:
    """Cross-validated scores of every model and their paired differences (see the module docstring)."""
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    trials, win, usable = all_windows(trials, sessions)
    who, sess = trials.participant_id.to_numpy(), trials.session.to_numpy()
    pids = sorted(set(who))
    fold_of = dict(zip(np.random.default_rng(seed).permutation(pids), np.arange(len(pids)) % K_FOLDS))
    fold = np.array([fold_of[p] for p in who])
    summaries, y = list(summaries), trials.y.to_numpy(float)
    scored = usable & trials[[*decode.scored_columns(trials, summaries), *DELIVERED, "y", "arousal_c"]].notna().all(axis=1).to_numpy()
    hand = {"heart_eda": list(DELIVERED), "summaries": summaries}
    hand = {k: centre_rows(np.where(scored[:, None], trials[c].to_numpy(float), np.nan), who) for k, c in hand.items()}
    names = [*hand, *PROBES, "fusion_summaries"]
    proba = {n: np.full(len(trials), np.nan) for n in names}
    for k in range(K_FOLDS):
        train, test = np.flatnonzero(scored & (fold != k)), np.flatnonzero(scored & (fold == k))
        pre = usable & (fold != k)
        data = [{m: torch.from_numpy(win[m][pre & (sess == s)]) for m in MODALITIES} for s in pd.unique(sess[pre])]
        emb = embed(train_encoders(data, epochs, rng), win)
        emb = {m: centre_rows(np.where(scored[:, None], v, np.nan), who) for m, v in emb.items()}
        x = {**hand, **{n: np.hstack([emb[m] for m in mods]) for n, mods in PROBES.items()}}
        x["fusion_summaries"] = np.hstack([x["fusion"], hand["summaries"]])
        for n in names:
            proba[n][test] = _logistic(x[n], y, train, test)
    rows = np.flatnonzero(scored)
    rating = trials.arousal_c.to_numpy(float)
    models = {n: decode.score(y[rows], proba[n][rows], who[rows], rating[rows], n_boot, seed, fold[rows]) for n in names}
    diffs = {f"{a}_minus_{b}": paired_difference(y[rows], proba[a][rows], proba[b][rows], who[rows], n_boot, seed)
             for a, b in COMPARISONS}
    return {"status": "complete", "exploratory": True, "window_s": [-PRE, POST], "folds": K_FOLDS, "epochs": epochs,
            "n_windows_step_1": int(usable.sum()), "summaries": summaries, "models": models, "differences": diffs,
            "rule": {"text": "replace the delivered model only if fusion_summaries minus heart_eda is positive "
                             "and its interval excludes zero",
                     "replace_the_delivered_model": bool(diffs["fusion_summaries_minus_heart_eda"]["ci"][0] > 0)}}


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--sessions", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--participants", default=str(ROOT / "data" / "participants_train.csv"))
    p.add_argument("--epochs", type=int, default=EPOCHS)
    a = p.parse_args(argv)
    folder = Path(a.sessions) / "sessions"
    trials, _ = decode.prepare(a.sessions, a.split, a.participants)
    ecg_ok = confirm.session_ecg_ok(folder)
    sessions = [load_session(folder, stem, tr) for stem, tr in trials.groupby("session") if ecg_ok.get(stem, False)]
    sessions = [s for s in sessions if s is not None]
    print(f"{len(sessions)} sessions", flush=True)
    results = {"code_version": confirm.code_version(), **run(trials, sessions, epochs=a.epochs)}
    Path(a.out).write_text(json.dumps(confirm._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
