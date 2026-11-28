"""Does the multimodal model gain from an alignment trained on more recordings? EXPLORATORY.

    python analysis/representation/pretrain.py --sessions out/confirmation --extra out/exploration_v2
        --external out/bbbd --split analysis/config/split_v1.json --out out/confirmation/pretrain.json

Run after the one-shot confirmatory analysis: every number here is exploratory. The alignment of
the delivered fusion (analysis/representation/fusion.py) needs no rating, but it only sees the windows of the
rated videos of the training participants. Here it sees more, and nothing else changes: same
encoders, same number of epochs and of windows per batch, same logistic regression on the same
trial windows, same trials and same five groups of participants (the first alignment of each
fold is the one of fusion.py, so `fusion` is the number of fusion.json again).

Models:
  fusion        alignment on the trial windows of the training participants: the delivered model
  fusion_dense  alignment on windows of the same length taken every STEP s through the whole
                recordings of the training participants
  fusion_pre    the same, plus the recordings of the exploration participants
  fusion_bbbd   the same, plus an external dataset, BBBD (the candidate)
The participants of the test group never enter an alignment. The exploration participants are
not in the confirmation set; their ratings are not read. FACED cannot be used here: it has the
EEG only, and the alignment needs the body of the same person.

BBBD: Madsen J, Kuppa N, Parra LC (2025), bioRxiv, doi:10.1101/2025.04.29.651259; data on Zenodo,
doi:10.5281/zenodo.19241964 (CC-BY-4.0); files written by analysis/archive/analysis/bbbd.py. It must be cited
wherever these results appear. It has the EEG and the heart, the respiration for a part of its
participants and never the skin; its videos are educational. Its windows are cut inside each
recording (one video); the recordings of one participant and session form one session. A batch
holds sessions that have the same signals, and each modality is aligned with the mean of the
others that were recorded (`train_mixed`). The encoders, the number of epochs and the batch size
do not change; an epoch is longer since it goes once through every session.

Rule, written before the run: the delivered fusion is replaced by `fusion_bbbd` only if
`fusion_bbbd` minus `fusion` is positive and its interval excludes zero. The other differences
say what each addition is worth: the windows outside the trials, the exploration participants,
the external dataset.
The output holds no value of a single participant or session.

`run(..., isc=True)` (analysis/archive/analysis/intersubject.py) adds a second term to the alignment of
`fusion_pre`: for each modality, the windows of two training participants who watch the same
video are brought together, and those of different videos apart (`train_isc`).

`run(..., trainer=...)` and `run(..., lag=...)` (analysis/representation/variants.py) train `fusion_pre` alone with
another training function, or with the body read later than the brain. `run(..., pretrained_heart=True)`
(analysis/representation/heart_encoder.py) gives the heart as the output of a frozen pre-trained encoder.
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Callable, Sequence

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
from align import DEVICE, EPOCHS, K_FOLDS, SESSIONS_PER_BATCH, WINDOWS_PER_SESSION, Encoder, load_session  # noqa: E402
from fusion import (DELIVERED, MODALITIES, _logistic, all_windows, centre_rows, embed, loo_loss,  # noqa: E402
                    paired_difference, train_encoders)
from inputs import POST, PRE, session_inputs, trial_windows  # noqa: E402

STEP = 5                        # s between two windows of the dense alignment
NAMES = ("fusion", "fusion_dense", "fusion_pre", "fusion_bbbd")
COMPARISONS = (("fusion_bbbd", "fusion"), ("fusion_pre", "fusion"), ("fusion_dense", "fusion"),
               ("fusion_bbbd", "fusion_pre"))
OPTIONAL = ("resp", "eda")      # columns of the body table that an external dataset may not have
NO_TRIALS = pd.DataFrame({"onset": [], "video": []})


def window_videos(s: dict, starts: np.ndarray) -> np.ndarray:
    """An integer per window: the video whose onset is within STEP / 2 s of the start of the window, -1
    when there is none (or no onset is known, as for the sessions without ratings)."""
    import zlib
    onset, video = np.asarray(s["onset"], float), np.asarray(s.get("video", []))
    if len(video) != len(onset):
        onset = onset[:0]
    out = np.full(len(starts), -1, np.int64)
    if len(onset):
        near = np.abs(starts[:, None] - onset[None, :])
        j = near.argmin(1)
        hit = near[np.arange(len(starts)), j] <= STEP / 2
        out[hit] = [zlib.crc32(str(video[k]).encode()) for k in j[hit]]
    return out


def dense_windows(s: dict, step: int = STEP, timed: bool = False, videos: bool = False) -> dict[str, torch.Tensor]:
    """Per modality, the usable windows of PRE + POST s taken every `step` s through the session; with
    `timed`, also `t`, the second where the video of each window starts; with `videos`, also `v`."""
    starts = np.arange(PRE, len(s["clean"]) - POST + 2, step)
    win, ok = trial_windows(s, starts)
    out = {m: torch.from_numpy(win[m][ok]) for m in MODALITIES}
    if timed:
        out["t"] = torch.from_numpy(starts[ok].astype(np.float32))
    if videos:
        out["v"] = torch.from_numpy(window_videos(s, starts)[ok])
    return out


def folds_of(pids: Sequence[str], seed: int) -> dict[str, int]:
    """The group (0 .. K_FOLDS - 1) of each participant in `run` with this seed."""
    pids = sorted(set(pids))
    return dict(zip(np.random.default_rng(seed).permutation(pids), np.arange(len(pids)) % K_FOLDS))


def load_extra(folder: Path) -> list[dict]:
    """The sessions of a folder that have their series and a usable heart; no rating is read."""
    ecg_ok = confirm.session_ecg_ok(folder)
    sessions = [load_session(folder, stem, NO_TRIALS) for stem in ecg_ok.index[ecg_ok]]
    return [s for s in sessions if s is not None]


def load_external(folder: Path) -> list[dict]:
    """Per participant and session of an external dataset: `pid` and the windows of the recorded modalities.

    The files are those of analysis/archive/analysis/bbbd.py; an empty column of the body table is a missing modality.
    """
    folder, groups = Path(folder), {}
    for f in sorted(folder.glob("*.series.csv.gz")):
        stem = f.name.removesuffix(".series.csv.gz")
        body = pd.read_csv(folder / f"{stem}.body.csv.gz")
        missing = [m for m in OPTIONAL if body[m].isna().all()]
        s = session_inputs(pd.read_csv(f), body.fillna({m: 0.0 for m in missing}), np.load(folder / f"{stem}.beats.npy"),
                           stem, np.empty(0), np.empty(0))
        if s is None:
            continue
        win = {m: v for m, v in dense_windows(s).items() if m not in missing}
        groups.setdefault(stem.rsplit("_", 1)[0], []).append(win)
    out = []
    for name, wins in groups.items():
        common = [m for m in MODALITIES if all(m in w for w in wins)]
        out.append({"pid": name.split("_")[0], **{m: torch.cat([w[m] for w in wins]) for m in common}})
    return out


def train_mixed(data: list[dict], epochs: int, rng: np.random.Generator) -> dict[str, Encoder]:
    """fusion.train_encoders for sessions that do not all have every modality (see the module docstring)."""
    data = [d for d in data if len(d["brain"]) >= 4]
    enc = {m: Encoder(data[0]["brain"].shape[1], 3, 1) if m == "brain" else Encoder(1, 7, 2) for m in MODALITIES}
    enc = {m: e.to(DEVICE) for m, e in enc.items()}
    log_t = nn.Parameter(torch.tensor(np.log(10.0), dtype=torch.float32, device=DEVICE))
    opt = torch.optim.AdamW([*(p for e in enc.values() for p in e.parameters()), log_t], 1e-3, weight_decay=1e-4)
    kinds = {}
    for i, d in enumerate(data):
        kinds.setdefault(tuple(m for m in MODALITIES if m in d), []).append(i)
    assert all(len(mods) >= 2 for mods in kinds), "a session has a single modality"
    for _ in range(epochs):
        batches = []
        for mods, rows in kinds.items():
            order = rng.permutation(rows)
            batches += [(mods, order[i:i + SESSIONS_PER_BATCH]) for i in range(0, len(order), SESSIONS_PER_BATCH)]
        for b in rng.permutation(len(batches)):
            mods, rows = batches[b]
            picks, group = [], []
            for j, k in enumerate(rows):
                n = len(data[k]["brain"])
                pick = torch.from_numpy(rng.choice(n, min(WINDOWS_PER_SESSION, n), replace=False))
                picks.append((k, pick)), group.extend([j] * len(pick))
            z = [enc[m](torch.cat([data[k][m][pick] for k, pick in picks]).to(DEVICE)) for m in mods]
            loss = loo_loss(z, torch.tensor(group, device=DEVICE), log_t)
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                log_t.clamp_(0, np.log(100.0))
    return {m: e.cpu().eval() for m, e in enc.items()}


VIDEOS_PER_BATCH = 32           # pairs of participants, one pair per video, in a batch of the inter-subject term


def video_pairs(video: np.ndarray, who: np.ndarray, rows: np.ndarray) -> dict:
    """Per video seen by at least two of the participants of `rows`: its rows, grouped by participant."""
    out = {}
    for v, idx in pd.Series(rows).groupby(np.asarray(video)[rows]):
        by = {}
        for i in idx.to_numpy():
            by.setdefault(who[i], []).append(i)
        if len(by) >= 2:
            out[v] = [np.array(r) for r in by.values()]
    return out


def isc_loss(za: torch.Tensor, zb: torch.Tensor, log_t: torch.Tensor) -> torch.Tensor:
    """Symmetric InfoNCE between rows of za and zb: row i of each is the same video, another participant."""
    logits, target = za @ zb.T * log_t.exp(), torch.arange(len(za), device=za.device)
    return (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2


def train_isc(data: list[dict], win: dict[str, np.ndarray], pairs: dict, epochs: int,
              rng: np.random.Generator) -> dict[str, Encoder]:
    """fusion.train_encoders plus, at each step, the inter-subject term on a batch of videos.

    data: the windows of the alignment between modalities, one dict per session; win: the trial windows;
    pairs: video_pairs of the training participants. Each step adds, for every modality, isc_loss between
    one participant and another on VIDEOS_PER_BATCH videos; both terms weigh the same.
    """
    data = [d for d in data if len(d["brain"]) >= 4]
    enc = {m: Encoder(data[0][m].shape[1], 3, 1) if m == "brain" else Encoder(1, 7, 2) for m in MODALITIES}
    enc = {m: e.to(DEVICE) for m, e in enc.items()}
    log_t = nn.Parameter(torch.tensor(np.log(10.0), dtype=torch.float32, device=DEVICE))
    log_s = nn.Parameter(torch.tensor(np.log(10.0), dtype=torch.float32, device=DEVICE))
    opt = torch.optim.AdamW([*(p for e in enc.values() for p in e.parameters()), log_t, log_s], 1e-3, weight_decay=1e-4)
    videos = list(pairs)
    for _ in range(epochs):
        order = rng.permutation(len(data))
        for i in range(0, len(order), SESSIONS_PER_BATCH):
            picks, group = [], []
            for j, k in enumerate(order[i:i + SESSIONS_PER_BATCH]):
                n = len(data[k]["brain"])
                pick = torch.from_numpy(rng.choice(n, min(WINDOWS_PER_SESSION, n), replace=False))
                picks.append((k, pick)), group.extend([j] * len(pick))
            z = [enc[m](torch.cat([data[k][m][pick] for k, pick in picks]).to(DEVICE)) for m in MODALITIES]
            loss = loo_loss(z, torch.tensor(group, device=DEVICE), log_t)
            if len(videos) >= 2:
                a, b = [], []
                for v in rng.choice(len(videos), min(VIDEOS_PER_BATCH, len(videos)), replace=False):
                    people = pairs[videos[v]]
                    p, q = rng.choice(len(people), 2, replace=False)
                    a.append(rng.choice(people[p])), b.append(rng.choice(people[q]))
                loss = loss + sum(isc_loss(enc[m](torch.from_numpy(win[m][a]).to(DEVICE)), enc[m](torch.from_numpy(win[m][b]).to(DEVICE)), log_s)
                                  for m in MODALITIES) / len(MODALITIES)
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                log_t.clamp_(0, np.log(100.0)), log_s.clamp_(0, np.log(100.0))
    return {m: e.cpu().eval() for m, e in enc.items()}


def run(trials: pd.DataFrame, sessions: list[dict], extra: list[dict], external: Sequence[dict] = (),
        summaries: Sequence[str] = decode.SETS["all"], epochs: int = EPOCHS, n_boot: int = 2000, seed: int = 0,
        names: Sequence[str] = NAMES, keep: dict | None = None, isc: bool = False,
        keep_embeddings: bool = False, trainer: Callable | None = None, lag: int = 0,
        pretrained_heart: bool | str = False, exclude_overlap: bool = False, schedule: bool = False,
        cross_session: bool = False, sigmoid: bool = False, pre_external: Sequence[dict] = (),
        tta: Sequence[int] = (), peak_end: bool = False, keep_views: bool = False, transductive: bool = False, labelled: tuple | None = None) -> dict:
    """Cross-validated scores with the four alignments and their paired differences (see the module docstring).

    `tta`: shifts in seconds (analysis/representation/stack.py, thirty-first test); the input of every regression is
    then the mean of the embeddings of the trial's window and of its windows moved by each shift (a moved
    window that cannot be used is replaced by the trial's own), in training as in test. With `peak_end`
    (thirty-fifth test), the input is instead the mean of the maximum over these windows and the last one.
    `keep_views` (with `keep_embeddings`): `keep` also receives `emb_views_<model>`, per fold the raw
    embeddings of each window (the trial's own, then each shift of `tta`), and `view_shifts`.
    `transductive`: the alignment of `fusion_pre` also sees the recordings of the fold's test participants
    (no rating of theirs is read; analysis/representation/stack.py, thirty-second test).
    `labelled`: (trials, sessions) of the exploration participants; with `keep_embeddings`, `keep` also
    receives the input of every fold's regression for their scored trials (`emb_x_<model>`), their target,
    participant and rating (`x_y`, `x_who`, `x_rating`), for analysis/representation/stack.py (thirty-fourth test). The
    probabilities of the run do not use them.
    `names` restricts the models (each keeps the random draws it has in the full run); `keep`, a dict,
    receives the target, the participant and the probabilities of the scored trials (analysis/representation/pretrain_seeds.py).
    `isc`: `fusion_pre` is trained with the inter-subject term (train_isc) on the videos of the training
    participants; the videos of the test participants never enter it.
    `keep_embeddings`: `keep` also receives, for each model, the input of the regression of every fold
    (`emb_<model>`, folds x scored trials x features), the fold and the rating of the scored trials, so that
    another regression can be tried on the same encoders (analysis/representation/ranking.py).
    `trainer(data, epochs, rng)`: trains the encoders of `fusion_pre` instead of fusion.train_encoders.
    `lag`: the body windows start `lag` s after the brain window, in the alignment and for the scored
    trials; a trial whose later window cannot be used keeps its window without lag, so the scored trials
    are those of the run without lag. `keep` then receives `n_without_lag`.
    `pretrained_heart`: the heart windows are those of analysis/representation/heart_encoder.py (each session carries its
    embeddings under `hub`); a trial without a trace keeps a window of zeros, so the scored trials are those
    of the plain run. `keep` then receives `n_without_trace`. `pretrained_heart="tuned"`: the windows are
    those of analysis/archive/analysis/heart_tune.py, with its `trainer`. `pretrained_heart="body"`: the heart, the
    respiration and the skin are those of analysis/representation/body_encoders.py; `"general"`: the respiration and the skin
    only, the heart stays ours; `"body_tuned"`: the windows of analysis/archive/analysis/body_tune.py, with its `trainer`.
    `exclude_overlap`: overlapping windows of a session are not negatives of each other in the alignment
    (analysis/representation/negatives.py). `schedule`: the step of the alignment rises then follows a cosine, with a stronger
    weight decay (fusion.train_encoders). `cross_session`: the negatives of a window come from every session of
    the batch, except windows of the same video (fusion.loo_loss; the extra sessions have no video, so they
    keep their own session as negatives). With `trainer`, `lag`, `pretrained_heart`, `exclude_overlap`,
    `schedule`, `cross_session` or `sigmoid` (the sigmoid loss of SigLIP instead of the softmax one),
    or `pre_external` (sessions of load_external added to the alignment of fusion_pre, trained with
    train_mixed; analysis/representation/negatives.py),
    `names` must be `fusion_pre` alone, and `lag` and `pretrained_heart` do not go together.
    """
    names = [n for n in NAMES if n in names]
    assert not (trainer or lag or pretrained_heart or exclude_overlap or schedule or cross_session or sigmoid
                or len(pre_external)) \
        or names == ["fusion_pre"], \
        "a variant is run for fusion_pre alone"
    assert not exclude_overlap or not (trainer or lag or pretrained_heart or schedule), "the overlap is tested apart"
    assert not schedule or not (trainer or lag or pretrained_heart), "the schedule is tested apart"
    assert not len(pre_external) or not (trainer or lag or pretrained_heart or exclude_overlap or schedule
                                         or cross_session or sigmoid), "the external sessions are tested apart"
    assert not sigmoid or not (trainer or lag or pretrained_heart or exclude_overlap or schedule or cross_session), \
        "the sigmoid loss is tested apart"
    assert not cross_session or not (trainer or lag or (pretrained_heart and pretrained_heart != "body")
                                     or exclude_overlap or schedule), \
        "the cross-session negatives are tested apart"
    assert not (lag and pretrained_heart), "the lag and the pre-trained heart are tested apart"
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    rng = {n: np.random.default_rng(seed + i) for i, n in enumerate(NAMES)}
    trials, win, usable = all_windows(trials, sessions)
    who, sess = trials.participant_id.to_numpy(), trials.session.to_numpy()
    pids = sorted(set(who))
    assert not {s["pid"] for s in extra} & set(pids), "an extra participant is in the scored set"
    fold_of = folds_of(pids, seed)
    fold = np.array([fold_of[p] for p in who])
    y = trials.y.to_numpy(float)
    scored = usable & trials[[*decode.scored_columns(trials, summaries), *DELIVERED, "y", "arousal_c"]].notna().all(axis=1).to_numpy()   # as fusion.py
    n_without_lag = 0
    if lag:
        from variants import lagged
        sessions, extra = [lagged(s, lag) for s in sessions], [lagged(s, lag) for s in extra]
        _, later, usable_later = all_windows(trials, sessions)
        n_without_lag = int((scored & ~usable_later).sum())
        win = {m: np.where(usable_later[:, None, None], later[m], win[m]) for m in MODALITIES}
    dense_of, n_without_trace = dense_windows, 0
    if exclude_overlap:
        def dense_of(s):
            return dense_windows(s, timed=True)

        def trainer(data, epochs, rng):
            return train_encoders(data, epochs, rng, exclude_overlap=True)
    if sigmoid:
        def trainer(data, epochs, rng):
            return train_encoders(data, epochs, rng, sigmoid=True)
    if cross_session:
        def dense_of(s):
            return dense_windows(s, videos=True)

        def trainer(data, epochs, rng):
            return train_encoders(data, epochs, rng, cross_session=True)
    if schedule:
        def trainer(data, epochs, rng):
            return train_encoders(data, epochs, rng, schedule=True)
    if pretrained_heart:
        import importlib
        source = importlib.import_module({"tuned": "heart_tune", "body": "body_encoders",
                                          "general": "body_encoders", "body_tuned": "body_tune"}
                                         .get(pretrained_heart, "heart_encoder"))
        dense_of = source.dense_with
        if pretrained_heart == "general":
            (body, has), dense_of = source.trial_general(trials, sessions, win), source.dense_general
        elif pretrained_heart in ("body", "body_tuned"):
            body, has = source.trial_body(trials, sessions, win)
            if cross_session:      # the combined candidate of analysis/representation/stack.py
                def dense_of(s):
                    return source.dense_with(s, videos=True)
        else:
            heart, has = source.trial_heart(trials, sessions)
            body = {"heart": heart}
        win, n_without_trace = {**win, **body}, int((scored & ~has).sum())
    views = [win]
    for d in tta:
        assert not lag and pretrained_heart in (False, "body"), "the shifts go with fusion or the combined body"
        moved = trials.assign(onset=trials.onset + d)
        _, w, ok = all_windows(moved, sessions)
        if pretrained_heart:
            w = {**w, **source.trial_body(moved, sessions, w)[0]}
        views.append({m: np.where(ok.reshape(-1, *[1] * (v.ndim - 1)), w[m], v) for m, v in win.items()})
    if labelled is not None:
        assert not tta and not lag, "the exploration trials go without shifts or lag"
        tx, wx, ux = all_windows(*labelled)
        if pretrained_heart:
            wx = {**wx, **source.trial_body(tx, labelled[1], wx)[0]}
        scored_x = ux & tx[[*decode.scored_columns(tx, summaries), *DELIVERED, "y", "arousal_c"]].notna().all(axis=1).to_numpy()
        who_x = tx.participant_id.to_numpy()
        inputs_x = {n: [] for n in names}
    views_kept = {n: [] for n in names}
    dense = [(fold_of.get(s["pid"]), dense_of(s)) for s in sessions]
    more = [dense_of(s) for s in extra]
    proba = {n: np.full(len(trials), np.nan) for n in names}
    n_windows = {n: [] for n in names}
    inputs = {n: [] for n in names}
    for k in range(K_FOLDS):
        train, test = np.flatnonzero(scored & (fold != k)), np.flatnonzero(scored & (fold == k))
        pre = usable & (fold != k)
        own = [d for f, d in dense if f is not None and (f != k or transductive)]
        data = {"fusion": [{m: torch.from_numpy(win[m][pre & (sess == s)]) for m in MODALITIES}
                           for s in pd.unique(sess[pre])],
                "fusion_dense": own, "fusion_pre": own + more + list(pre_external),
                "fusion_bbbd": own + more + list(external)}
        for name in names:
            state = torch.get_rng_state()
            n_windows[name].append(sum(len(d["brain"]) for d in data[name]))
            if isc and name == "fusion_pre":
                pairs = video_pairs(trials.video.to_numpy(), who, np.flatnonzero(pre))
                enc = train_isc(data[name], win, pairs, epochs, rng[name])
            elif trainer is not None:
                enc = trainer(data[name], epochs, rng[name])
            else:
                mixed = name == "fusion_bbbd" or (name == "fusion_pre" and len(pre_external))
                enc = (train_mixed if mixed else train_encoders)(data[name], epochs, rng[name])
            embs = [embed(enc, v) for v in views]
            if peak_end:  # views: own, then the shifts; the last shift is the end
                emb = {m: (np.max([e[m] for e in embs], axis=0) + embs[-1][m]) / 2 for m in embs[0]}
            else:
                emb = {m: np.mean([e[m] for e in embs], axis=0) for m in embs[0]}
            x = np.hstack([centre_rows(np.where(scored[:, None], emb[m], np.nan), who) for m in MODALITIES])
            proba[name][test] = _logistic(x, y, train, test)
            if keep_embeddings:
                inputs[name].append(x[scored].astype("float32"))
                if keep_views:
                    views_kept[name].append(np.stack([np.hstack([e[m] for m in MODALITIES])[scored]
                                                      for e in embs]).astype("float32"))
                if labelled is not None:
                    ex = embed(enc, wx)
                    inputs_x[name].append(np.hstack([centre_rows(np.where(scored_x[:, None], ex[m], np.nan), who_x)
                                                     for m in MODALITIES])[scored_x].astype("float32"))
            if name != "fusion":
                torch.set_rng_state(state)               # the alignment of the next fold stays that of fusion.py
    rows = np.flatnonzero(scored)
    rating = trials.arousal_c.to_numpy(float)
    models = {n: decode.score(y[rows], proba[n][rows], who[rows], rating[rows], n_boot, seed, fold[rows]) for n in names}
    diffs = {f"{a}_minus_{b}": paired_difference(y[rows], proba[a][rows], proba[b][rows], who[rows], n_boot, seed)
             for a, b in COMPARISONS if a in names and b in names}
    if keep is not None:
        keep.update(y=y[rows], who=who[rows], **{n: proba[n][rows] for n in names})
        if lag:
            keep.update(n_without_lag=n_without_lag)
        if pretrained_heart:
            keep.update(n_without_trace=n_without_trace)
        if keep_embeddings:
            keep.update(fold=fold[rows], rating=trials.arousal.to_numpy(float)[rows],
                        **{f"emb_{n}": np.stack(v) for n, v in inputs.items()})
            if keep_views:
                keep.update(view_shifts=np.array([0, *tta], float),
                            **{f"emb_views_{n}": np.stack(v) for n, v in views_kept.items()})
            if labelled is not None:
                keep.update(x_y=tx.y.to_numpy(float)[scored_x], x_who=who_x[scored_x],
                            x_rating=tx.arousal.to_numpy(float)[scored_x],
                            **{f"emb_x_{n}": np.stack(v) for n, v in inputs_x.items()})
    return {"status": "complete", "exploratory": True, "window_s": [-PRE, POST], "step_s": STEP, "folds": K_FOLDS,
            "epochs": epochs, "n_sessions": len(sessions), "n_extra_sessions": len(extra),
            "n_extra_participants": len({s["pid"] for s in extra}),
            "n_external_sessions": len(external), "n_external_participants": len({d["pid"] for d in external}),
            "n_external_sessions_by_modalities": {"+".join(k): int(v) for k, v in pd.Series(
                [tuple(m for m in MODALITIES if m in d) for d in external], dtype=object).value_counts().items()},
            "mean_alignment_windows": {n: float(np.mean(v)) for n, v in n_windows.items()},
            "models": models, "differences": diffs,
            "rule": {"text": "replace the delivered fusion only if fusion_bbbd minus fusion is positive and its "
                             "interval excludes zero",
                     "replace_the_delivered_fusion": (bool(diffs["fusion_bbbd_minus_fusion"]["ci"][0] > 0)
                                                      if "fusion_bbbd_minus_fusion" in diffs else None)}}


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--sessions", required=True)
    p.add_argument("--extra", required=True, help="output folder of the exploration set (extraction.batch --series-only)")
    p.add_argument("--external", required=True, help="output folder of analysis/archive/analysis/bbbd.py")
    p.add_argument("--split", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--participants", default=str(ROOT / "data" / "participants_train.csv"))
    a = p.parse_args(argv)
    folder = Path(a.sessions) / "sessions"
    trials, _ = decode.prepare(a.sessions, a.split, a.participants)
    ecg_ok = confirm.session_ecg_ok(folder)
    sessions = [load_session(folder, stem, tr) for stem, tr in trials.groupby("session") if ecg_ok.get(stem, False)]
    sessions = [s for s in sessions if s is not None]
    allowed = set(json.loads(Path(a.split).read_text())["exploration"])
    extra = [s for s in load_extra(Path(a.extra) / "sessions") if s["pid"] in allowed]
    external = load_external(Path(a.external) / "sessions")
    print(f"{len(sessions)} sessions, {len(extra)} extra sessions, {len(external)} external sessions", flush=True)
    results = {"code_version": confirm.code_version(), **run(trials, sessions, extra, external)}
    Path(a.out).write_text(json.dumps(confirm._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
