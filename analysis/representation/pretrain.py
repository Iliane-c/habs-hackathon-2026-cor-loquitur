"""The alignment of the delivered members, trained on the whole recordings, and its cross-validated scores.

Library of analysis/representation/pretrain_seeds.py. The alignment of analysis/representation/fusion.py
only sees the windows of the rated videos of the training participants; `fusion_pre` sees windows taken
every STEP s through the whole recordings of the training participants and of the exploration
participants (no rating of theirs is read). The participants of the test group never enter an alignment.
`run(..., trainer=...)` trains the encoders with another function (the predictive member,
analysis/representation/jepa.py), `run(..., lag=...)` reads the body later than the brain, and
`run(..., body=True)` gives the heart, the respiration and the skin as the outputs of the frozen
pre-trained encoders (analysis/representation/body_encoders.py).
"""
import json
import sys
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
sys.path.insert(0, str(ROOT))
import confirm  # noqa: E402
import decode  # noqa: E402
from align import EPOCHS, K_FOLDS, load_session  # noqa: E402
from fusion import (DELIVERED, MODALITIES, _logistic, all_windows, centre_rows, embed,  # noqa: E402
                    paired_difference, train_encoders)
from inputs import POST, PRE, lagged, trial_windows  # noqa: E402
from model.fusion import PEAK_END_SHIFTS  # noqa: E402

STEP = 5                        # s between two windows of the dense alignment
NAMES = ("fusion", "fusion_pre")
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


def dense_windows(s: dict, step: int = STEP, videos: bool = False) -> dict[str, torch.Tensor]:
    """Per modality, the usable windows of PRE + POST s taken every `step` s through the session; with
    `videos`, also `v`, the video of each window."""
    starts = np.arange(PRE, len(s["clean"]) - POST + 2, step)
    win, ok = trial_windows(s, starts)
    out = {m: torch.from_numpy(win[m][ok]) for m in MODALITIES}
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


def load(sessions_folder: str, extra_folder: str, split: str, participants: str) -> tuple:
    """The trials, the sessions with a usable heart and the extra (exploration) sessions."""
    folder = Path(sessions_folder) / "sessions"
    trials, _ = decode.prepare(sessions_folder, split, participants)
    ecg_ok = confirm.session_ecg_ok(folder)
    sessions = [load_session(folder, stem, tr) for stem, tr in trials.groupby("session") if ecg_ok.get(stem, False)]
    allowed = set(json.loads(Path(split).read_text())["exploration"])
    extra = [s for s in load_extra(Path(extra_folder) / "sessions") if s["pid"] in allowed]
    return trials, [s for s in sessions if s is not None], extra


def labelled_extra(extra_folder: str, split: str, participants: str) -> tuple:
    """The rated trials and the sessions of the exploration participants: their ratings are read, for
    training only (analysis/representation/stack.py)."""
    folder = Path(extra_folder) / "sessions"
    trials, _ = decode.prepare(extra_folder, split, participants, subset="exploration")
    ecg_ok = confirm.session_ecg_ok(folder)
    sessions = [load_session(folder, stem, tr) for stem, tr in trials.groupby("session") if ecg_ok.get(stem, False)]
    return trials, [s for s in sessions if s is not None]


def run(trials: pd.DataFrame, sessions: list[dict], extra: list[dict],
        summaries: Sequence[str] = decode.SETS["all"], epochs: int = EPOCHS, n_boot: int = 2000, seed: int = 0,
        names: Sequence[str] = NAMES, keep: dict | None = None, keep_embeddings: bool = False,
        trainer: Callable | None = None, lag: int = 0, body: bool = False, cross_session: bool = False,
        labelled: tuple | None = None, peak_end: bool = False) -> dict:
    """Cross-validated scores of `fusion` and `fusion_pre` and their paired difference.

    `names` restricts the models (each keeps the random draws it has in the full run); `keep`, a dict,
    receives the target, the participant and the probabilities of the scored trials.
    `keep_embeddings`: `keep` also receives, for each model, the input of the regression of every fold
    (`emb_<model>`, folds x scored trials x features), the fold and the rating of the scored trials.
    `trainer(data, epochs, rng)`: trains the encoders of `fusion_pre` instead of fusion.train_encoders.
    `lag`: the body windows start `lag` s after the brain window, in the alignment and for the scored
    trials; a trial whose later window cannot be used keeps its window without lag. `keep` then receives
    `n_without_lag`.
    `body`: the heart, the respiration and the skin are those of analysis/representation/body_encoders.py
    (each session carries them); a trial without a heart trace keeps a window of zeros. `keep` then
    receives `n_without_trace`. `cross_session` (with `body`): the negatives of a window come from every
    session of the batch, except windows of the same video (fusion.loo_loss).
    `labelled`: (trials, sessions) of the exploration participants; with `keep_embeddings`, `keep` also
    receives the input of every fold's regression for their scored trials (`emb_x_<model>`), their target,
    participant and rating (`x_y`, `x_who`, `x_rating`). The probabilities of the run do not use them.
    With `trainer`, `lag` or `body`, `names` must be `fusion_pre` alone; `lag` and `body` do not go together.
    `peak_end` (with `keep_embeddings`, test 61): `keep` also receives `emb_pe_<model>`, the same input made of
    the peak-end summary (model/fusion.peak_end) of the trial's window and of its windows moved by
    PEAK_END_SHIFTS (an unusable moved window replaced by the trial's own, read with the lag as the trial's).
    """
    names = [n for n in NAMES if n in names]
    assert not (trainer or lag or body) or names == ["fusion_pre"], "a variant is run for fusion_pre alone"
    assert not (lag and body), "the lag and the pre-trained body are run apart"
    assert not peak_end or (keep_embeddings and not body and labelled is None), "--peak-end goes with the embeddings alone"
    assert not cross_session or body, "the cross-session negatives go with the pre-trained body"
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    # the generators keep the seeds they had when four alignments were compared (fusion_dense was the second)
    rng = {n: np.random.default_rng(seed + i) for i, n in enumerate(("fusion", "fusion_dense", "fusion_pre"))}
    trials, win, usable = all_windows(trials, sessions)
    who, sess = trials.participant_id.to_numpy(), trials.session.to_numpy()
    pids = sorted(set(who))
    assert not {s["pid"] for s in extra} & set(pids), "an extra participant is in the scored set"
    fold_of = folds_of(pids, seed)
    fold = np.array([fold_of[p] for p in who])
    y = trials.y.to_numpy(float)
    columns = [*decode.scored_columns(trials, summaries), *DELIVERED, "y", "arousal_c"]
    scored = usable & trials[columns].notna().all(axis=1).to_numpy()   # as fusion.py
    n_without_lag = n_without_trace = 0
    dense_of = dense_windows
    plain = sessions
    if lag:
        sessions, extra = [lagged(s, lag) for s in sessions], [lagged(s, lag) for s in extra]
        _, later, usable_later = all_windows(trials, sessions)
        n_without_lag = int((scored & ~usable_later).sum())
        win = {m: np.where(usable_later[:, None, None], later[m], win[m]) for m in MODALITIES}
    if body:
        import body_encoders as source
        def dense_of(s):
            return source.dense_with(s, videos=cross_session)
        if cross_session:
            def trainer(data, epochs, rng):
                return train_encoders(data, epochs, rng, cross_session=True)
        pretrained, has = source.trial_body(trials, sessions, win)
        win, n_without_trace = {**win, **pretrained}, int((scored & ~has).sum())
    moved = []
    if peak_end:
        for d in PEAK_END_SHIFTS:
            shifted = trials.assign(onset=trials.onset + d)
            _, w, ok = all_windows(shifted, plain)
            if lag:
                _, wl, okl = all_windows(shifted, sessions)
                w = {m: np.where(okl[:, None, None], wl[m], w[m]) for m in MODALITIES}
            moved.append({m: np.where(ok[:, None, None], w[m], win[m]) for m in MODALITIES})
        inputs_pe = {n: [] for n in names}
    if labelled is not None:
        assert not lag, "the exploration trials go without lag"
        tx, wx, ux = all_windows(*labelled)
        if body:
            wx = {**wx, **source.trial_body(tx, labelled[1], wx)[0]}
        scored_x = ux & tx[[*decode.scored_columns(tx, summaries), *DELIVERED, "y", "arousal_c"]].notna().all(axis=1).to_numpy()
        who_x = tx.participant_id.to_numpy()
        inputs_x = {n: [] for n in names}
    dense = [(fold_of.get(s["pid"]), dense_of(s)) for s in sessions]
    more = [dense_of(s) for s in extra]
    proba = {n: np.full(len(trials), np.nan) for n in names}
    n_windows = {n: [] for n in names}
    inputs = {n: [] for n in names}
    for k in range(K_FOLDS):
        train, test = np.flatnonzero(scored & (fold != k)), np.flatnonzero(scored & (fold == k))
        pre = usable & (fold != k)
        own = [d for f, d in dense if f is not None and f != k]
        data = {"fusion": [{m: torch.from_numpy(win[m][pre & (sess == s)]) for m in MODALITIES}
                           for s in pd.unique(sess[pre])],
                "fusion_pre": own + more}
        for name in names:
            state = torch.get_rng_state()
            n_windows[name].append(sum(len(d["brain"]) for d in data[name]))
            enc = (trainer or train_encoders)(data[name], epochs, rng[name])
            emb = embed(enc, win)
            x = np.hstack([centre_rows(np.where(scored[:, None], emb[m], np.nan), who) for m in MODALITIES])
            proba[name][test] = _logistic(x, y, train, test)
            if keep_embeddings:
                inputs[name].append(x[scored].astype("float32"))
                if peak_end:
                    views = [emb, *(embed(enc, mv) for mv in moved)]
                    pe = {m: (np.max([v[m] for v in views], axis=0) + views[-1][m]) / 2 for m in MODALITIES}
                    inputs_pe[name].append(np.hstack([centre_rows(np.where(scored[:, None], pe[m], np.nan), who)
                                                      for m in MODALITIES])[scored].astype("float32"))
                if labelled is not None:
                    ex = embed(enc, wx)
                    inputs_x[name].append(np.hstack([centre_rows(np.where(scored_x[:, None], ex[m], np.nan), who_x)
                                                     for m in MODALITIES])[scored_x].astype("float32"))
            if name != "fusion":
                torch.set_rng_state(state)               # the alignment of the next fold stays that of fusion.py
    rows = np.flatnonzero(scored)
    rating = trials.arousal_c.to_numpy(float)
    models = {n: decode.score(y[rows], proba[n][rows], who[rows], rating[rows], n_boot, seed, fold[rows]) for n in names}
    diffs = ({"fusion_pre_minus_fusion": paired_difference(y[rows], proba["fusion_pre"][rows], proba["fusion"][rows],
                                                           who[rows], n_boot, seed)} if len(names) == 2 else {})
    if keep is not None:
        keep.update(y=y[rows], who=who[rows], **{n: proba[n][rows] for n in names})
        if lag:
            keep.update(n_without_lag=n_without_lag)
        if body:
            keep.update(n_without_trace=n_without_trace)
        if keep_embeddings:
            keep.update(fold=fold[rows], rating=trials.arousal.to_numpy(float)[rows],
                        **{f"emb_{n}": np.stack(v) for n, v in inputs.items()})
            if peak_end:
                keep.update(**{f"emb_pe_{n}": np.stack(v) for n, v in inputs_pe.items()})
            if labelled is not None:
                keep.update(x_y=tx.y.to_numpy(float)[scored_x], x_who=who_x[scored_x],
                            x_rating=tx.arousal.to_numpy(float)[scored_x],
                            **{f"emb_x_{n}": np.stack(v) for n, v in inputs_x.items()})
    return {"status": "complete", "exploratory": True, "window_s": [-PRE, POST], "step_s": STEP, "folds": K_FOLDS,
            "epochs": epochs, "n_sessions": len(sessions), "n_extra_sessions": len(extra),
            "n_extra_participants": len({s["pid"] for s in extra}),
            "mean_alignment_windows": {n: float(np.mean(v)) for n, v in n_windows.items()},
            "models": models, "differences": diffs}
