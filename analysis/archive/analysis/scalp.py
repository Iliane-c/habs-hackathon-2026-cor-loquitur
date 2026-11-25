"""Does the multimodal model gain from seeing every electrode instead of four regions? EXPLORATORY.

    python analysis/archive/analysis/scalp.py --sessions out/confirmation --split analysis/config/split_v1.json
        --out out/confirmation/scalp.json

Run after the one-shot confirmatory analysis: every number here is exploratory. In the delivered
fusion (analysis/fusion.py) the brain encoder reads 20 values per second (5 bands x 4 regions) and
is the weakest of the four. Here it reads the log power of every electrode in every band
(<session>.chan.npz of extraction.series, 5 bands x 62 electrodes), z-scored within the session; a dead
electrode, or one absent from a recording, is 0. Nothing else changes: same windows, same heart,
respiration and skin, same alignment, same logistic regression, same trials and same five groups
of participants (the alignment with the regions is the one of fusion.py, so `fusion` is the
number of fusion.json again).

Models: `brain` and `fusion` with the regions, `brain_scalp` and `fusion_scalp` with the electrodes.
Rule, written before the run: the delivered fusion is replaced by `fusion_scalp` only if
`fusion_scalp` minus `fusion` is positive and its interval excludes zero. `brain_scalp` minus
`brain` says whether the brain encoder itself gains.
The output holds no value of a single participant or session.
"""
import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT))
import confirm  # noqa: E402
import decode  # noqa: E402
from align import EPOCHS, K_FOLDS, load_session  # noqa: E402
from fusion import (DELIVERED, MODALITIES, _logistic, all_windows, centre_rows, embed, paired_difference,  # noqa: E402
                    train_encoders)
from inputs import CLIP, POST, PRE  # noqa: E402

SUFFIX = ".chan.npz"
COMPARISONS = (("fusion_scalp", "fusion"), ("brain_scalp", "brain"))


def scalp_input(logpow: np.ndarray, electrodes: Sequence[str], reference: Sequence[str]) -> np.ndarray:
    """Time x (bands * reference electrodes), band by band: each series z-scored, 0 where there is none."""
    logpow = np.asarray(logpow, float)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)      # an all-NaN series (dead electrode)
        z = (logpow - np.nanmean(logpow, 2, keepdims=True)) / (np.nanstd(logpow, 2, keepdims=True) + 1e-9)
    z = np.nan_to_num(np.clip(z, -CLIP, CLIP))
    where = {str(e): i for i, e in enumerate(electrodes)}
    out = np.zeros((logpow.shape[0], len(reference), logpow.shape[2]), "float32")
    for j, name in enumerate(reference):
        if name in where:
            out[:, j] = z[:, where[name]]
    return out.reshape(-1, logpow.shape[2]).T.copy()


def load_scalp(folder: Path, sessions: list[dict]) -> tuple[list[dict], list[dict]]:
    """The sessions that have a channel file, and the same with the electrodes as their brain input.

    The electrodes of the first file read give the order for every session.
    """
    kept, scalp, reference = [], [], None
    for s in sessions:
        f = Path(folder) / f"{s['session']}{SUFFIX}"
        if not f.exists():
            continue
        with np.load(f, allow_pickle=False) as d:
            logpow, electrodes = d["logpow"], [str(e) for e in d["electrodes"]]
        reference = reference or electrodes
        x = scalp_input(logpow, electrodes, reference)
        n = len(s["clean"])
        if len(x) < n:
            continue
        kept.append(s), scalp.append({**s, "clean": x[:n]})
    return kept, scalp


def run(trials: pd.DataFrame, sessions: list[dict], scalp: list[dict], summaries: Sequence[str] = decode.SETS["all"],
        epochs: int = EPOCHS, n_boot: int = 2000, seed: int = 0) -> dict:
    """Cross-validated scores with both brain inputs and their paired differences (see the module docstring)."""
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    rng = {"": np.random.default_rng(seed), "_scalp": np.random.default_rng(seed + 1)}
    trials_r, win_r, usable = all_windows(trials, sessions)
    trials, win_s, usable_s = all_windows(trials, scalp)
    assert (usable == usable_s).all() and trials_r.session.equals(trials.session)
    wins = {"": win_r, "_scalp": win_s}
    who, sess = trials.participant_id.to_numpy(), trials.session.to_numpy()
    pids = sorted(set(who))
    fold_of = dict(zip(np.random.default_rng(seed).permutation(pids), np.arange(len(pids)) % K_FOLDS))
    fold = np.array([fold_of[p] for p in who])
    y = trials.y.to_numpy(float)
    scored = usable & trials[[*summaries, *DELIVERED, "y", "arousal_c"]].notna().all(axis=1).to_numpy()   # as fusion.py
    names = [f"{n}{tag}" for tag in wins for n in ("brain", "fusion")]
    proba = {n: np.full(len(trials), np.nan) for n in names}
    for k in range(K_FOLDS):
        train, test = np.flatnonzero(scored & (fold != k)), np.flatnonzero(scored & (fold == k))
        pre = usable & (fold != k)
        for tag, win in wins.items():
            state = torch.get_rng_state()
            data = [{m: torch.from_numpy(win[m][pre & (sess == s)]) for m in MODALITIES} for s in pd.unique(sess[pre])]
            emb = embed(train_encoders(data, epochs, rng[tag]), win)
            emb = {m: centre_rows(np.where(scored[:, None], v, np.nan), who) for m, v in emb.items()}
            proba[f"brain{tag}"][test] = _logistic(emb["brain"], y, train, test)
            proba[f"fusion{tag}"][test] = _logistic(np.hstack([emb[m] for m in MODALITIES]), y, train, test)
            if tag:
                torch.set_rng_state(state)               # the alignment of the next fold stays that of fusion.py
    rows = np.flatnonzero(scored)
    rating = trials.arousal_c.to_numpy(float)
    models = {n: decode.score(y[rows], proba[n][rows], who[rows], rating[rows], n_boot, seed, fold[rows]) for n in names}
    diffs = {f"{a}_minus_{b}": paired_difference(y[rows], proba[a][rows], proba[b][rows], who[rows], n_boot, seed)
             for a, b in COMPARISONS}
    return {"status": "complete", "exploratory": True, "window_s": [-PRE, POST], "folds": K_FOLDS, "epochs": epochs,
            "n_sessions": len(sessions), "n_brain_inputs": [int(win_r["brain"].shape[1]), int(win_s["brain"].shape[1])],
            "models": models, "differences": diffs,
            "rule": {"text": "replace the delivered fusion only if fusion_scalp minus fusion is positive and its "
                             "interval excludes zero",
                     "replace_the_delivered_fusion": bool(diffs["fusion_scalp_minus_fusion"]["ci"][0] > 0)}}


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--sessions", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--participants", default=str(ROOT / "data" / "participants_train.csv"))
    a = p.parse_args(argv)
    folder = Path(a.sessions) / "sessions"
    trials, _ = decode.prepare(a.sessions, a.split, a.participants)
    ecg_ok = confirm.session_ecg_ok(folder)
    sessions = [load_session(folder, stem, tr) for stem, tr in trials.groupby("session") if ecg_ok.get(stem, False)]
    sessions, scalp = load_scalp(folder, [s for s in sessions if s is not None])
    print(f"{len(sessions)} sessions", flush=True)
    results = {"code_version": confirm.code_version(), **run(trials, sessions, scalp)}
    Path(a.out).write_text(json.dumps(confirm._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
