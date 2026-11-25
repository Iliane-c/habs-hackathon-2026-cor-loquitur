"""Do the ratings improve the encoders of the multimodal model? EXPLORATORY.

    python analysis/archive/analysis/finetune.py --sessions out/confirmation --split analysis/config/split_v1.json
        --out out/confirmation/finetune.json

Run after the one-shot confirmatory analysis: every number here is exploratory. The delivered
fusion (analysis/fusion.py) keeps its encoders frozen after the alignment, and the alignment only
keeps what the modalities share: what a single modality knows about arousal can be lost. Here the
encoders are trained with the ratings.

Same trials, same windows, same five groups of participants and same target as analysis/fusion.py
(the alignment of each fold is the same, so `fusion` is the number of fusion.json again). Models:
  heart_eda   the two-signal model
  fusion      frozen encoders, then the logistic regression: the delivered model
  finetune    the aligned encoders and a linear layer on the four embeddings, all trained with the
              ratings (the candidate)
  scratch     the same network trained with the ratings only, without the alignment: says what
              the alignment is worth as a starting point
Supervised training: binary cross-entropy weighted so that both classes count the same; the
embeddings are centred within the session (the mean of the windows of the batch, of the whole
session at test time), so that only changes within a person are read, as in the other models.
Batches as in the alignment. AdamW, learning rate 3e-4. The number of epochs is not chosen on the
test participants: one fifth of the training participants of each fold are set aside, the
training stops when their AUC has not improved for PATIENCE epochs (at most MAX_EPOCHS), and the
best epoch is kept. These settings were fixed before the run and are not tuned.

Rule, written before the run: the frozen fusion is replaced by `finetune` only if `finetune`
minus `fusion` is positive and its interval excludes zero.
The output holds no value of a single participant or session.
"""
import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch import nn

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT))
import confirm  # noqa: E402
import decode  # noqa: E402
from align import (DIM, EPOCHS, K_FOLDS, SESSIONS_PER_BATCH, WINDOWS_PER_SESSION, Encoder,  # noqa: E402
                   load_session)
from fusion import (DELIVERED, MODALITIES, _logistic, all_windows, centre_rows, embed, paired_difference,  # noqa: E402
                    train_encoders)
from inputs import POST, PRE  # noqa: E402

MAX_EPOCHS = 30
PATIENCE = 5
LR = 3e-4
VALIDATION = 0.2                # share of the training participants set aside for early stopping
COMPARISONS = (("finetune", "fusion"), ("scratch", "fusion"), ("finetune", "heart_eda"))


def centre_groups(z: torch.Tensor, group: torch.Tensor) -> torch.Tensor:
    """Rows of z minus the mean row of their group."""
    n = int(group.max()) + 1
    total = torch.zeros(n, z.shape[1], dtype=z.dtype).index_add(0, group, z)
    count = torch.zeros(n, dtype=z.dtype).index_add(0, group, torch.ones(len(group), dtype=z.dtype))
    return z - (total / count[:, None])[group]


class Classifier(nn.Module):
    """The four encoders and a linear layer on their embeddings, centred within the session."""

    def __init__(self, encoders: dict[str, Encoder] | None):
        super().__init__()
        encoders = encoders or {m: Encoder(20, 3, 1) if m == "brain" else Encoder(1, 7, 2) for m in MODALITIES}
        self.enc = nn.ModuleDict({m: copy.deepcopy(encoders[m]) for m in MODALITIES})
        self.out = nn.Linear(len(MODALITIES) * DIM, 1)

    def embed(self, win: dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.cat([self.enc[m](win[m]) for m in MODALITIES], 1)

    def forward(self, win: dict[str, torch.Tensor], group: torch.Tensor) -> torch.Tensor:
        return self.out(centre_groups(self.embed(win), group)).squeeze(1)


def session_data(win: dict[str, np.ndarray], y: np.ndarray, sessions: np.ndarray, rows: np.ndarray) -> list[dict]:
    """Per session with at least 4 of the given trials: their windows (tensors) and `y`."""
    out = []
    for s in pd.unique(sessions[rows]):
        m = rows & (sessions == s)
        if m.sum() >= 4:
            out.append({**{k: torch.from_numpy(win[k][m]) for k in MODALITIES},
                        "y": torch.from_numpy(y[m].astype("float32"))})
    return out


@torch.no_grad()
def _logits(model: Classifier, data: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Logit and target of every trial, each session centred on all its windows."""
    model.eval()
    out = [model({m: d[m] for m in MODALITIES}, torch.zeros(len(d["y"]), dtype=torch.long)).numpy() for d in data]
    return np.concatenate(out), np.concatenate([d["y"].numpy() for d in data])


def supervise(encoders: dict[str, Encoder] | None, train: list[dict], val: list[dict], max_epochs: int = MAX_EPOCHS,
              patience: int = PATIENCE, rng: np.random.Generator | None = None) -> tuple[Classifier, dict]:
    """Train the classifier on `train`, stop on the AUC of `val`; the model of the best epoch (eval mode)."""
    rng = rng or np.random.default_rng(0)
    model = Classifier(encoders)
    opt = torch.optim.AdamW(model.parameters(), LR, weight_decay=1e-4)
    y_all = torch.cat([d["y"] for d in train])
    pos_weight = (1 - y_all.mean()) / y_all.mean()
    best, best_state, best_epoch, epoch = -np.inf, None, 0, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        order = rng.permutation(len(train))
        for i in range(0, len(order), SESSIONS_PER_BATCH):
            xs, ys, group = {m: [] for m in MODALITIES}, [], []
            for j, k in enumerate(order[i:i + SESSIONS_PER_BATCH]):
                d = train[k]
                pick = torch.from_numpy(rng.choice(len(d["y"]), min(WINDOWS_PER_SESSION, len(d["y"])), replace=False))
                for m in MODALITIES:
                    xs[m].append(d[m][pick])
                ys.append(d["y"][pick]), group.extend([j] * len(pick))
            logits = model({m: torch.cat(v) for m, v in xs.items()}, torch.tensor(group))
            loss = F.binary_cross_entropy_with_logits(logits, torch.cat(ys), pos_weight=pos_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
        score, target = _logits(model, val)
        auc = float(roc_auc_score(target, score)) if 0 < target.sum() < len(target) else 0.5
        if auc > best:
            best, best_state, best_epoch = auc, copy.deepcopy(model.state_dict()), epoch
        elif epoch - best_epoch >= patience:
            break
    model.load_state_dict(best_state)
    return model.eval(), {"val_auc": best, "best_epoch": best_epoch, "epochs_run": epoch}


def run(trials: pd.DataFrame, sessions: list[dict], summaries: Sequence[str] = decode.SETS["all"],
        epochs: int = EPOCHS, max_epochs: int = MAX_EPOCHS, patience: int = PATIENCE, n_boot: int = 2000,
        seed: int = 0) -> dict:
    """Cross-validated scores of the four models and their paired differences (see the module docstring)."""
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    rng, rng_sup = np.random.default_rng(seed), np.random.default_rng(seed + 1)
    trials, win, usable = all_windows(trials, sessions)
    who, sess = trials.participant_id.to_numpy(), trials.session.to_numpy()
    pids = sorted(set(who))
    fold_of = dict(zip(np.random.default_rng(seed).permutation(pids), np.arange(len(pids)) % K_FOLDS))
    fold = np.array([fold_of[p] for p in who])
    y = trials.y.to_numpy(float)
    scored = usable & trials[[*summaries, *DELIVERED, "y", "arousal_c"]].notna().all(axis=1).to_numpy()   # as fusion.py
    hand = centre_rows(np.where(scored[:, None], trials[list(DELIVERED)].to_numpy(float), np.nan), who)
    names = ("heart_eda", "fusion", "finetune", "scratch")
    proba = {n: np.full(len(trials), np.nan) for n in names}
    stops = {"finetune": [], "scratch": []}
    for k in range(K_FOLDS):
        train, test = np.flatnonzero(scored & (fold != k)), np.flatnonzero(scored & (fold == k))
        pre = usable & (fold != k)
        data = [{m: torch.from_numpy(win[m][pre & (sess == s)]) for m in MODALITIES} for s in pd.unique(sess[pre])]
        enc = train_encoders(data, epochs, rng)
        emb = embed(enc, win)
        x = np.hstack([centre_rows(np.where(scored[:, None], emb[m], np.nan), who) for m in MODALITIES])
        proba["heart_eda"][test] = _logistic(hand, y, train, test)
        proba["fusion"][test] = _logistic(x, y, train, test)
        state = torch.get_rng_state()                    # the alignment of the next fold stays that of fusion.py
        inner = sorted(set(who[train]))
        held = set(rng_sup.choice(inner, max(1, round(VALIDATION * len(inner))), replace=False))
        is_val = np.isin(who, list(held))
        fit_data = session_data(win, y, sess, scored & (fold != k) & ~is_val)
        val_data = session_data(win, y, sess, scored & (fold != k) & is_val)
        for name, start in (("finetune", enc), ("scratch", None)):
            model, info = supervise(start, fit_data, val_data, max_epochs, patience, rng_sup)
            stops[name].append(info["best_epoch"])
            for s in pd.unique(sess[test]):
                rows = np.flatnonzero(usable & (sess == s))          # the whole session centres its trials
                logits, _ = _logits(model, [{**{m: torch.from_numpy(win[m][rows]) for m in MODALITIES},
                                             "y": torch.zeros(len(rows))}])
                keep = scored[rows]
                proba[name][rows[keep]] = 1 / (1 + np.exp(-logits[keep]))
        torch.set_rng_state(state)
    rows = np.flatnonzero(scored)
    rating = trials.arousal_c.to_numpy(float)
    models = {n: decode.score(y[rows], proba[n][rows], who[rows], rating[rows], n_boot, seed, fold[rows]) for n in names}
    diffs = {f"{a}_minus_{b}": paired_difference(y[rows], proba[a][rows], proba[b][rows], who[rows], n_boot, seed)
             for a, b in COMPARISONS}
    return {"status": "complete", "exploratory": True, "window_s": [-PRE, POST], "folds": K_FOLDS, "epochs": epochs,
            "max_epochs": max_epochs, "patience": patience, "learning_rate": LR, "early_stopping": stops,
            "models": models, "differences": diffs,
            "rule": {"text": "replace the frozen fusion only if finetune minus fusion is positive and its "
                             "interval excludes zero",
                     "replace_the_frozen_fusion": bool(diffs["finetune_minus_fusion"]["ci"][0] > 0)}}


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
    sessions = [s for s in sessions if s is not None]
    print(f"{len(sessions)} sessions", flush=True)
    results = {"code_version": confirm.code_version(), **run(trials, sessions)}
    Path(a.out).write_text(json.dumps(confirm._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
