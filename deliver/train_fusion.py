"""Train the delivered multimodal model (deliver/fusion.py) and rehearse its use. Needs torch.

    python -m deliver.train_fusion --sessions out/confirmation --split config/split_v1.json
        --fusion out/confirmation/fusion.json --extra out/exploration_v2
        --pretrain out/confirmation/pretrain_seeds.json --ensemble out/confirmation/ensemble.json
        --out deliver/fusion_model.npz

Decision of 13 November 2026: the multimodal model is delivered because the aim of the project is
a multimodal model, although the rule of analysis/fusion.py did not ask for it: on the same trials
it is not shown to be better than the two-signal model (the interval of the difference holds
zero).

Since 13 November 2026 its encoders are aligned on more recordings (--extra and --pretrain): the
windows taken every 5 s through the whole recordings of the training participants and of the
exploration participants (`fusion_pre` of analysis/pretrain.py), no rating read. The rule of
analysis/pretrain_seeds.py asked for it: over five new seeds this alignment scores above the one
on the rated trials only, and the interval of the mean difference excludes zero. The expected
performance stored in the file is then the mean over these seeds (--pretrain). Without --extra
the alignment sees the trial windows only and the expected performance is that of --fusion.

Since 14 November 2026 the file holds five such models, trained with the seeds 1 to 5, and the
probability delivered is the mean of theirs (--ensemble). The rule of analysis/ensemble.py asked
for it: on the same trials the ensemble scores above its members, and the interval of the
difference excludes zero. The expected performance stored is then that of the ensemble.

1. Dress rehearsal: the N participants of the rehearsal of deliver/train.py (seed 0) are set
   aside, the encoders and the regression are fitted on the others, and the trials of the N are
   predicted as the organisers' held-out participants will be: the numpy code of
   deliver/fusion.py, the two-signal model (also fitted on the others) for the trials without a
   usable window, 0.5 otherwise, no rating used.
   With --extra, the windows of the N never enter the alignment either.
2. The encoders are fitted on every usable window of every training participant (no rating), then
   the regression on the embeddings of the rated trials, z-scored within each participant over
   all its usable trials, as at prediction time.
The file holds weights over all the training participants: no participant data.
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
import confirm  # noqa: E402
from align import EPOCHS, load_session  # noqa: E402
from decode import centre, prepare, score  # noqa: E402
from deliver import fusion as delivered  # noqa: E402
from deliver import model as two_signals  # noqa: E402
from deliver.train import N_REHEARSAL  # noqa: E402
from fusion import DELIVERED, MODALITIES, all_windows, train_encoders  # noqa: E402
from pretrain import dense_windows, load_extra  # noqa: E402


def fit(trials: pd.DataFrame, win: dict, usable: np.ndarray, epochs: int = EPOCHS, seed: int = 0,
        align: list[dict] | None = None) -> tuple[dict, dict]:
    """Encoder weights and regression fitted on the given trials (see the module docstring).

    `align`: the windows of the alignment, one dict per session; by default the usable trial windows.
    """
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    sess = trials.session.to_numpy()
    data = align if align is not None else [{m: torch.from_numpy(win[m][usable & (sess == s)]) for m in MODALITIES}
                                            for s in pd.unique(sess[usable])]
    enc = train_encoders(data, epochs, np.random.default_rng(seed))
    weights = {f"{m}.{k}": v.numpy() for m, e in enc.items() for k, v in e.state_dict().items()}
    e = pd.DataFrame(delivered.embed(weights, {m: win[m][usable] for m in MODALITIES}))
    e["participant_id"] = trials.participant_id.to_numpy()[usable]
    cols = [c for c in e if c != "participant_id"]
    rated = trials.y.notna().to_numpy()[usable]
    x, y = centre(e, cols)[cols].to_numpy(float)[rated], trials.y.to_numpy(float)[usable][rated]
    scaler = StandardScaler().fit(x)
    lr = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced").fit(scaler.transform(x), y)
    return weights, {"scaler_mean": scaler.mean_, "scaler_scale": scaler.scale_, "coef": lr.coef_[0],
                     "intercept": float(lr.intercept_[0]), "n_trials": int(rated.sum()),
                     "n_participants": int(e.participant_id[rated].nunique()), "n_windows": int(usable.sum()),
                     "n_alignment_windows": int(sum(len(d["brain"]) for d in data)), "n_alignment_sessions": len(data)}


def answers(model: dict, fallback: dict, trials: pd.DataFrame, win: dict, usable: np.ndarray) -> pd.DataFrame:
    """Per trial: the probability delivered and the model that gave it (fusion, heart_eda, none)."""
    p = delivered.predict_windows(model, win, usable, trials.participant_id.to_numpy())
    two = two_signals.predict(fallback, trials)
    ok = np.isfinite(p)
    return pd.DataFrame({"p_high_arousal": np.where(ok, p, two.p_high_arousal.to_numpy(float)),
                         "model": np.where(ok, "fusion", np.where(two.n_signals.to_numpy() > 0, "heart_eda", "none"))})


def rehearse(trials: pd.DataFrame, win: dict, usable: np.ndarray, n: int = N_REHEARSAL, epochs: int = EPOCHS,
             seed: int = 0, n_boot: int = 2000, dense: list[tuple[str, dict]] | None = None,
             more: Sequence[dict] = (), seeds: Sequence[int] | None = None) -> dict:
    """Fit without n random participants, then predict all their trials as held-out participants.

    `dense` (participant, windows of a whole session) and `more` (sessions of other participants): the
    alignment sees them instead of the trial windows, without the sessions of the n participants.
    `seeds`: one model per seed, their probabilities averaged; the n participants are those of `seed`.
    """
    ids = np.array(sorted(trials.participant_id.unique()))
    aside = set(np.random.default_rng(seed).choice(ids, n, replace=False))
    held = trials.participant_id.isin(aside).to_numpy()
    rest = trials[~held].reset_index(drop=True)
    align = None if dense is None else [d for pid, d in dense if pid not in aside] + list(more)
    fitted = [fit(rest, {m: v[~held] for m, v in win.items()}, usable[~held], epochs, k, align)
              for k in ([seed] if seeds is None else seeds)]
    model = {"members": [{**w, **lg} for w, lg in fitted]}
    test = trials[held].reset_index(drop=True)
    a = answers(model, two_signals.fit(rest, DELIVERED), test, {m: v[held] for m, v in win.items()}, usable[held])
    rated = test.y.notna().to_numpy()
    s = score(test.y.to_numpy(float)[rated], a.p_high_arousal.to_numpy()[rated], test.participant_id.to_numpy()[rated],
              test.arousal_c.to_numpy(float)[rated], n_boot, seed)
    return {"n_participants": n, "seed": seed, "members": len(fitted), "n_trials": int(rated.sum()),
            "share_trials_by_model": {k: float(v) for k, v in a.model[rated].value_counts(normalize=True).items()},
            "balanced_accuracy": s["balanced_accuracy"], "ci": list(s["ci"]), "auc": s["auc"],
            "majority_accuracy": s["majority_accuracy"]}


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--sessions", required=True, help="folder holding sessions/ (the training tables)")
    p.add_argument("--split", required=True)
    p.add_argument("--fusion", required=True, help="result file of analysis/fusion.py")
    p.add_argument("--extra", help="output folder of the exploration set: align on the whole recordings and on it")
    p.add_argument("--pretrain", help="result file of analysis/pretrain_seeds.py (required with --extra)")
    p.add_argument("--ensemble", help="result file of analysis/ensemble.py: deliver one model per seed of that file")
    p.add_argument("--out", default=str(delivered.MODEL_FILE))
    p.add_argument("--rehearse", type=int, default=N_REHEARSAL, help="participants set aside for the rehearsal")
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--participants", default=str(ROOT / "data" / "participants_train.csv"))
    a = p.parse_args(argv)
    cv = json.loads(Path(a.fusion).read_text(encoding="utf-8"))
    if cv.get("status") != "complete":
        raise SystemExit(f"{a.fusion} is not complete")
    if bool(a.extra) != bool(a.pretrain):
        raise SystemExit("--extra and --pretrain go together")
    seeds = json.loads(Path(a.pretrain).read_text(encoding="utf-8")) if a.pretrain else None
    if seeds and not (seeds.get("status") == "complete" and seeds["rule"]["the_gain_holds"]):
        raise SystemExit(f"{a.pretrain}: the rule does not ask for this alignment")
    ens = json.loads(Path(a.ensemble).read_text(encoding="utf-8")) if a.ensemble else None
    if ens and not (seeds and ens.get("status") == "complete" and ens["rule"]["deliver_an_ensemble"]):
        raise SystemExit(f"{a.ensemble}: the rule does not ask for an ensemble, or --pretrain is missing")
    member_seeds = ens["seeds"] if ens else [0]
    folder = Path(a.sessions) / "sessions"
    trials, _ = prepare(a.sessions, a.split, a.participants, no_extra=True)
    ecg_ok = confirm.session_ecg_ok(folder)
    sessions = [load_session(folder, stem, tr) for stem, tr in trials.groupby("session") if ecg_ok.get(stem, False)]
    sessions = [s for s in sessions if s is not None]
    trials, win, usable = all_windows(trials, sessions)
    dense, more = None, []
    if a.extra:
        allowed = set(json.loads(Path(a.split).read_text())["exploration"])
        extra = [s for s in load_extra(Path(a.extra) / "sessions") if s["pid"] in allowed]
        assert not {s["pid"] for s in extra} & set(trials.participant_id), "an exploration participant is trained on"
        dense, more = [(s["pid"], dense_windows(s)) for s in sessions], [dense_windows(s) for s in extra]
    rehearsal = rehearse(trials, win, usable, a.rehearse, a.epochs, dense=dense, more=more, seeds=member_seeds)
    print(f"rehearsal {100 * rehearsal['balanced_accuracy']:.1f} %", flush=True)
    align = None if dense is None else [d for _, d in dense] + more
    members = [fit(trials, win, usable, a.epochs, k, align) for k in member_seeds]
    logistic = members[0][1]
    if ens:
        e = ens["models"]["fusion_pre"]
        expected = {"balanced_accuracy": e["ensemble"], "ci": e["ensemble_ci"], "scheme": "participants",
                    "source": Path(a.ensemble).name, "seeds": ens["seeds"],
                    "minus_one_member": {"difference": e["difference"], "ci": e["ci"]}}
        alignment = {"windows": "every 5 s through the whole recordings", "exploration_sessions": len(more),
                     "exploration_participants": len({s["pid"] for s in extra})}
    elif seeds:
        expected = {"balanced_accuracy": seeds["mean"]["fusion_pre"], "ci": seeds["mean_ci"]["fusion_pre"],
                    "scheme": "participants", "source": Path(a.pretrain).name, "seeds": seeds["seeds"],
                    "minus_fusion": {"difference": seeds["mean_difference"], "ci": seeds["ci"]}}
        alignment = {"windows": "every 5 s through the whole recordings", "exploration_sessions": len(more),
                     "exploration_participants": len({s["pid"] for s in extra})}
    else:
        e = cv["models"]["fusion"]
        expected = {"balanced_accuracy": e["balanced_accuracy"], "ci": list(e["ci"]), "auc": e["auc"],
                    "scheme": "participants", "source": Path(a.fusion).name,
                    "minus_heart_eda": cv["differences"]["fusion_minus_heart_eda"]}
        alignment = {"windows": "the trial windows"}
    meta = {"model": "fusion", "members": len(members), "member_seeds": list(member_seeds),
            "modalities": list(MODALITIES), "window_s": cv["window_s"], "epochs": a.epochs,
            "target": "video rated above the participant's own median arousal", "uses_video": False,
            "fallback": "deliver/arousal_model.json (heart_eda), then 0.5",
            "expected": expected, "rehearsal": rehearsal,
            "alignment": {**alignment, "n_sessions": logistic["n_alignment_sessions"],
                          "n_windows": logistic["n_alignment_windows"]},
            "trained_on": {"subset": "confirmation", "n_participants": logistic["n_participants"],
                           "n_trials": logistic["n_trials"], "n_windows": logistic["n_windows"]},
            "code_version": confirm.code_version(), "date": datetime.date.today().isoformat()}
    delivered.save_ensemble(members, meta, Path(a.out))
    print(f"wrote {a.out}: expected balanced accuracy {100 * expected['balanced_accuracy']:.1f} %, "
          f"rehearsal {100 * rehearsal['balanced_accuracy']:.1f} %")


if __name__ == "__main__":
    main()
