"""Train the delivered multimodal model (model/fusion.py) and rehearse its use. Needs torch.

    python -m model.train_fusion --sessions out/confirmation --split analysis/config/split_v1.json
        --fusion out/confirmation/fusion.json --extra out/exploration_v2
        --pretrain out/confirmation/pretrain_seeds.json --ensemble out/confirmation/ensemble.json
        --out model/fusion_model.npz

Decision of 13 November 2026: the multimodal model is delivered because the aim of the project is
a multimodal model, although the rule of analysis/representation/fusion.py did not ask for it: on the same trials
it is not shown to be better than the two-signal model (the interval of the difference holds
zero).

Since 13 November 2026 its encoders are aligned on more recordings (--extra and --pretrain): the
windows taken every 5 s through the whole recordings of the training participants and of the
exploration participants (`fusion_pre` of analysis/representation/pretrain.py), no rating read. The rule of
analysis/representation/pretrain_seeds.py asked for it: over five new seeds this alignment scores above the one
on the rated trials only, and the interval of the mean difference excludes zero. The expected
performance stored in the file is then the mean over these seeds (--pretrain). Without --extra
the alignment sees the trial windows only and the expected performance is that of --fusion.

Since 14 November 2026 the file holds five such models, trained with the seeds 1 to 5, and the
probability delivered is the mean of theirs (--ensemble). The rule of analysis/archive/analysis/ensemble.py asked
for it: on the same trials the ensemble scores above its members, and the interval of the
difference excludes zero. The expected performance stored is then that of the ensemble.

Decision of the team, 14 November 2026: two changes are delivered although their rules did not
ask for them (--ranking and --blend):
  - the regression of every member learns the order of the ratings (analysis/representation/ranking.py);
  - the probability is averaged with the one of a regression on the 24 per-trial measures
    (analysis/representation/blend.py), for the trials that have them all.
On the confirmation participants each one moved the balanced accuracy up by about half a point,
with an interval that holds zero, so neither rule was met. On the exploration participants
(analysis/archive/analysis/holdout.py, run once) each one alone had the same sign and size, again with an interval
that holds zero; that test was written for these two changes together with a third one, a
threshold per participant, and its rule was not met either. The third change is not delivered.
The two changes together, without the third, were never scored on participants set aside before
this decision: the only such number is the rehearsal below. The gain is therefore not shown, and
the expected performance stored in the file stays that of the two-class ensemble; the results of
the three tests are copied into `meta` (`changes`).

1. Dress rehearsal: the N participants of the rehearsal of model/train.py (seed 0) are set
   aside, the encoders and the regression are fitted on the others, and the trials of the N are
   predicted as the organisers' held-out participants will be: the numpy code of
   model/fusion.py, the two-signal model (also fitted on the others) for the trials without a
   usable window, 0.5 otherwise, no rating used. With --ranking and --blend the members and the
   regression on the measures are fitted on the others too, and the answers are blended as at
   delivery.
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
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
import confirm  # noqa: E402
from align import EPOCHS, load_session  # noqa: E402
from decode import SETS, centre, prepare, score  # noqa: E402
from model import fusion as delivered  # noqa: E402
from model import model as two_signals  # noqa: E402
from model.train import N_REHEARSAL  # noqa: E402
from fusion import DELIVERED, MODALITIES, all_windows, train_encoders  # noqa: E402
from pretrain import dense_windows, load_extra  # noqa: E402
from ranking import rank_fit  # noqa: E402

MEASURES = SETS["all"]


def fit(trials: pd.DataFrame, win: dict, usable: np.ndarray, epochs: int = EPOCHS, seed: int = 0,
        align: list[dict] | None = None, pairwise: bool = False, cross_session: bool = False) -> tuple[dict, dict]:
    """Encoder weights and regression fitted on the given trials (see the module docstring).

    `align`: the windows of the alignment, one dict per session; by default the usable trial windows.
    `pairwise`: the regression learns the order of the ratings (`arousal`) within each participant
    instead of two classes; it is stored in the same form, with an intercept of zero.
    `cross_session`: the negatives come from every session of the batch except the same video (each dict of
    `align` then holds `v`), as for the combined model (model/train_combined.py).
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
    if pairwise:
        rated &= trials.arousal.notna().to_numpy()[usable]
        mean, scale, coef = rank_fit(centre(e, cols)[cols].to_numpy(float), trials.arousal.to_numpy(float)[usable],
                                     e.participant_id.to_numpy(), np.flatnonzero(rated))
        intercept = 0.0
    else:
        x, y = centre(e, cols)[cols].to_numpy(float)[rated], trials.y.to_numpy(float)[usable][rated]
        scaler = StandardScaler().fit(x)
        lr = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced").fit(scaler.transform(x), y)
        mean, scale, coef, intercept = scaler.mean_, scaler.scale_, lr.coef_[0], float(lr.intercept_[0])
    return weights, {"scaler_mean": mean, "scaler_scale": scale, "coef": coef,
                     "intercept": intercept, "n_trials": int(rated.sum()),
                     "n_participants": int(e.participant_id[rated].nunique()), "n_windows": int(usable.sum()),
                     "n_alignment_windows": int(sum(len(d["brain"]) for d in data)), "n_alignment_sessions": len(data)}


def answers(model: dict, fallback: dict, trials: pd.DataFrame, win: dict, usable: np.ndarray,
            blend: dict | None = None) -> pd.DataFrame:
    """Per trial: the probability delivered and the model that gave it (fusion_measures, fusion, heart_eda, none).

    `blend`: the regression on the per-trial measures (model.model.fit); its probability is averaged
    with the one of the fusion for the trials that have both.
    """
    p = delivered.predict_windows(model, win, usable, trials.participant_id.to_numpy())
    two = two_signals.predict(fallback, trials)
    ok = np.isfinite(p)
    name = np.where(ok, "fusion", np.where(two.n_signals.to_numpy() > 0, "heart_eda", "none"))
    if blend is not None:
        q = delivered.measures_proba(blend, trials)
        name = np.where(ok & np.isfinite(q), "fusion_measures", name)
        p = delivered.blended(p, q)
    return pd.DataFrame({"p_high_arousal": np.where(ok, p, two.p_high_arousal.to_numpy(float)), "model": name})


def rehearse(trials: pd.DataFrame, win: dict, usable: np.ndarray, n: int = N_REHEARSAL, epochs: int = EPOCHS,
             seed: int = 0, n_boot: int = 2000, dense: list[tuple[str, dict]] | None = None,
             more: Sequence[dict] = (), seeds: Sequence[int] | None = None, pairwise: bool = False,
             measures: Sequence[str] | None = None) -> dict:
    """Fit without n random participants, then predict all their trials as held-out participants.

    `pairwise`: see `fit`. `measures`: columns of the regression on the per-trial measures, fitted on
    the other participants and blended with the fusion.

    `dense` (participant, windows of a whole session) and `more` (sessions of other participants): the
    alignment sees them instead of the trial windows, without the sessions of the n participants.
    `seeds`: one model per seed, their probabilities averaged; the n participants are those of `seed`.
    """
    ids = np.array(sorted(trials.participant_id.unique()))
    aside = set(np.random.default_rng(seed).choice(ids, n, replace=False))
    held = trials.participant_id.isin(aside).to_numpy()
    rest = trials[~held].reset_index(drop=True)
    align = None if dense is None else [d for pid, d in dense if pid not in aside] + list(more)
    fitted = [fit(rest, {m: v[~held] for m, v in win.items()}, usable[~held], epochs, k, align, pairwise)
              for k in ([seed] if seeds is None else seeds)]
    model = {"members": [{**w, **lg} for w, lg in fitted]}
    test = trials[held].reset_index(drop=True)
    a = answers(model, two_signals.fit(rest, DELIVERED), test, {m: v[held] for m, v in win.items()}, usable[held],
                two_signals.fit(rest, measures) if measures else None)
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
    p.add_argument("--fusion", required=True, help="result file of analysis/representation/fusion.py")
    p.add_argument("--extra", help="output folder of the exploration set: align on the whole recordings and on it")
    p.add_argument("--pretrain", help="result file of analysis/representation/pretrain_seeds.py (required with --extra)")
    p.add_argument("--ensemble", help="result file of analysis/archive/analysis/ensemble.py: deliver one model per seed of that file")
    p.add_argument("--ranking", help="result file of analysis/representation/ranking.py: the regressions learn the order of the ratings")
    p.add_argument("--blend", help="result file of analysis/representation/blend.py: average with the regression on the measures")
    p.add_argument("--holdout", help="result file of analysis/archive/analysis/holdout.py, copied into the description")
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
    tested = {k: json.loads(Path(f).read_text(encoding="utf-8")) for k, f in
              (("ranking", a.ranking), ("blend", a.blend), ("holdout", a.holdout)) if f}
    if incomplete := [k for k, r in tested.items() if r.get("status") != "complete"]:
        raise SystemExit(f"result files not complete: {incomplete}")
    if (a.ranking or a.blend) and not ens:
        raise SystemExit("--ranking and --blend were tested on the ensemble: --ensemble is missing")
    folder = Path(a.sessions) / "sessions"
    trials, _ = prepare(a.sessions, a.split, a.participants, no_extra=not a.blend)
    if a.blend and (missing := [c for c in MEASURES if c not in trials]):
        raise SystemExit(f"the training tables lack the measures {missing}")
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
    rehearsal = rehearse(trials, win, usable, a.rehearse, a.epochs, dense=dense, more=more, seeds=member_seeds,
                         pairwise=bool(a.ranking), measures=MEASURES if a.blend else None)
    print(f"rehearsal {100 * rehearsal['balanced_accuracy']:.1f} %", flush=True)
    align = None if dense is None else [d for _, d in dense] + more
    members = [fit(trials, win, usable, a.epochs, k, align, bool(a.ranking)) for k in member_seeds]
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
            "fallback": "model/arousal_model.json (heart_eda), then 0.5",
            "expected": expected, "rehearsal": rehearsal,
            "alignment": {**alignment, "n_sessions": logistic["n_alignment_sessions"],
                          "n_windows": logistic["n_alignment_windows"]},
            "trained_on": {"subset": "confirmation", "n_participants": logistic["n_participants"],
                           "n_trials": logistic["n_trials"], "n_windows": logistic["n_windows"]},
            "code_version": confirm.code_version(), "date": datetime.date.today().isoformat()}
    if tested:
        meta["regression"] = "order of the ratings (pairs)" if a.ranking else "two classes"
        meta["changes"] = {"decision": "delivered by decision of the team on 14 November 2026; no rule asked for "
                                       "them, the expected performance is that of the two-class ensemble alone"}
        if a.ranking:
            meta["changes"]["ranking"] = {"source": Path(a.ranking).name, **tested["ranking"]["pairs_minus_two_classes"],
                                          "rule_met": tested["ranking"]["rule"]["deliver_the_pairwise_regression"]}
        if a.blend:
            meta["changes"]["blend"] = {"source": Path(a.blend).name, **tested["blend"]["differences"]["blend_minus_fusion"],
                                        "rule_met": tested["blend"]["rule"]["deliver_the_blend"]}
            meta["blend"] = two_signals.fit(trials, MEASURES)
        if a.holdout:
            h = tested["holdout"]
            meta["changes"]["holdout"] = {"source": Path(a.holdout).name, "n_participants": h["n_participants"],
                                          "rule_met": h["rule"]["deliver_the_three_changes"],
                                          **{k: h["differences"][k] for k in ("ranking_minus_delivered",
                                                                              "blend_minus_delivered",
                                                                              "combined_minus_delivered")}}
    delivered.save_ensemble(members, meta, Path(a.out))
    print(f"wrote {a.out}: expected balanced accuracy {100 * expected['balanced_accuracy']:.1f} %, "
          f"rehearsal {100 * rehearsal['balanced_accuracy']:.1f} %")


if __name__ == "__main__":
    main()
