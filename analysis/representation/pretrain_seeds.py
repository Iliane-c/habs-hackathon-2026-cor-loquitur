"""Does the gain of the alignment trained with the exploration participants hold on new draws? EXPLORATORY.

    python analysis/representation/pretrain_seeds.py --sessions out/confirmation --extra out/exploration_v2
        --split analysis/config/split_v1.json --out out/confirmation/pretrain_seeds.json --seeds 1 2 3 4 5

Run after the one-shot confirmatory analysis: every number here is exploratory. In
analysis/representation/pretrain.py (one draw, seed 0), `fusion_pre` (alignment on the whole recordings of the
training participants and of the exploration participants) scored above the delivered `fusion`,
with an interval that excluded zero. It was not the candidate of the rule of that run, it was one
comparison among four, and the lower bound was close to zero. Here the two models are trained
again with other seeds. A seed changes the groups of participants, the initial weights and the
order of the batches, for both models at once; nothing else changes.

Rule, written before the run: the gain holds only if the mean over the new seeds (1 to 5; seed 0
is the run that suggested it and is not counted) of `fusion_pre` minus `fusion` is positive and
its interval excludes zero. The interval resamples the participants, the same draw for every seed.
The number of seeds with a positive difference is reported as well.

One file per seed (target, participant and probabilities of the scored trials) is kept next to
the output, so that an interrupted run resumes; these files are never committed. The output holds
no value of a single participant or session.

--isc trains `fusion_pre` alone, with the inter-subject term of analysis/representation/pretrain.py; the seed files
go next to the output named, no summary is written, and analysis/archive/analysis/intersubject.py compares the sets.

--embeddings trains `fusion_pre` alone and keeps, in the seed files, the input of its regression in
every fold, so that analysis/representation/ranking.py can try another regression on the same encoders; no summary.

--variant trains `fusion_pre` alone with one change of analysis/representation/variants.py (own, robust, lag); the
seed files go next to the output named, no summary is written, and analysis/representation/variants.py compares.

--heart-encoder trains `fusion_pre` alone with the heart of a frozen pre-trained encoder: the folder of
the embeddings of analysis/representation/heart_encoder.py; analysis/representation/heart_encoder.py compares. With --heart-tuned (the
folder of `heart_tune.py cache`) and --weights, the last layers of that encoder are trained too
(analysis/archive/analysis/heart_tune.py, which compares). With --body-encoder (the folder of the weights of the general
encoder), the respiration and the skin are pre-trained too (analysis/representation/body_encoders.py, which compares);
--body-encoder alone keeps our heart encoder. With --heart-tuned and --body-encoder, the last layers of the
three body encoders are trained (analysis/archive/analysis/body_tune.py, which compares); with --lora, adapters of that rank
are trained in those layers instead.

--exclude-overlap trains `fusion_pre` alone with overlapping windows of a session left out of the
negatives; --schedule trains it with a warmup, a cosine and a stronger weight decay. analysis/representation/negatives.py
compares both, with the choice made in an inner loop.

--jepa --jepa-lag N trains the JEPA with the body windows N s after the brain window (analysis/representation/variants.py,
`lagged`), in the training and at prediction; analysis/experiments/jepa_lag.py compares.

--jepa --jepa-regulariser vicreg|sigreg trains the JEPA with a term against collapse at every step
(analysis/representation/jepa.py); analysis/archive/analysis/jepa_reg.py compares.

--epochs trains the alignment for another number of epochs than analysis/representation/align.py (40); the seed
files then go next to another output file, and analysis/representation/longer.py compares the two sets.
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
sys.path.insert(0, str(ROOT))
import confirm  # noqa: E402
import decode  # noqa: E402
import pretrain  # noqa: E402
import variants  # noqa: E402
from align import EPOCHS, load_session  # noqa: E402
from fusion import _stats  # noqa: E402

MODELS = ("fusion", "fusion_pre")
NEW_SEEDS = (1, 2, 3, 4, 5)


def _balanced(stats: np.ndarray, rows: np.ndarray) -> np.ndarray:
    tp, pos, tn, neg = (stats[k][rows].sum(axis=-1) for k in range(4))
    with np.errstate(invalid="ignore", divide="ignore"):
        return 0.5 * (tp / pos + tn / neg)


def summarise(runs: dict[int, dict], n_boot: int = 2000, seed: int = 0) -> dict:
    """Per seed and over the seeds: balanced accuracy of both models and their difference (see the module docstring)."""
    ids = sorted(set().union(*(set(r["who"]) for r in runs.values())))
    code = {p: i for i, p in enumerate(ids)}
    draws = np.random.default_rng(seed).integers(0, len(ids), (n_boot, len(ids)))
    everybody = np.arange(len(ids))
    per_seed, boot, levels = {}, [], {m: [] for m in MODELS}
    for k, r in sorted(runs.items()):
        codes = np.array([code[p] for p in r["who"]])
        a, b = (_stats(r["y"], r[m], codes, len(ids)) for m in (MODELS[1], MODELS[0]))
        d = _balanced(a, draws) - _balanced(b, draws)
        boot.append(d)
        levels[MODELS[0]].append(_balanced(b, draws)), levels[MODELS[1]].append(_balanced(a, draws))
        per_seed[str(k)] = {MODELS[0]: float(_balanced(b, everybody)), MODELS[1]: float(_balanced(a, everybody)),
                            "difference": float(_balanced(a, everybody) - _balanced(b, everybody)),
                            "ci": [float(q) for q in np.nanpercentile(d, [2.5, 97.5])], "n_trials": int(len(r["y"]))}
    diffs = [v["difference"] for v in per_seed.values()]
    ci = [float(q) for q in np.nanpercentile(np.mean(boot, axis=0), [2.5, 97.5])]
    return {"seeds": sorted(runs), "per_seed": per_seed, "n_participants": len(ids),
            "mean": {m: float(np.mean([v[m] for v in per_seed.values()])) for m in MODELS},
            "mean_ci": {m: [float(q) for q in np.nanpercentile(np.mean(v, axis=0), [2.5, 97.5])] for m, v in levels.items()},
            "mean_difference": float(np.mean(diffs)), "ci": ci, "n_seeds_positive": int(np.sum(np.array(diffs) > 0)),
            "rule": {"text": "the gain holds only if the mean over the new seeds of fusion_pre minus fusion is "
                             "positive and its interval excludes zero",
                     "the_gain_holds": bool(ci[0] > 0)}}


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--sessions", required=True)
    p.add_argument("--extra", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=list(NEW_SEEDS))
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--isc", action="store_true", help="fusion_pre only, with the inter-subject term")
    p.add_argument("--embeddings", action="store_true", help="fusion_pre only, the inputs of its regression kept")
    p.add_argument("--variant", choices=variants.NAMES, help="fusion_pre only, with a change of analysis/representation/variants.py")
    p.add_argument("--heart-encoder", help="fusion_pre only, folder of the embeddings of analysis/representation/heart_encoder.py")
    p.add_argument("--heart-tuned", help="with --heart-encoder and --weights: folder of analysis/archive/analysis/heart_tune.py cache")
    p.add_argument("--weights", help="folder of the weights of the pre-trained heart encoder")
    p.add_argument("--body-encoder", help="folder of the weights of analysis/representation/body_encoders.py; alone, the heart stays ours")
    p.add_argument("--lora", type=int, default=0, help="with --heart-tuned and --body-encoder: adapters of this rank")
    p.add_argument("--pre-external", help="fusion_pre only, sessions of an external dataset added to its alignment "
                                          "(the folder of analysis/archive/analysis/pavlov.py or analysis/archive/analysis/bbbd.py)")
    p.add_argument("--sigmoid", action="store_true",
                   help="fusion_pre only, the sigmoid loss of SigLIP (analysis/representation/negatives.py)")
    p.add_argument("--cross-session", action="store_true",
                   help="fusion_pre only, negatives from all the sessions of the batch, not the same video\n(analysis/representation/negatives.py)")
    p.add_argument("--schedule", action="store_true",
                   help="fusion_pre only, warmup then cosine and a stronger weight decay (analysis/representation/negatives.py)")
    p.add_argument("--exclude-overlap", action="store_true",
                   help="fusion_pre only, overlapping windows are not negatives (analysis/representation/negatives.py)")
    p.add_argument("--labelled-extra", action="store_true", help="with --embeddings: keep the inputs of the exploration trials")
    p.add_argument("--transductive", action="store_true", help="fusion_pre only: the alignment also sees the test participants' recordings")
    p.add_argument("--tta", action="store_true", help="fusion_pre only: embeddings averaged over windows moved by -2, -1, +1, +2 s")
    p.add_argument("--peak-end", action="store_true", help="fusion_pre only: mean of the maximum over windows moved by 0, +2, +4 s and of the +4 s one")
    p.add_argument("--peak-views", action="store_true", help="with --embeddings: keep the embeddings of the windows moved by -2, +2, +4, +6 s")
    p.add_argument("--jepa", action="store_true", help="fusion_pre only, with --embeddings: the joint-embedding "
                                                        "predictive objective of analysis/representation/jepa.py (forty-second test)")
    p.add_argument("--jepa-variance", action="store_true", help="with --jepa: VICReg's variance term added (the fallback)")
    p.add_argument("--hybrid", action="store_true", help="with --jepa: the contrastive loss of fusion added (forty-fourth test)")
    p.add_argument("--jepa-regulariser", choices=("vicreg", "sigreg"), help="with --jepa: a term against collapse at "
                                                                            "every step (forty-sixth test, analysis/archive/analysis/jepa_reg.py)")
    p.add_argument("--fusion-lag", type=int, default=0, help="with --variant lag: this lag in s instead of "
                                                             "analysis/representation/variants.py LAG (fiftieth test, 6 s)")
    p.add_argument("--jepa-lag", type=int, default=0, help="with --jepa: the body read this many seconds after the brain, "
                                                           "in the JEPA and at prediction (forty-fifth test, analysis/experiments/jepa_lag.py)")
    p.add_argument("--jepa-lags", nargs=3, metavar="MODALITY=S", help="with --jepa: one lag per body modality, "
                   "heart=S resp=S eda=S (forty-ninth test, analysis/archive/analysis/jepa_lag_body.py)")
    p.add_argument("--participants", default=str(ROOT / "data" / "participants_train.csv"))
    a = p.parse_args(argv)
    assert not a.fusion_lag or a.variant == "lag", "--fusion-lag goes with --variant lag"
    if a.jepa_lags:
        lags = {k: int(v) for k, v in (item.split("=", 1) for item in a.jepa_lags)}
        assert set(lags) == {"heart", "resp", "eda"} and not a.jepa_lag, "--jepa-lags: heart=S resp=S eda=S, without --jepa-lag"
        a.jepa_lag = lags
    assert not a.jepa or (a.embeddings and not (a.variant or a.heart_encoder or a.body_encoder or a.isc or a.sigmoid
                                                 or a.cross_session or a.schedule or a.exclude_overlap or a.pre_external)),         "--jepa goes with --embeddings alone"
    assert not a.jepa_variance or a.jepa, "--jepa-variance needs --jepa"
    assert not a.hybrid or a.jepa, "--hybrid needs --jepa"
    assert not a.jepa_lag or (a.jepa and not a.hybrid and not a.jepa_variance), "--jepa-lag goes with --jepa alone"
    assert not a.jepa_regulariser or (a.jepa and not (a.hybrid or a.jepa_variance or a.jepa_lag)),         "--jepa-regulariser goes with --jepa alone"
    assert not a.body_encoder or not a.variant, "--body-encoder does not go with --variant"
    assert not a.heart_tuned or (a.heart_encoder and a.weights and not a.variant), "--heart-tuned needs --heart-encoder and --weights"
    assert not a.lora or (a.heart_tuned and a.body_encoder), "--lora needs --heart-tuned and --body-encoder"
    alone = (a.transductive or a.tta or a.peak_end or a.peak_views or a.isc or a.embeddings or bool(a.variant) or bool(a.heart_encoder) or bool(a.body_encoder)
             or a.exclude_overlap or a.schedule or a.cross_session
             or a.sigmoid or bool(a.pre_external))
    assert not a.sigmoid or not (a.cross_session or a.schedule or a.exclude_overlap or a.variant
                                 or a.heart_encoder or a.body_encoder or a.isc), "--sigmoid is tested apart"
    assert not a.cross_session or not (a.schedule or a.exclude_overlap or a.variant or a.isc or a.heart_tuned
                                       or bool(a.heart_encoder) != bool(a.body_encoder)), \
        "--cross-session goes alone, or with --heart-encoder and --body-encoder (the combined candidate)"
    assert not a.schedule or not (a.exclude_overlap or a.variant or a.heart_encoder or a.body_encoder or a.isc), \
        "--schedule is tested apart"
    assert not a.exclude_overlap or not (a.variant or a.heart_encoder or a.body_encoder or a.isc), \
        "--exclude-overlap is tested apart"
    trainer = None
    if a.variant in ("own", "robust"):
        def trainer(data, epochs, rng):
            return variants.train_variant(data, epochs, rng, a.variant)
    if a.jepa:
        import jepa
        trainer = jepa.trainer(variance=a.jepa_variance, hybrid=a.hybrid, regulariser=a.jepa_regulariser)
    cache = Path(a.out).with_suffix("")
    cache.mkdir(parents=True, exist_ok=True)
    todo = [k for k in a.seeds if not (cache / f"seed{k}.npz").exists()]
    if todo:
        folder = Path(a.sessions) / "sessions"
        trials, _ = decode.prepare(a.sessions, a.split, a.participants)
        ecg_ok = confirm.session_ecg_ok(folder)
        sessions = [load_session(folder, stem, tr) for stem, tr in trials.groupby("session") if ecg_ok.get(stem, False)]
        sessions = [s for s in sessions if s is not None]
        allowed = set(json.loads(Path(a.split).read_text())["exploration"])
        extra = [s for s in pretrain.load_extra(Path(a.extra) / "sessions") if s["pid"] in allowed]
        print(f"{len(sessions)} sessions, {len(extra)} extra sessions", flush=True)
        pre_external = pretrain.load_external(Path(a.pre_external) / "sessions") if a.pre_external else []
        if a.pre_external:
            print(f"{len(pre_external)} external sessions", flush=True)
        if a.heart_tuned:
            sys.path.insert(0, str(ROOT / "analysis" / "archive" / "analysis"))   # fine-tuned encoders, tested, not kept
            try:                                   # analysis/archive/ is kept at the git tag archive-2026-11-28
                import heart_tune
            except ImportError:
                raise SystemExit("--heart-tuned needs analysis/archive/: git checkout archive-2026-11-28 -- analysis/archive")
            from heart_encoder import load_model
            n = [heart_tune.attach(group, a.heart_encoder, a.heart_tuned) for group in (sessions, extra)]
            print(f"{n[0]} and {n[1]} of them have a trace", flush=True)
            trainer = heart_tune.trainer(load_model(a.weights).encoder.layers[-heart_tune.LAYERS:])
        elif a.heart_encoder:
            from heart_encoder import attach
            print(f"{attach(sessions, a.heart_encoder)} and {attach(extra, a.heart_encoder)} of them have a trace",
                  flush=True)
        if a.body_encoder:
            import body_encoders
            from align import DEVICE
            embed = body_encoders.embedder(body_encoders.load_model(a.body_encoder, DEVICE), DEVICE)
            body_encoders.attach(sessions, embed), body_encoders.attach(extra, embed)
            print("respiration and skin embedded", flush=True)
            if a.heart_tuned:
                import body_tune
                trainer = body_tune.trainer(load_model(a.weights).encoder.layers[-heart_tune.LAYERS:],
                                            body_encoders.load_model(a.body_encoder), a.lora)
        labelled = None
        if a.labelled_extra:
            import negatives
            labelled = negatives.labelled_extra(a.extra, a.split, a.participants)
            if a.heart_encoder:
                from heart_encoder import attach as attach_heart
                attach_heart(labelled[1], a.heart_encoder)
            if a.body_encoder:
                body_encoders.attach(labelled[1], embed)
            print(f"{len(labelled[1])} rated exploration sessions", flush=True)
        for k in todo:
            keep = {}
            pretrain.run(trials, sessions, extra, seed=k, names=MODELS[1:] if alone else MODELS, n_boot=200,
                         keep=keep, epochs=a.epochs, isc=a.isc, keep_embeddings=a.embeddings, trainer=trainer,
                         exclude_overlap=a.exclude_overlap, schedule=a.schedule,
                         cross_session=a.cross_session, sigmoid=a.sigmoid,
                         pre_external=pre_external, keep_views=a.peak_views, tta=(-2, 2, 4, 6) if a.peak_views else (2, 4) if a.peak_end else (-2, -1, 1, 2) if a.tta else (), peak_end=a.peak_end, transductive=a.transductive, labelled=labelled,
                         lag=a.jepa_lag or ((a.fusion_lag or variants.LAG) if a.variant == "lag" else 0), pretrained_heart=("body_tuned" if a.heart_tuned and a.body_encoder else "tuned" if a.heart_tuned else
                                           "body" if a.body_encoder and a.heart_encoder else
                                           "general" if a.body_encoder else bool(a.heart_encoder)))
            with open(cache / f"seed{k}.npz.tmp", "wb") as f:
                np.savez_compressed(f, **{n: np.asarray(v, dtype=str if n in ("who", "x_who") else "float32" if n.startswith("emb_")
                                                          else float) for n, v in keep.items()})
            (cache / f"seed{k}.npz.tmp").replace(cache / f"seed{k}.npz")
            if a.jepa:
                stats = jepa.COLLAPSE[-pretrain.K_FOLDS:]
                (cache / f"seed{k}.collapse.json").write_text(json.dumps(
                    {"spread_per_fold": stats, "level": jepa.COLLAPSE_LEVEL, "collapsed": jepa.collapsed(stats)}, indent=1))
                print(f"seed {k} collapsed: {jepa.collapsed(stats)}", flush=True)
            print(f"seed {k} done", flush=True)
    if alone:
        print(f"seed files in {cache}")
        return
    runs = {}
    for k in a.seeds:
        with np.load(cache / f"seed{k}.npz", allow_pickle=False) as d:
            runs[k] = {n: d[n] for n in d.files}
    results = {"code_version": confirm.code_version(), "status": "complete", "exploratory": True, "models": list(MODELS),
               "epochs": a.epochs, **summarise(runs)}
    Path(a.out).write_text(json.dumps(confirm._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
