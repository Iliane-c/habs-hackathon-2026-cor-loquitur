"""Trains the alignment of the delivered members on several seeds and keeps their out-of-fold outputs.

    C="--sessions out/confirmation --extra out/exploration_v2 --split analysis/config/split_v1.json"
    python analysis/representation/pretrain_seeds.py $C --out out/confirmation/pretrain_seeds.json
    python analysis/representation/pretrain_seeds.py $C --embeddings --out out/confirmation/pretrain_seeds_gpu.json
    python analysis/representation/pretrain_seeds.py $C --embeddings --heart-encoder out/ecg_emb
        --body-encoder out/mantis --cross-session --out out/confirmation/pretrain_seeds_combined_emb.json
    python analysis/representation/pretrain_seeds.py $C --embeddings --jepa --epochs 160 --jepa-lag 6
        --out out/confirmation/pretrain_seeds_jepa160_lag6.json
    python analysis/representation/pretrain_seeds.py $C --embeddings --flow --epochs 160 --jepa-lag 6
        --out out/confirmation/pretrain_seeds_flow160_lag6.json
    python analysis/representation/pretrain_seeds.py $C --embeddings --flow --flow-readout --epochs 160 --jepa-lag 6
        --out out/confirmation/pretrain_seeds_flowread160_lag6.json
    python analysis/representation/pretrain_seeds.py $C --embeddings --flow --flow-contrast --epochs 160 --jepa-lag 6
        --out out/confirmation/pretrain_seeds_flowcon160_lag6.json
    # test 61: the same jepa and flow runs with --peak-end, out *_pe (and --seeds 6 7 8 9 10, out *_pe_new)

Every number here is exploratory (after the one-shot confirmatory analysis). Without an option, `fusion`
and `fusion_pre` (analysis/representation/pretrain.py) are trained with each seed and compared. Rule,
written before the run: the gain of `fusion_pre` holds only if the mean over the new seeds (1 to 5) of
`fusion_pre` minus `fusion` is positive and its interval excludes zero (participants resampled, the same
draw for every seed).

With an option, `fusion_pre` is trained alone and no summary is written: --embeddings keeps the input
of its regression in every fold (the fusion member of analysis/representation/stack.py); --heart-encoder
and --body-encoder give the body as the outputs of the frozen pre-trained encoders, with --cross-session
negatives (the body member); --jepa trains the predictive member (analysis/representation/jepa.py), with
--flow trains the flow member (analysis/representation/flow.py) the same way; --jepa-lag (with either) reads
its body windows that many seconds after the brain; --labelled-extra also keeps the
inputs of the exploration trials; --epochs changes the length of the alignment (40 by default).

One file per seed (target, participant and probabilities of the scored trials) is kept next to the
output, so that an interrupted run resumes; these files are never committed. The output holds no value
of a single participant or session.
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
import pretrain  # noqa: E402
from align import EPOCHS  # noqa: E402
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


def load_runs(folder: Path) -> dict[int, dict]:
    """The seed files of a run, by seed."""
    runs = {}
    for f in sorted(Path(folder).glob("seed*.npz")):
        with np.load(f, allow_pickle=False) as d:
            runs[int(f.stem.removeprefix("seed"))] = {n: d[n] for n in d.files}
    return runs


def options(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """The command line, checked."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--sessions", required=True)
    p.add_argument("--extra", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=list(NEW_SEEDS))
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--embeddings", action="store_true", help="fusion_pre only, the inputs of its regression kept")
    p.add_argument("--heart-encoder", help="with --body-encoder: folder of the embeddings of analysis/representation/heart_encoder.py")
    p.add_argument("--body-encoder", help="with --heart-encoder: folder of the weights of the general encoder (Mantis)")
    p.add_argument("--cross-session", action="store_true", help="with the encoders: negatives from all the sessions of the batch")
    p.add_argument("--labelled-extra", action="store_true", help="with --embeddings: keep the inputs of the exploration trials")
    p.add_argument("--jepa", action="store_true", help="with --embeddings: the predictive member (analysis/representation/jepa.py)")
    p.add_argument("--flow", action="store_true", help="with --embeddings: the flow member (analysis/representation/flow.py)")
    p.add_argument("--flow-readout", action="store_true", help="with --flow: logit-normal times and the velocity network read (test 59)")
    p.add_argument("--flow-contrast", action="store_true", help="with --flow: the fusion loss added (test 60)")
    p.add_argument("--jepa-lag", type=int, default=0, help="with --jepa or --flow: the body read this many seconds after the brain")
    p.add_argument("--peak-end", action="store_true", help="with --embeddings: also the peak-end inputs (test 61)")
    p.add_argument("--participants", default=str(ROOT / "data" / "participants_train.csv"))
    a = p.parse_args(argv)
    body = bool(a.heart_encoder or a.body_encoder)
    assert not body or (a.heart_encoder and a.body_encoder), "--heart-encoder and --body-encoder go together"
    assert not a.cross_session or body, "--cross-session goes with the encoders"
    assert not (a.jepa and a.flow), "--jepa and --flow are run apart"
    assert not (a.jepa or a.flow) or (a.embeddings and not body), "--jepa and --flow go with --embeddings alone"
    assert not a.flow_readout or a.flow, "--flow-readout needs --flow"
    assert not a.flow_contrast or a.flow, "--flow-contrast needs --flow"
    assert not a.jepa_lag or a.jepa or a.flow, "--jepa-lag needs --jepa or --flow"
    assert not a.labelled_extra or a.embeddings, "--labelled-extra needs --embeddings"
    assert not a.peak_end or (a.embeddings and not body and not a.labelled_extra), "--peak-end goes with --embeddings alone"
    return a


def main(argv: Sequence[str] | None = None) -> None:
    a = options(argv)
    body = bool(a.heart_encoder or a.body_encoder)
    alone = a.embeddings or body
    trainer = member = None
    if a.jepa or a.flow:
        import importlib
        member = importlib.import_module("jepa" if a.jepa else "flow")
        trainer = member.trainer(a.flow_readout, a.flow_contrast) if a.flow else member.trainer()
    cache = Path(a.out).with_suffix("")
    cache.mkdir(parents=True, exist_ok=True)
    todo = [k for k in a.seeds if not (cache / f"seed{k}.npz").exists()]
    if todo:
        trials, sessions, extra = pretrain.load(a.sessions, a.extra, a.split, a.participants)
        print(f"{len(sessions)} sessions, {len(extra)} extra sessions", flush=True)
        labelled = pretrain.labelled_extra(a.extra, a.split, a.participants) if a.labelled_extra else None
        if body:
            import body_encoders
            import heart_encoder
            from align import DEVICE
            embed = body_encoders.embedder(body_encoders.load_model(a.body_encoder, DEVICE), DEVICE)
            for group in (sessions, extra, *([labelled[1]] if labelled else [])):
                heart_encoder.attach(group, a.heart_encoder)
                body_encoders.attach(group, embed)
            print("heart, respiration and skin embedded", flush=True)
        for k in todo:
            keep = {}
            pretrain.run(trials, sessions, extra, seed=k, names=MODELS[1:] if alone else MODELS, n_boot=200,
                         keep=keep, epochs=a.epochs, keep_embeddings=a.embeddings, trainer=trainer, lag=a.jepa_lag,
                         body=body, cross_session=a.cross_session, labelled=labelled,
                         peak_end=a.peak_end)
            with open(cache / f"seed{k}.npz.tmp", "wb") as f:
                np.savez_compressed(f, **{n: np.asarray(v, dtype=str if n in ("who", "x_who") else "float32" if n.startswith("emb_")
                                                          else float) for n, v in keep.items()})
            (cache / f"seed{k}.npz.tmp").replace(cache / f"seed{k}.npz")
            if member is not None:
                stats = member.COLLAPSE[-pretrain.K_FOLDS:]
                (cache / f"seed{k}.collapse.json").write_text(json.dumps(
                    {"spread_per_fold": stats, "level": member.COLLAPSE_LEVEL, "collapsed": member.collapsed(stats)}, indent=1))
                print(f"seed {k} collapsed: {member.collapsed(stats)}", flush=True)
            print(f"seed {k} done", flush=True)
    if alone:
        print(f"seed files in {cache}")
        return
    runs = load_runs(cache)
    runs = {k: runs[k] for k in a.seeds}
    results = {"code_version": confirm.code_version(), "status": "complete", "exploratory": True, "models": list(MODELS),
               "epochs": a.epochs, **summarise(runs)}
    Path(a.out).write_text(json.dumps(confirm._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
