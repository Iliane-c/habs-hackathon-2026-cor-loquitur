"""Command line of the stimulus module: python -m stimulus <step> [options].

Steps (each writes into --out, default out/stimulus/, with a <step>.manifest.json):
    audit      on-screen duration of the clips, from the session metadata found under --data
    features   low-level features of every clip           -> clip_features.csv
    embed      CLIP embedding of every clip (needs torch)  -> clip_embeddings.npz
    expect     expected versus felt emotion               -> trial_expectation.csv, expectation.json
    predict    Q1: clip content -> clip arousal            -> stimulus_q1.json, clip_predictions.csv
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from stimulus import audit, expectation, features, models, semantic, targets
from stimulus.config import Config
from stimulus.tables import (REPO, load_labels, load_split, load_videos, rated, write_csv, write_json,
                             write_manifest)

log = logging.getLogger("stimulus")
DEFAULT_CONFIG = REPO / "config" / "stimulus_v1.json"


def run_audit(a, cfg: Config) -> None:
    files = sorted(Path(a.data).glob("PREPROCESSED/*/*_metadata.json")) or sorted(Path(a.data).glob("**/*_metadata.json"))
    if not files:
        raise SystemExit(f"no *_metadata.json under {a.data}")
    events = audit.presentation_events(files)
    table = audit.compare_with_files(events, load_videos(a.data))
    write_csv(table, a.out / "clip_presentation.csv")
    result = {"n_sessions": len(files), **audit.summary(table)}
    write_json(result, a.out / "audit.json")
    write_manifest(a.out, "audit", cfg, {"data": a.data, "n_metadata_files": len(files)})
    log.info("audit: %s", result)


def run_features(a, cfg: Config) -> None:
    table = features.extract_all(load_videos(a.data), a.data, cfg)
    write_csv(table, a.out / "clip_features.csv")
    failed = int((table.error != "").sum())
    write_manifest(a.out, "features", cfg, {"data": a.data}, {"n_clips": len(table), "n_failed": failed})
    log.info("features: %d clips, %d failed", len(table), failed)


def run_embed(a, cfg: Config) -> None:
    encoder = semantic.ClipEncoder(a.model or cfg.clip_model)
    names, matrix = semantic.embed_all(load_videos(a.data), a.data, encoder, cfg)
    semantic.save_embeddings(a.out / "clip_embeddings.npz", names, matrix, encoder.name)
    write_manifest(a.out, "embed", cfg, {"data": a.data}, {"model": encoder.name, "n_clips": len(names)})
    log.info("embeddings: %d clips, dimension %d", len(names), matrix.shape[1] if matrix.size else 0)


def run_expect(a, cfg: Config) -> None:
    table = expectation.congruence_table(rated(load_labels(a.data), cfg.rating), cfg.expected_source)
    if table.empty:
        raise SystemExit("no trial has both an expected and a reported emotion")
    write_csv(table, a.out / "trial_expectation.csv")
    result = {"n_trials": len(table), "n_participants": int(table.participant_id.nunique()),
              "sources": table.expected_emotion_source.value_counts().to_dict()
              if "expected_emotion_source" in table else {},
              "congruence": expectation.chance_rate(table, n_perm=200, seed=cfg.seed),
              "by_expected": expectation.summarise(table, "expected").to_dict("records"),
              "by_theme": expectation.summarise(table, "video_theme").to_dict("records")
              if "video_theme" in table else []}
    write_json(result, a.out / "expectation.json")
    write_manifest(a.out, "expect", cfg, {"data": a.data})
    c = result["congruence"]
    log.info("expect: %d trials; congruent %.3f vs chance %.3f (p=%.3g)", len(table), c["observed"],
             c["chance_mean"], c["p"])


FEATURE_SETS = ("lowlevel", "semantic", "both")


def _design(name: str, clips, a) -> np.ndarray:
    """Feature matrix of a feature set, rows in the order of `clips`."""
    parts = []
    if name in ("lowlevel", "both"):
        f = pd.read_csv(a.out / "clip_features.csv").set_index("video")
        parts.append(f.loc[clips, features.FEATURES].to_numpy(float))
    if name in ("semantic", "both"):
        parts.append(semantic.load_embeddings(a.out / "clip_embeddings.npz").loc[clips].to_numpy(float))
    return np.hstack(parts)


def _available_sets(a) -> list[str]:
    have_low = (a.out / "clip_features.csv").exists()
    have_sem = (a.out / "clip_embeddings.npz").exists()
    return [s for s, ok in (("lowlevel", have_low), ("semantic", have_sem), ("both", have_low and have_sem)) if ok]


def run_predict(a, cfg: Config) -> None:
    split = load_split(a.split)
    labels = rated(load_labels(a.data), cfg.rating)
    fit = targets.clip_targets(labels, split[cfg.fit_subset], cfg.rating, cfg.center_ratings, cfg.min_raters)
    ev = targets.clip_targets(labels, split[cfg.eval_subset], cfg.rating, cfg.center_ratings, cfg.min_raters)
    sets = _available_sets(a)
    if not sets:
        raise SystemExit("run `features` (and optionally `embed`) first")
    clips = fit.index.intersection(ev.index)
    if "lowlevel" in sets:
        f = pd.read_csv(a.out / "clip_features.csv").set_index("video")
        clips = clips.intersection(f.index[f[features.FEATURES].notna().all(axis=1)])
    if "semantic" in sets:
        clips = clips.intersection(semantic.load_embeddings(a.out / "clip_embeddings.npz").index)
    clips = clips.sort_values()
    y_fit, y_eval = fit.loc[clips, "target"].to_numpy(), ev.loc[clips, "target"].to_numpy()
    result = {"question": "Q1: does clip content predict clip arousal for unseen clips and unseen raters?",
              "decision_rule": "95 % bootstrap interval of r above 0 and permutation p < 0.05",
              "fit_subset": cfg.fit_subset, "eval_subset": cfg.eval_subset, "n_clips": int(len(clips)),
              "human_benchmark": targets.rater_agreement(fit.loc[clips], ev.loc[clips]), "feature_sets": {}}
    preds = pd.DataFrame({"video": clips, "target_fit": y_fit, "target_eval": y_eval})
    for name in sets:
        res = models.evaluate(_design(name, clips, a), y_fit, y_eval, cfg)
        preds[f"pred_{name}"] = res.pop("prediction")
        res["supported"] = models.decide(res)
        result["feature_sets"][name] = res
        log.info("Q1 %-8s r=%.3f [%.3f, %.3f] p=%.3g", name, res["r"], *res["ci"], res["p_perm"])
    if {"lowlevel", "semantic"} <= set(sets):
        result["semantic_minus_lowlevel"] = models.compare(preds.pred_semantic.to_numpy(), preds.pred_lowlevel.to_numpy(),
                                                           y_eval, cfg.n_boot, cfg.seed)
    write_csv(preds, a.out / "clip_predictions.csv")
    write_json(result, a.out / "stimulus_q1.json")
    write_manifest(a.out, "predict", cfg, {"data": a.data, "split": a.split})


STEPS = {"audit": run_audit, "features": run_features, "embed": run_embed, "expect": run_expect,
         "predict": run_predict}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m stimulus", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=[*STEPS, "all"])
    ap.add_argument("--data", type=Path, default=REPO / "data")
    ap.add_argument("--out", type=Path, default=REPO / "out" / "stimulus")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--split", type=Path, default=REPO / "config" / "split_v1.json")
    ap.add_argument("--model", help="CLIP model name (default: the config's clip_model)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)
    cfg = Config.load(a.config) if a.config.exists() else Config()
    a.out.mkdir(parents=True, exist_ok=True)
    for step in (["features", "embed", "expect", "predict"] if a.step == "all" else [a.step]):
        STEPS[step](a, cfg)


if __name__ == "__main__":
    main()
