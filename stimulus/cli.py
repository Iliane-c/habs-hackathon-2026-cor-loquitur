"""Command line of the stimulus module: python -m stimulus <step> [options].

Steps (each writes into --out, default out/stimulus/, with a <step>.manifest.json):
    audit      on-screen duration of the clips, from the session metadata found under --data
    features   low-level features of every clip           -> clip_features.csv
    embed      CLIP embedding of every clip (needs torch)  -> clip_embeddings.npz
    expect     expected versus felt emotion               -> trial_expectation.csv, expectation.json
    predict    Q1: clip content -> clip arousal, unseen themes, and beyond the theme
                                                         -> stimulus_q1.json, clip_predictions.csv
    plot       figure of Q1 from the outputs of predict    -> stimulus_q1.png
    personal   Q3: clip part vs personal part of arousal, on a per-trial table of the team
                                                         -> q3_personal_<clip part>.json
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from stimulus import audio, audit, expectation, features, models, personal, semantic, targets
from stimulus.config import Config
from stimulus.tables import (REPO, load_labels, load_split, load_videos, rated, write_csv, write_json,
                             write_manifest)

log = logging.getLogger("stimulus")
DEFAULT_CONFIG = REPO / "analysis" / "config" / "stimulus_v1.json"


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


def _themes(clips, a, cfg: Config) -> pd.Series:
    """The group of each clip (cfg.group_by column of videos.csv), in the order of `clips`."""
    videos = load_videos(a.data).set_index("video")
    if cfg.group_by not in videos:
        raise SystemExit(f"videos.csv has no column {cfg.group_by!r} to group the folds by")
    return videos.loc[clips, cfg.group_by].fillna("none").astype(str)


def run_predict(a, cfg: Config) -> None:
    """Q1 in two parts, both written before the run.

    unseen_themes (primary): whole themes are held out, so the model predicts the arousal of a
        kind of clip it has never seen; cfg.primary_set answers Q1, the other sets are secondary,
        and all are Holm-corrected together.
    beyond_theme (secondary): clips are held out one by one; does the content of cfg.primary_set
        add to knowing the clip's theme? Paired bootstrap of r(theme + content) - r(theme).
    """
    split = load_split(a.split)
    labels = rated(load_labels(a.data), cfg.rating)
    fit = targets.clip_targets(labels, split[cfg.fit_subset], cfg.rating, cfg.center_ratings, cfg.min_raters)
    ev = targets.clip_targets(labels, split[cfg.eval_subset], cfg.rating, cfg.center_ratings, cfg.min_raters)
    sets = _available_sets(a)
    if not sets:
        raise SystemExit("run `features` (and optionally `embed`) first")
    if cfg.primary_set not in sets:
        raise SystemExit(f"the primary feature set {cfg.primary_set!r} needs `features` and `embed` first")
    clips = fit.index.intersection(ev.index)
    if "lowlevel" in sets:
        f = pd.read_csv(a.out / "clip_features.csv").set_index("video")
        clips = clips.intersection(f.index[f[features.FEATURES].notna().all(axis=1)])
    if "semantic" in sets:
        clips = clips.intersection(semantic.load_embeddings(a.out / "clip_embeddings.npz").index)
    clips = clips.sort_values()
    themes = _themes(clips, a, cfg)
    y_fit, y_eval = fit.loc[clips, "target"].to_numpy(), ev.loc[clips, "target"].to_numpy()
    result = {"question": "Q1: does clip content predict clip arousal for unseen themes and unseen raters?",
              "decision_rule": f"primary set {cfg.primary_set!r}, themes held out: 95 % bootstrap interval "
                               "of r above 0 and Holm-corrected permutation p < 0.05",
              "fit_subset": cfg.fit_subset, "eval_subset": cfg.eval_subset, "n_clips": int(len(clips)),
              "n_themes": int(themes.nunique()), "group_by": cfg.group_by, "primary_set": cfg.primary_set,
              "human_benchmark": targets.rater_agreement(fit.loc[clips], ev.loc[clips]), "feature_sets": {}}
    preds = pd.DataFrame({"video": clips, "theme": themes.to_numpy(), "target_fit": y_fit, "target_eval": y_eval})

    # Primary: whole themes held out
    for name in sets:
        res = models.evaluate(_design(name, clips, a), y_fit, y_eval, cfg, groups=themes.to_numpy())
        preds[f"pred_{name}"] = res.pop("prediction")
        result["feature_sets"][name] = res
    adjusted = models.holm({k: v["p_perm"] for k, v in result["feature_sets"].items()})
    for name, res in result["feature_sets"].items():
        res["p_holm"] = adjusted[name]
        res["supported"] = models.decide(res, "p_holm")
        res["role"] = "primary" if name == cfg.primary_set else "secondary"
        log.info("Q1 unseen themes %-8s r=%.3f [%.3f, %.3f] p_holm=%.3g", name, res["r"], *res["ci"], res["p_holm"])
    result["q1_supported"] = result["feature_sets"][cfg.primary_set]["supported"]
    if {"lowlevel", "semantic"} <= set(sets):
        result["semantic_minus_lowlevel"] = models.compare(preds.pred_semantic.to_numpy(), preds.pred_lowlevel.to_numpy(),
                                                           y_eval, cfg.n_boot, cfg.seed)

    # Secondary: does content add to the theme, clips held out one by one
    theme_x = pd.get_dummies(themes).to_numpy(float)
    by_theme = models.out_of_fold(theme_x, y_fit, cfg)
    with_content = models.out_of_fold(np.hstack([theme_x, _design(cfg.primary_set, clips, a)]), y_fit, cfg)
    diff = models.compare(with_content, by_theme, y_eval, cfg.n_boot, cfg.seed)
    result["beyond_theme"] = {"feature_set": cfg.primary_set, "r_theme": models._r(by_theme, y_eval),
                              "r_theme_plus_content": models._r(with_content, y_eval), **diff,
                              "supported": bool(diff["ci"][0] > 0),
                              "decision_rule": "95 % paired-bootstrap interval of the difference above 0"}
    preds["pred_theme"], preds["pred_theme_plus_content"] = by_theme, with_content
    log.info("Q1 beyond theme: r %.3f -> %.3f, difference %.3f [%.3f, %.3f]", result["beyond_theme"]["r_theme"],
             result["beyond_theme"]["r_theme_plus_content"], diff["difference"], *diff["ci"])

    write_csv(preds, a.out / "clip_predictions.csv")
    write_json(result, a.out / "stimulus_q1.json")
    write_manifest(a.out, "predict", cfg, {"data": a.data, "split": a.split})


def run_plot(a, cfg: Config) -> None:
    """Figure of Q1 from the outputs of `predict` (no recomputation)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    q1 = json.loads((a.out / "stimulus_q1.json").read_text(encoding="utf-8"))
    preds = pd.read_csv(a.out / "clip_predictions.csv")
    primary, human = q1["primary_set"], q1["human_benchmark"]["pearson"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1, 1.25]})

    x, y = preds[f"pred_{primary}"], preds.target_eval
    left.scatter(x, y, s=12, alpha=0.6, color="#3b6ea5", edgecolor="none")
    lim = [min(x.min(), y.min()) - 0.2, max(x.max(), y.max()) + 0.2]
    left.plot(lim, lim, color="grey", lw=0.8, ls="--")
    left.set(xlim=lim, ylim=lim, xlabel="Predicted from content (themes never seen in training)",
             ylabel="Observed (other raters), centred", title=f"A  Clip arousal, r = {q1['feature_sets'][primary]['r']:.2f}")

    sets = q1["feature_sets"]
    bt = q1["beyond_theme"]
    rows = [("Low-level", sets.get("lowlevel")), ("CLIP", sets.get("semantic")), ("Low-level + CLIP", sets.get("both"))]
    names = [n for n, r in rows if r] + ["Theme only*", "Theme + content*"]
    values = [r["r"] for n, r in rows if r] + [bt["r_theme"], bt["r_theme_plus_content"]]
    n_blue = len(names) - 2
    errors = np.array([[r["r"] - r["ci"][0], r["ci"][1] - r["r"]] for n, r in rows if r]).T
    pos = np.arange(len(names))
    right.barh(pos[:n_blue], values[:n_blue], xerr=errors, color="#3b6ea5", capsize=3)
    right.barh(pos[n_blue:], values[n_blue:], color="#b0b0b0")
    right.axvline(human, color="#c0392b", lw=1.2, label=f"Raters vs raters, r = {human:.2f}")
    right.legend(loc="upper right", fontsize=8, frameon=False)
    right.set(yticks=pos, yticklabels=names, xlim=(0, 1), xlabel="Correlation with the evaluation raters' clip means",
              title="B  What predicts how arousing a clip is")
    right.invert_yaxis()
    fig.text(0.01, 0.01, f"{q1['n_clips']} clips, {q1['n_themes']} themes. Blue: whole themes held out (95 % CI). "
             "*Grey: clips held out one by one, their theme seen in training.", fontsize=7, color="grey")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(a.out / "stimulus_q1.png", dpi=200)
    plt.close(fig)
    log.info("figure -> %s", a.out / "stimulus_q1.png")


def run_personal(a, cfg: Config) -> None:
    """Q3 on a per-trial table of the team (see stimulus/personal.py for the design and the rule)."""
    if a.sessions is None and (a.trials is None or not a.signals):
        raise SystemExit("personal needs --sessions <team folder>, or --trials <per-trial csv> and --signals")
    split = load_split(a.split)
    labels = rated(load_labels(a.data), cfg.rating)
    if a.sessions is not None:                   # the team's tables, signals and exclusions
        trials = personal.team_trials(a.sessions, split, a.data / "participants_train.csv")
        if cfg.rating not in trials and cfg.rating == "rating_arousal":
            trials = trials.rename(columns={"arousal": cfg.rating})
        signals = [s.strip() for s in a.signals.split(",")] if a.signals else list(personal.TEAM_SIGNALS)
    else:
        trials = pd.read_csv(a.trials).rename(columns={"marker": "start_marker"})
        signals = [s.strip() for s in a.signals.split(",")]
    missing = [c for c in ["participant_id"] + signals if c not in trials]
    if missing:
        raise SystemExit(f"columns missing from the trials: {missing}")
    needed = [c for c in ("video", cfg.rating) if c not in trials]
    if needed:                                   # take video and rating from the labels
        if not set(personal.KEYS) <= set(trials):
            raise SystemExit(f"the trials lack {needed} and the keys {personal.KEYS} to join the labels")
        trials = trials.merge(labels[personal.KEYS + needed], on=personal.KEYS, how="inner")
    trials = trials[trials.participant_id.isin(set(split[cfg.eval_subset]))]
    if a.clip_part == "raters":
        fit = targets.clip_targets(labels, split[cfg.fit_subset], cfg.rating, cfg.center_ratings, cfg.min_raters)
        clip = fit.target
    else:
        pred = pd.read_csv(a.out / "clip_predictions.csv").set_index("video")
        clip = pred[f"pred_{cfg.primary_set}"]
    d = personal.decompose(trials, clip, cfg.rating)
    covariates = personal.LOWLEVEL if a.lowlevel else ()
    if a.lowlevel:
        d = personal.add_lowlevel(d, a.out)
    result = {"question": "Q3: do signals follow the clip's part of arousal or the person's own part?",
              "clip_part": a.clip_part, "order_covariate": a.order, "primary_signal": signals[0],
              "eval_subset": cfg.eval_subset, "n_boot": cfg.n_boot,
              "lowlevel_covariates": list(covariates),
              "signals": personal.analyse(d, signals, signals[0], a.order, cfg.n_boot, cfg.seed, covariates)}
    name = f"q3_personal_{a.clip_part}" + ("_order" if a.order else "") + ("_lowlevel" if a.lowlevel else "")
    write_json(result, a.out / f"{name}.json")
    write_manifest(a.out, "personal", cfg, {"data": a.data, "trials": a.trials or a.sessions, "split": a.split},
                   {"signals": signals, "clip_part": a.clip_part, "order": a.order})
    for sig, r in result["signals"].items():
        log.info("Q3 %-12s clip %+.3f [%+.3f, %+.3f]  personal %+.3f [%+.3f, %+.3f]  (%d trials)", sig,
                 r["clip"]["slope"], *r["clip"]["ci"], r["personal"]["slope"], *r["personal"]["ci"], r["n_trials"])


def run_audio(a, cfg: Config) -> None:
    """Q1b input: seven sound features per clip over the analysed window (stimulus/audio.py)."""
    table = audio.extract_all(load_videos(a.data), a.data, cfg)
    write_csv(table, a.out / "clip_audio.csv")
    ok = table[table.error == ""]
    write_manifest(a.out, "audio", cfg, {"data": a.data},
                   {"n_clips": len(table), "n_failed": int((table.error != "").sum()),
                    "n_without_soundtrack": int((~ok.has_audio.astype(bool)).sum())})
    log.info("audio: %d clips, %d failed, %d without soundtrack", len(table), int((table.error != "").sum()),
             int((~ok.has_audio.astype(bool)).sum()))


def run_probe(a, cfg: Config) -> None:
    """Q1c input: the zero-shot score of each clip, from its CLIP embedding and the frozen texts."""
    images = semantic.load_embeddings(a.out / "clip_embeddings.npz")
    encoder = semantic.ClipEncoder(a.model or cfg.clip_model)
    high = encoder.encode_text([cfg.prompt_template.format(t) for t in cfg.prompts_high])
    low = encoder.encode_text([cfg.prompt_template.format(t) for t in cfg.prompts_low])
    scores = semantic.zero_shot_scores(images, high, low)
    write_csv(scores.rename_axis("video").reset_index(), a.out / "clip_zeroshot.csv")
    write_manifest(a.out, "probe", cfg, {"embeddings": a.out / "clip_embeddings.npz"},
                   {"model": encoder.name, "n_clips": int(len(scores))})
    log.info("zero-shot scores: %d clips", len(scores))


def run_q1bc(a, cfg: Config) -> None:
    """Q1b (sound) and Q1c (zero-shot probe), on the clips, targets, folds and seeds of Q1.

    Rules, written on 19 Nov 2026 before any code (stimulus/README.md):
      Q1b  sound adds to image and meaning if the 95 % paired-bootstrap interval of
           r(both + audio) - r(both) is above 0; `audio` alone is reported with its interval and p.
      Q1c  the model knows what arouses people if r(zero-shot score, evaluation raters) has a 95 %
           bootstrap interval above 0 and a permutation p < 0.05.
      The p of `audio` and of the zero-shot score are Holm-corrected together.
    """
    split = load_split(a.split)
    labels = rated(load_labels(a.data), cfg.rating)
    fit = targets.clip_targets(labels, split[cfg.fit_subset], cfg.rating, cfg.center_ratings, cfg.min_raters)
    ev = targets.clip_targets(labels, split[cfg.eval_subset], cfg.rating, cfg.center_ratings, cfg.min_raters)
    f = pd.read_csv(a.out / "clip_features.csv").set_index("video")
    s = pd.read_csv(a.out / "clip_audio.csv").set_index("video")
    zs = pd.read_csv(a.out / "clip_zeroshot.csv").set_index("video").zero_shot
    clips = fit.index.intersection(ev.index)
    q1_clips = clips.intersection(f.index[f[features.FEATURES].notna().all(axis=1)])
    q1_clips = q1_clips.intersection(semantic.load_embeddings(a.out / "clip_embeddings.npz").index).sort_values()
    clips = q1_clips.intersection(s.index[s[audio.AUDIO_FEATURES].notna().all(axis=1)]).intersection(zs.index)
    clips = clips.sort_values()
    themes = _themes(clips, a, cfg).to_numpy()
    y_fit, y_eval = fit.loc[clips, "target"].to_numpy(), ev.loc[clips, "target"].to_numpy()
    x_audio = s.loc[clips, audio.AUDIO_FEATURES].to_numpy(float)
    x_both = _design("both", clips, a)

    res_audio = models.evaluate(x_audio, y_fit, y_eval, cfg, groups=themes)
    pred_audio = res_audio.pop("prediction")
    pred_both = models.out_of_fold(x_both, y_fit, cfg, groups=themes)
    pred_both_audio = models.out_of_fold(np.hstack([x_both, x_audio]), y_fit, cfg, groups=themes)
    added = models.compare(pred_both_audio, pred_both, y_eval, cfg.n_boot, cfg.seed)

    score = zs.loc[clips].to_numpy(float)
    r_zs = models._r(score, y_eval)
    lo, hi = models.bootstrap_r(score, y_eval, cfg.n_boot, cfg.seed)
    rng = np.random.default_rng(cfg.seed + 1)
    null = np.array([models._r(rng.permutation(score), y_eval) for _ in range(cfg.n_perm)])
    zero_shot = {"r": r_zs, "ci": [lo, hi], "p_perm": float((1 + np.sum(null >= r_zs)) / (cfg.n_perm + 1)),
                 "spearman": float(pd.Series(score).corr(pd.Series(y_eval), method="spearman")),
                 "prompts_high": list(cfg.prompts_high), "prompts_low": list(cfg.prompts_low),
                 "template": cfg.prompt_template}
    adjusted = models.holm({"audio": res_audio["p_perm"], "zero_shot": zero_shot["p_perm"]})
    res_audio["p_holm"], zero_shot["p_holm"] = adjusted["audio"], adjusted["zero_shot"]
    res_audio["supported"] = models.decide(res_audio, "p_holm")
    zero_shot["supported"] = models.decide(zero_shot, "p_holm")

    result = {"questions": {"Q1b": "does the soundtrack add to image and meaning, for unseen themes?",
                            "Q1c": "does a vision-language model know what arouses people, with no training?"},
              "config_frozen_on": "2026-11-19", "n_clips": int(len(clips)), "n_clips_q1": int(len(q1_clips)),
              "n_themes": int(len(set(themes))),
              "n_without_soundtrack": int((~s.loc[clips, "has_audio"].astype(bool)).sum()),
              "q1b": {"audio_alone": res_audio,
                      "both": {"r": models._r(pred_both, y_eval)},
                      "both_audio": {"r": models._r(pred_both_audio, y_eval)},
                      "added_by_sound": {**added, "supported": bool(added["ci"][0] > 0)}},
              "q1c": {"zero_shot": zero_shot}}
    preds = pd.DataFrame({"video": clips, "target_eval": y_eval, "pred_audio": pred_audio, "pred_both": pred_both,
                          "pred_both_audio": pred_both_audio, "zero_shot": score})
    write_csv(preds, a.out / "clip_predictions_q1b.csv")
    write_json(result, a.out / "stimulus_q1b.json")
    write_manifest(a.out, "q1bc", cfg, {"data": a.data, "split": a.split})
    log.info("Q1b audio alone r=%.3f [%.3f, %.3f] p_holm=%.3g", res_audio["r"], *res_audio["ci"], res_audio["p_holm"])
    log.info("Q1b both %.3f -> both+audio %.3f, difference %.3f [%.3f, %.3f]", result["q1b"]["both"]["r"],
             result["q1b"]["both_audio"]["r"], added["difference"], *added["ci"])
    log.info("Q1c zero-shot r=%.3f [%.3f, %.3f] p_holm=%.3g", r_zs, lo, hi, zero_shot["p_holm"])


STEPS = {"audit": run_audit, "features": run_features, "embed": run_embed, "expect": run_expect,
         "predict": run_predict, "plot": run_plot,
         "audio": run_audio, "probe": run_probe, "q1bc": run_q1bc,
         "personal": run_personal}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m stimulus", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=[*STEPS, "all"])
    ap.add_argument("--data", type=Path, default=REPO / "data")
    ap.add_argument("--out", type=Path, default=REPO / "out" / "stimulus")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--split", type=Path, default=REPO / "analysis" / "config" / "split_v1.json")
    ap.add_argument("--model", help="CLIP model name (default: the config's clip_model)")
    ap.add_argument("--sessions", type=Path, help="personal: the team's folder holding sessions/ (e.g. out/confirmation)")
    ap.add_argument("--trials", type=Path, help="personal: a per-trial table (csv), instead of --sessions")
    ap.add_argument("--signals", help="personal: signal columns, the primary one first (e.g. exponent,hr_change)")
    ap.add_argument("--clip-part", choices=["raters", "content"], default="raters",
                    help="personal: clip part from other raters' means (default) or from content (Q1)")
    ap.add_argument("--order", help="personal: column of the trial's order in the session, as a covariate")
    ap.add_argument("--lowlevel", action="store_true",
                    help="personal (Q3c): add the clip's light, motion, cuts and loudness as covariates")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)
    cfg = Config.load(a.config) if a.config.exists() else Config()
    a.out.mkdir(parents=True, exist_ok=True)
    for step in (["features", "embed", "expect", "predict", "plot"] if a.step == "all" else [a.step]):
        STEPS[step](a, cfg)


if __name__ == "__main__":
    main()
