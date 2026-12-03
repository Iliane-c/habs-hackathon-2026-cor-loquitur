"""Re-run the findings and draw the figures.

    python analysis/reproduce.py COMMAND [options]      COMMAND: hypotheses, model_findings, delivered_figures, secondary_metrics, summaries, figures, architecture

Each section below keeps the documentation of the file it came from (DOC_...), with its rule.
"""

import argparse
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import MaxNLocator
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [p for p in (str(ROOT), str(ROOT / "analysis")) if p not in sys.path]

import hypotheses  # noqa: E402
import readout  # noqa: E402
import representation  # noqa: E402
from representation import (centre_rows, scored_measures, load as load_sessions, load_runs as load,
                            _scored, position_of, sessions_of, summarise_stack as summarise, load_runs)  # noqa: E402


# ====================================================================================================
# hypotheses
# ====================================================================================================
DOC_HYPOTHESES = """Reproduce the hypotheses H1 to H3 and the replication of H1 on FACED, in one command.

    python analysis/reproduce.py hypotheses              # about half an hour on a laptop CPU
    python analysis/reproduce.py figures                 # draws analysis/figures/hypotheses.png among others

It needs the per-trial tables of the confirmation participants (out/confirmation, see the main README,
"Reproduce") and, for the replication, those of FACED (`python analysis/hypotheses.py faced extract --data <BIDS
copy of FACED> --out out/faced`; FACED: Chen et al. 2023, Scientific Data 10, 740, CC-BY-4.0). It
writes, in out/reproduce/ (git-ignored):

  hypotheses.json   H1, H1b, H2 and H3 with the "same video, other person" null (analysis/hypotheses.py confirm,
                    the confirmatory models frozen on 11 November 2026, 200 permutations, seed 0)
  faced.json        H1 on FACED, in raw and standardised units, and its combination with HABS
                    (analysis/hypotheses.py faced)

hypotheses.json lists the participants a model had to drop, as confirm always does; the figure and
the printed summary hold aggregate values only.
"""


O = ROOT / "out"


def main_hypotheses() -> None:
    p = argparse.ArgumentParser(description=DOC_HYPOTHESES.splitlines()[0])
    p.add_argument("--sessions", default=str(O / "confirmation"), help="folder holding sessions/ and sessions_clean/")
    p.add_argument("--split", default=str(ROOT / "analysis" / "config" / "split_v1.json"))
    p.add_argument("--faced", default=str(O / "faced"), help="output folder of analysis/hypotheses.py faced extract")
    p.add_argument("--participants", default=str(ROOT / "data" / "participants_train.csv"))
    p.add_argument("--out", default=str(O / "reproduce"))
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    hyp = out / "hypotheses.json"

    print("[1/2] H1 to H3 on the confirmation participants", flush=True)
    hypotheses.main_confirm(["--sessions", a.sessions, "--split", a.split, "--out", str(hyp), "--participants", a.participants])

    print("[2/2] H1 on FACED", flush=True)
    tables = sorted((Path(a.faced) / "sessions").glob("sub-*.csv.gz"))
    if not tables:
        print(f"no FACED table in {a.faced}/sessions: replication skipped")
    else:
        trials = pd.concat([pd.read_csv(t) for t in tables], ignore_index=True)
        habs = hypotheses.habs_h1(Path(a.sessions), Path(a.split), Path(a.participants), results=hyp)
        res = {"status": "complete", "n_tables": len(tables), **hypotheses.fit(trials, habs)}
        (out / "faced.json").write_text(json.dumps(hypotheses._json_safe(res), indent=1, allow_nan=False),
                                        encoding="utf-8")

    r = json.loads(hyp.read_text(encoding="utf-8"))
    h1, h3, null = r["h1"], r["h3"], r["cross_pair_null"]
    print(f"\nH1 beta = {h1['beta']['arousal_w']:+.4f} {h1['ci']['arousal_w']} (supported: {h1['supported']}); "
          f"H2 supported: {r['h2']['supported']}; H3 beta = {h3['beta']:+.4f} {h3['ci']}, "
          f"null p = {null['p']:.3f} (supported: {h3['supported']})")
    if (out / "faced.json").exists():
        f = json.loads((out / "faced.json").read_text(encoding="utf-8"))
        print(f"FACED, standardised: {f['primary']['standardised']['beta']:+.4f} "
              f"{f['primary']['standardised']['ci']} (decision: {f['decision']})")


# ====================================================================================================
# model_findings
# ====================================================================================================
DOC_MODEL_FINDINGS = """Reproduce the main findings of the arousal model, in one command.

    python analysis/reproduce.py model_findings            # about one hour on a laptop CPU
    python analysis/reproduce.py figures                   # the two figures of analysis/README.md

It needs the per-trial tables and the seed files (see analysis/README.md, "Before"). It writes, in
out/reproduce/ (git-ignored, aggregate values only):

  score.json, score_new.json   balanced accuracy of the delivered model and of its five members, on
                               participants never seen in training (analysis/representation.py stack), seeds 1-5 and 6-10
                               (under "jepa_models"; "jepa" is the delivered mean of five)

The three analyses below read the mean of the first four members (0.570 and 0.572; since the eye data
was withdrawn, the fifth, jepa, lowers the score, see model/MODEL_CARD.md):
  ceiling.json                 how much of a rating is predictable at all (analysis/readout.py ceiling)
  components.json              does the body read the arousal shared by everyone or the personal deviation?
                               (analysis/readout.py components)

Each analysis states its rule, written before its first run, in its own docstring.
"""


MODEL_FINDINGS_O = ROOT / "out" / "confirmation"


def main_model_findings() -> None:
    p = argparse.ArgumentParser(description=DOC_MODEL_FINDINGS.splitlines()[0])
    p.add_argument("--sessions", default=str(MODEL_FINDINGS_O))
    p.add_argument("--split", default=str(ROOT / "analysis" / "config" / "split_v1.json"))
    p.add_argument("--fusion", default=str(MODEL_FINDINGS_O / "pretrain_seeds_gpu"), help="fusion seed files, seeds 1-5")
    p.add_argument("--body", default=str(MODEL_FINDINGS_O / "pretrain_seeds_combined_emb"), help="body seed files, seeds 1-5")
    p.add_argument("--fusion-new", default=str(MODEL_FINDINGS_O / "pretrain_seeds_gpu_new"), help="seeds 6-10")
    p.add_argument("--body-new", default=str(MODEL_FINDINGS_O / "pretrain_seeds_combined_emb_new"), help="seeds 6-10")
    p.add_argument("--jepa", default=str(MODEL_FINDINGS_O / "pretrain_seeds_jepa160"), help="JEPA seed files, seeds 1-5 (the findings: without lag; delivered since 27 November: pretrain_seeds_jepa160_lag6)")
    p.add_argument("--jepa-new", default=str(MODEL_FINDINGS_O / "pretrain_seeds_jepa160_new"), help="seeds 6-10")
    p.add_argument("--out", default=str(ROOT / "out" / "reproduce"))
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    common = ["--sessions", a.sessions, "--split", a.split]
    for cache in ("position.proba.npy", "components_new.proba.npy"):
        (out / cache).unlink(missing_ok=True)      # never reuse probabilities of an earlier model

    for name, fusion, body, jepa in (("score", a.fusion, a.body, a.jepa),
                                     ("score_new", a.fusion_new, a.body_new, a.jepa_new)):
        print(f"[1/4] score of the delivered model ({name})", flush=True)
        representation.main_stack([*common, "--fusion", fusion, "--body", body, "--out", str(out / f"{name}.json"),
                    "--session-shift", "--trial-weights", "--position", "--jepa", jepa])

    print("[2/4] out-of-fold probabilities of the delivered model, reused below", flush=True)
    trials, sessions, _ = representation.load(a.sessions, str(ROOT / "out" / "exploration_v2"), a.split,
                                              str(ROOT / "data" / "participants_train.csv"))
    _, _, hand = representation.scored_measures(trials, sessions)
    keep = {}
    representation.summarise_stack(representation.load_runs(a.fusion), representation.load_runs(a.body), hand["measures"], keep=keep,
                    session=representation.sessions_of(trials, sessions), weigh_trials=True,
                    position=representation.position_of(trials, sessions))
    proba = out / "position.proba.npy"
    np.save(proba, keep["proba"]["position"])

    print("[3/4] ceiling of the score", flush=True)
    readout.main_ceiling([*common, "--fusion", a.fusion, "--body", a.body, "--out", str(out / "ceiling.json"),
                  "--proba", str(proba)])

    print("[4/4] shared or personal arousal", flush=True)
    readout.main_components([*common, "--seeds", f"{a.fusion},{a.body}", "--seeds-new", f"{a.fusion_new},{a.body_new}",
                     "--out", str(out / "components.json")])

    s, s2 = (json.loads((out / f).read_text(encoding="utf-8")) for f in ("score.json", "score_new.json"))
    c = json.loads((out / "components.json").read_text(encoding="utf-8"))
    print("\nDelivered model, balanced accuracy: "
          f"{s['jepa_models']['jepa']['balanced_accuracy']:.3f} (seeds 1-5), "
          f"{s2['jepa_models']['jepa']['balanced_accuracy']:.3f} (seeds 6-10); chance 0.5")
    print(f"Body reads the shared part: r = {c['seeds_1_5']['r_shared']['r']:.2f}, "
          f"the personal part: r = {c['seeds_1_5']['r_personal']['r']:.2f} (verdict: {c['rule']['verdict']})")


# ====================================================================================================
# delivered_figures
# ====================================================================================================
DOC_DELIVERED_FIGURES = """The score and the two parts of the delivered model (six members, 1 December 2026), for figures 2 and 4.

    python analysis/reproduce.py delivered_figures                                    # about 1 h 20, CPU
    python analysis/reproduce.py figures --results out/reproduce_delivered            # the figures

model_findings computed the findings on 25 November, with the `jepa` member read without lag and
without the muscle measures (0.567). This script recomputes, for the delivered model (`jepa` read 6 s
later, the muscle seen in the EEG among the measures of `logistic` and `boosting`, as in test 54,
analysis/experiments/emg_member.py at the git tag archive-2026-11-29; the sixth member `flow`, test 60;
`jepa` and `flow` on the peak-end summary, test 61, with the seed files of test 61), on seeds 1 to 5:

  score.json                   balanced accuracy of the delivered model ("delivered") and of its six
                               members (analysis/representation.py stack), under "jepa_models" as figures reads it
  delivered.proba.npy          its out-of-fold probability, one value per scored trial
  two_parts.json               every signal and this probability on the clip's part and the person's part
                               (analysis/readout.py two_parts)
  ceiling_delivered.json       the share of the variance of centred ratings it explains (analysis/readout.py ceiling)

ceiling.json, components.json, hypotheses.json and faced.json are copied from out/reproduce/, which they
do not depend on the delivered model for (the ceiling, the hypotheses) or describe as of 25 November
(components). Descriptive: no rule is tested here. Aggregate values only, in out/reproduce_delivered/.
"""


DELIVERED_FIGURES_O = ROOT / "out" / "confirmation"
REPRO = ROOT / "out" / "reproduce"
OUT = ROOT / "out" / "reproduce_delivered"
SPLIT = ROOT / "analysis" / "config" / "split_v1.json"
EMG = ["emg_frontal_video", "emg_central_video", "emg_posterior_video"]


def _plain(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))


def main_delivered_figures() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    trials, sessions, _ = load_sessions(str(DELIVERED_FIGURES_O), str(ROOT / "out" / "exploration_v2"), str(SPLIT),
                                        str(ROOT / "data" / "participants_train.csv"))
    y, who, hand = scored_measures(trials, sessions)
    t, _, scored = _scored(trials, sessions)
    emg = np.nan_to_num(centre_rows(t[EMG].to_numpy(float)[scored], who))   # as in test 54
    x = np.column_stack([hand["measures"], emg])
    keep = {}
    print("[1/3] score of the delivered model and its members (seeds 1-5)", flush=True)
    res = summarise(load(DELIVERED_FIGURES_O / "pretrain_seeds_gpu"), load(DELIVERED_FIGURES_O / "pretrain_seeds_combined_emb"), x,
                    session=sessions_of(trials, sessions), weigh_trials=True,
                    position=position_of(trials, sessions), jepa=load(DELIVERED_FIGURES_O / "pretrain_seeds_jepa160_lag6_pe"),
                    flow=load(DELIVERED_FIGURES_O / "pretrain_seeds_flowcon160_lag6_pe"), peak_end=True, keep=keep)
    m = res["models"]
    res["jepa_models"] = {**m, "jepa_member": m["jepa_pe_member"], "flow_member": m["flow_pe_member"],
                          "delivered": m["flow_sixth_pe"]}
    (OUT / "score.json").write_text(json.dumps(res, indent=1, default=_plain), encoding="utf-8")
    proba = OUT / "delivered.proba.npy"
    np.save(proba, keep["proba"]["flow_sixth_pe"])
    print("delivered model:", round(m["flow_sixth_pe"]["balanced_accuracy"], 4), m["flow_sixth_pe"]["ci"], flush=True)
    for f in ("ceiling.json", "components.json", "hypotheses.json", "faced.json"):
        if (REPRO / f).exists():
            shutil.copy(REPRO / f, OUT / f)
    common = ["--sessions", str(DELIVERED_FIGURES_O), "--split", str(SPLIT)]
    print("[2/3] the two parts", flush=True)
    readout.main_two_parts([*common, "--proba", str(proba), "--out", str(OUT)])
    print("[3/3] share of variance explained", flush=True)
    readout.main_ceiling([*common, "--fusion", str(DELIVERED_FIGURES_O / "pretrain_seeds_gpu"), "--body", str(DELIVERED_FIGURES_O / "pretrain_seeds_combined_emb"),
                  "--out", str(OUT / "ceiling_delivered.json"), "--proba", str(proba)])


# ====================================================================================================
# secondary_metrics
# ====================================================================================================
DOC_SECONDARY_METRICS = """Secondary metrics of the delivered model, after delivered_figures. Descriptive: no rule is tested.

    python analysis/reproduce.py secondary_metrics      # writes out/reproduce_delivered/secondary.json

AUC within each participant (threshold-free, the metric of much of the literature), averaged over
participants; accuracy and macro F1 within each participant (the metrics of the EEG review of Kukhilava
et al. 2025), averaged; and the spread of the per-participant balanced accuracy (share above and below chance).
Intervals: participants resampled 2000 times. Aggregate values only.
"""


SECONDARY_METRICS_OUT = ROOT / "out" / "reproduce_delivered"


def per_participant(y: np.ndarray, p: np.ndarray, who: np.ndarray) -> tuple[np.ndarray, ...]:
    """AUC, balanced accuracy, accuracy and macro F1 (threshold 0.5) of each participant; NaN without both classes."""
    auc, ba, acc, f1 = [], [], [], []
    for i in np.unique(who):
        yy, pp = y[who == i], p[who == i]
        both = 0 < yy.sum() < len(yy)
        auc.append(roc_auc_score(yy, pp) if both else np.nan)
        hit = pp > 0.5
        ba.append(0.5 * (hit[yy == 1].mean() + (~hit[yy == 0]).mean()) if both else np.nan)
        acc.append(float((hit == (yy == 1)).mean()))
        f1.append(f1_score(yy, hit.astype(float), average="macro", zero_division=0))
    return np.array(auc), np.array(ba), np.array(acc), np.array(f1)


def main_secondary_metrics() -> None:
    run = next(iter(load_runs(ROOT / "out" / "confirmation" / "pretrain_seeds_gpu").values()))
    y, who = np.asarray(run["y"], float), run["who"]
    p = np.load(SECONDARY_METRICS_OUT / "delivered.proba.npy")
    assert len(p) == len(y), "not the trials of the seed files"
    auc, ba, acc, f1 = per_participant(y, p, who)
    draws = np.random.default_rng(0).integers(0, len(auc), (2000, len(auc)))
    res = {"n_participants": int(len(auc)),
           "auc_mean": float(np.nanmean(auc)),
           "auc_ci": [float(q) for q in np.nanpercentile(np.nanmean(auc[draws], 1), [2.5, 97.5])],
           **{f"{n}_mean": float(np.nanmean(v)) for n, v in (("accuracy", acc), ("f1_macro", f1))},
           **{f"{n}_ci": [float(q) for q in np.nanpercentile(np.nanmean(v[draws], 1), [2.5, 97.5])]
              for n, v in (("accuracy", acc), ("f1_macro", f1))},
           "balanced_accuracy_median": float(np.nanmedian(ba)),
           "share_above_chance": float(np.nanmean(ba[~np.isnan(ba)] > 0.5)),
           "share_below_chance": float(np.nanmean(ba[~np.isnan(ba)] < 0.5)),
           "balanced_accuracy_quartiles": [float(q) for q in np.nanpercentile(ba, [25, 75])]}
    (SECONDARY_METRICS_OUT / "secondary.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(res)


# ====================================================================================================
# summaries
# ====================================================================================================
DOC_SUMMARIES = """Copy the aggregate result files the notebooks read into notebooks/results/, with no participant in them.

    python analysis/reproduce.py summaries      # after hypotheses, model_findings, delivered_figures,
                                                # secondary_metrics and postprocess_score

The result files of the project live in out/ (git-ignored, as the data). The notebooks of notebooks/ read
a copy of the aggregate ones, so that they run without the data. `scrub` removes from a result every
participant ID (a string such as P123, or a list of them) and every long list (a per-trial or
per-participant vector, never an aggregate), and writes every absolute path of this machine relative to
the project, so that the copy holds aggregate values only and nothing of the computer it ran on.
"""


PID = re.compile(r"^P\d{3}$")
MAX_LIST = 200                   # longer lists are vectors of trials or participants, not aggregates

FILES = {        # source folder: {file name there: name in notebooks/results/}
    "out/reproduce": {n: n for n in ("hypotheses", "faced", "coupling_equivalence", "ceiling", "components")},
    "out/reproduce_delivered": {"score": "score_delivered", "two_parts": "two_parts", "secondary": "secondary",
                                "ceiling_delivered": "ceiling_delivered"},
    "out/confirmation": {"postprocess_score": "postprocess_score"},
}


def scrub(value: Any) -> Any:
    """`value` without participant IDs and without long lists (see the module docstring)."""
    if isinstance(value, dict):
        return {k: scrub(v) for k, v in value.items() if not PID.match(str(k)) and _kept(v)}
    if isinstance(value, list):
        return [scrub(v) for v in value if _kept(v)]
    if isinstance(value, str) and re.match(r"^([A-Za-z]:[\\/]|/)", value):
        return _relative(value)
    return value


def _relative(path: str) -> str:
    """An absolute path relative to the project root; the file name alone when it lies outside."""
    p = Path(path)
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except (ValueError, OSError):
        return p.name


def _kept(v: Any) -> bool:
    if isinstance(v, str):
        return not PID.match(v)
    if isinstance(v, list):
        return len(v) <= MAX_LIST and not any(isinstance(x, str) and PID.match(x) for x in v)
    return True


def export(dest: Path = ROOT / "notebooks" / "results") -> list[str]:
    """Write the scrubbed copy of every result file of FILES that exists; the names written."""
    dest.mkdir(parents=True, exist_ok=True)
    done = []
    for folder, names in FILES.items():
        for name, copy in names.items():
            src = ROOT / folder / f"{name}.json"
            if src.exists():
                data = scrub(json.loads(src.read_text(encoding="utf-8")))
                (dest / f"{copy}.json").write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
                done.append(copy)
    return done


def main_summaries() -> None:
    p = argparse.ArgumentParser(description=DOC_SUMMARIES.splitlines()[0])
    p.add_argument("--out", default=str(ROOT / "notebooks" / "results"))
    print("wrote", ", ".join(export(Path(p.parse_args().out))))


# ====================================================================================================
# figures
# ====================================================================================================
DOC_FIGURES = """The figures of analysis/README.md, from the outputs of analysis/reproduce.py model_findings,
hypotheses.py confirm and readout.py two_parts (each figure is drawn when its files exist).

    python analysis/reproduce.py figures   # score, shared_personal, hypotheses and two_parts .png in figures/

Figure 4 passes each reader of arousal, the six signals of Q3 and the delivered model, through the same
regression on the clip's part and the person's part (analysis/readout.py two_parts, stimulus/personal.py).

Figure 3 shows H1 and its two cardiac controls, the replication of H1 on FACED in standardised units,
and the H3 slope against its 200 "same video, other person" permutations (analysis/hypotheses.py confirm,
analysis/hypotheses.py faced).

Figure 1 places the delivered model and its members (six since 30 November) between chance and the two references:
the video identity (out/confirmation/decode.json, analysis/measures.py decode; never a model input) and the
ceiling of a perfect predictor of the reliable part of a rating (analysis/readout.py ceiling). Figure 2 shows
how the model's prediction correlates with the clip's part and with the person's part of arousal
(analysis/readout.py components). Both draw the first five training seeds only, without naming them, to keep the
figures simple; seeds 6 to 10, used to check every change, stay in the result files. Only aggregate
values are drawn.
"""


VIDEO_DOCUMENTED = {"balanced_accuracy": 0.697, "ci": [0.683, 0.710]}   # docs/RESULTS.md, section 7

INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUE, ORANGE = "#2a78d6", "#eb6834"      # categorical slots 1 and 2 of the validated reference palette


def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def score_figure(score: dict, ceiling: dict, video: dict, path: Path) -> None:
    six = "delivered" in score["jepa_models"]       # delivered_figures: six members; model_findings: five
    rows = [("fusion", "Fusion (contrastive alignment)"), ("body", "Body (pre-trained encoders)"),
            ("jepa_member", "JEPA (predictive alignment)"),
            *([("flow_member", "Flow (generative alignment)")] if six else []),
            ("logistic", "Per-trial measures, regression"), ("boosting", "Per-trial measures, trees"),
            ("delivered", "Delivered model (mean of six)") if six else ("jepa", "Delivered model (mean of five)")]
    fig, ax = plt.subplots(figsize=(7.2, 3.9 + 0.35 * six), facecolor=SURFACE)
    _style(ax)
    for i, (key, label) in enumerate(rows[::-1]):
        m = score["jepa_models"][key]
        ax.plot(m["ci"], [i, i], color=BLUE, linewidth=1.5, solid_capstyle="round")
        ax.plot(m["balanced_accuracy"], i, "o", color=BLUE, markersize=6)
    ax.set_yticks(range(len(rows)), [r[1] for r in rows[::-1]], color=INK)
    refs = [(0.5, "chance"), (video["balanced_accuracy"], "video identity\n(reference, never an input)"),
            (ceiling["ceiling_balanced_accuracy"]["at_r"], "ceiling of a\nperfect predictor")]
    lo, hi = ceiling["ceiling_balanced_accuracy"]["at_ci"]
    ax.axvspan(lo, hi, color=GRID, alpha=0.6, linewidth=0)
    for (x, label), ha, dx in zip(refs, ("left", "right", "left"), (0.004, -0.004, 0.004)):
        ax.axvline(x, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
        ax.text(x + dx, len(rows) - 0.3, label, color=MUTED, fontsize=8, ha=ha, va="bottom")
    ax.set_xlim(0.48, 0.80)
    ax.set_ylim(-0.6, len(rows) + 0.4)
    ax.set_xlabel("Balanced accuracy on participants never seen (five training seeds, 95 % interval)",
                  color=INK, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def shared_personal_figure(comp: dict, path: Path) -> None:
    parts = [("r_shared", "The clip's part\n(what everyone feels)", BLUE), ("r_personal", "The person's part", ORANGE)]
    fig, ax = plt.subplots(figsize=(6.4, 2.1), facecolor=SURFACE)
    _style(ax)
    for y, (part, name, color) in zip((1, 0), parts):
        r = comp["seeds_1_5"][part]
        ax.barh(y, r["r"], height=0.6, color=color, edgecolor=SURFACE, linewidth=2)
        ax.plot(r["ci"], [y, y], color=INK, linewidth=1.2)
        ax.text(r["ci"][1] + 0.006, y, f"{r['r']:.2f}", color=INK, fontsize=8, va="center")
    ax.set_yticks([1, 0], [p[1] for p in parts], color=INK)
    ax.set_xlim(0, 0.32)
    ax.set_xlabel("Correlation with the model's prediction (five training seeds, 95 % interval)", color=INK,
                  fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def _effects(ax, rows, title, xlabel) -> None:
    """One dot and its 95 % interval per row, top to bottom, against a zero line."""
    _style(ax)
    ax.axvline(0, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    for i, (label, beta, ci, color) in enumerate(rows[::-1]):
        ax.plot(ci, [i, i], color=color, linewidth=1.5, solid_capstyle="round")
        ax.plot(beta, i, "o", color=color, markersize=6)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]], color=INK, fontsize=11)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_title(title, color=INK, fontsize=12, loc="left")
    ax.set_xlabel(xlabel, color=INK, fontsize=11)
    ax.tick_params(axis="x", labelsize=10)


def hypotheses_figure(hyp: dict, faced: dict | None, path: Path) -> None:
    """H1 and its cardiac controls, the replication on FACED, and H3 against its null."""
    h1, h2, h3, null = hyp["h1"], hyp["h2"], hyp["h3"], hyp["cross_pair_null"]
    panels = 3 if faced else 2
    fig, axes = plt.subplots(1, panels, figsize=(13.5 if faced else 10, 3.9), facecolor=SURFACE,
                             gridspec_kw={"width_ratios": [1.25, 1, 1.35] if faced else [1.25, 1.35]})

    def row(label, m):
        return label, m["beta"]["arousal_w"], m["ci"]["arousal_w"], BLUE
    _effects(axes[0], [row(f"All ({h1['n_participants']} people)", h1),
                       row(f"Before cardiac cleaning ({h2['a_before']['n_participants']})", h2["a_before"]),
                       row(f"After cardiac cleaning ({h2['a_after']['n_participants']})", h2["a_after"]),
                       row(f"With cardiac covariates ({h2['b']['n_participants']})", h2["b"])],
             "H1 and H2: the exponent follows arousal", "Exponent change per rating point")
    if faced:
        hb, fp = faced["habs"], faced["primary"]
        _effects(axes[1], [(f"HABS ({hb['n_participants']} people)", hb["standardised"]["beta"],
                            hb["standardised"]["ci"], BLUE),
                           (f"FACED ({fp['n_participants']} people)", fp["standardised"]["beta"],
                            fp["standardised"]["ci"], ORANGE)],
                 "Replication on another dataset", "Exponent change per SD of arousal")
    ax = axes[-1]
    _style(ax)
    ax.hist(null["betas"], bins=24, color=MUTED, alpha=0.35, edgecolor=SURFACE, linewidth=1)
    ax.axvline(null["beta"], color=BLUE, linewidth=2)
    lo = min(null["betas"])
    ax.set_xlim(lo - 0.1 * (null["beta"] - lo), null["beta"] + 0.75 * (null["beta"] - lo))
    ax.xaxis.set_major_locator(MaxNLocator(4))
    top = ax.get_ylim()[1] * 1.35
    ax.set_ylim(0, top)
    ax.text(null["beta"], top * 0.97, f"  same person\n  p = {null['p']:.3f}", color=INK, fontsize=10, va="top")
    ax.text(min(null["betas"]), top * 0.97, "brain of one person,\nheart of another\nwho saw the same clip",
            color=MUTED, fontsize=9, va="top")
    ax.set_yticks([])
    ax.set_title("H3: brain and heart move together", color=INK, fontsize=12, loc="left")
    ax.set_xlabel("Exponent change per bpm of heart rate", color=INK, fontsize=11)
    ax.tick_params(axis="x", labelsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


READERS = [("eda", "Skin conductance"), ("d_resp_rate", "Breathing rate"), ("d_resp_amp", "Breathing amplitude"),
           ("dhr", "Heart-rate change"), ("exponent", "EEG 1/f exponent"), ("pupil", "Pupil*")]


def two_parts_figure(res: dict, path: Path) -> None:
    """Each reader of arousal on the clip's part and on the person's part, through Q3's regression."""
    rows = [(label, res["q3"][key], BLUE) for key, label in READERS]
    rows.append(("Delivered model\n(descriptive)", res["model"]["signals"]["model"], ORANGE))
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9), facecolor=SURFACE, sharey=True)
    ys = [len(rows) - i + (0.0 if i < len(READERS) else -0.4) for i in range(len(rows))]
    for ax, part, flag, title in ((axes[0], "clip", "follows_clip", "The clip's part (what everyone feels)"),
                                  (axes[1], "personal", "follows_person", "The person's part (their own deviation)")):
        _style(ax)
        ax.axvline(0, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
        for y, (label, r, color) in zip(ys, rows):
            ax.plot(r[part]["ci"], [y, y], color=color, linewidth=1.5, solid_capstyle="round")
            ax.plot(r[part]["slope"], y, "o", markersize=7, color=color,
                    markerfacecolor=color if r[flag] else SURFACE, markeredgewidth=1.5)
        ax.set_title(title, color=INK, fontsize=12, loc="left")
        ax.tick_params(axis="x", labelsize=10)
    axes[0].set_yticks(ys, [r[0] for r in rows], color=INK, fontsize=11)
    lim = max(abs(v) for _, r, _ in rows for part in ("clip", "personal") for v in r[part]["ci"]) * 1.1
    for ax in axes:
        ax.set_xlim(-lim, lim)
    fig.supxlabel("Change of the reader per rating point (SD within the person, 95 % interval)",
                  color=INK, fontsize=11, y=0.085)
    axes[1].plot([], [], "o", color=MUTED, label="follows this part (its rule)")
    axes[1].plot([], [], "o", color=MUTED, markerfacecolor=SURFACE, label="does not")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower right", ncol=2, bbox_to_anchor=(0.995, 0.0), frameon=False,
               fontsize=9, labelcolor=INK)
    fig.text(0.01, 0.01, "* Kept because its rule, written on 18 November, names it; the organisers reported "
             "the eye data misaligned, so read with that reserve. No model reads it.", color=MUTED, fontsize=6.5)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def main_figures() -> None:
    p = argparse.ArgumentParser(description=DOC_FIGURES.splitlines()[0])
    p.add_argument("--results", default=str(ROOT / "out" / "reproduce"))
    p.add_argument("--decode", default=str(ROOT / "out" / "confirmation" / "decode.json"))
    p.add_argument("--out", default=str(ROOT / "analysis" / "figures"))
    a = p.parse_args()
    res = Path(a.results)
    load = lambda f: json.loads((res / f).read_text(encoding="utf-8"))  # noqa: E731
    video = VIDEO_DOCUMENTED
    if Path(a.decode).exists():
        video = json.loads(Path(a.decode).read_text(encoding="utf-8"))["video"]["video"]["mixed"]["logistic"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    if (res / "score.json").exists():
        score_figure(load("score.json"), load("ceiling.json"), video, out / "score.png")
        shared_personal_figure(load("components.json"), out / "shared_personal.png")
        written += ["score.png", "shared_personal.png"]
    if (res / "hypotheses.json").exists():
        hypotheses_figure(load("hypotheses.json"), load("faced.json") if (res / "faced.json").exists() else None,
                          out / "hypotheses.png")
        written.append("hypotheses.png")
    if (res / "two_parts.json").exists():
        two_parts_figure(load("two_parts.json"), out / "two_parts.png")
        written.append("two_parts.png")
    print("wrote", *written, "in", out)


# ====================================================================================================
# architecture
# ====================================================================================================
DOC_ARCHITECTURE = """Draw the architecture of the delivered arousal model (docs/MODEL_ARCHITECTURE.md).

    python analysis/reproduce.py architecture      # writes figures/architecture.png and architecture_compact.png

architecture.png is the full diagram; architecture_compact.png is a condensed one for the report.
Diagrams only: they read no data. What they show is model/MODEL_CARD.md and model/combined.py.
Every text is shrunk until it fits inside its box, so no text overflows.
"""


ARCHITECTURE_STYLE = {"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                      "mathtext.fontset": "stix"}      # the diagrams only, not the figures above

NOTE = ("* CLIP: Radford et al. (2021), Learning Transferable Visual Models From Natural Language Supervision, ICML.\n"
        "** JEPA: Assran et al. (2023), Self-Supervised Learning from Images with a Joint-Embedding Predictive "
        "Architecture, CVPR.\n"
        "*** Flow matching: Lipman et al. (2023), Flow Matching for Generative Modeling, ICLR.")
FIGURES = Path(__file__).resolve().parent / "figures"
INK, GREY, LINE = "#1f2933", "#6b7280", "#9aa5b1"
FILL = {"input": "#e3ecf7", "embed": "#ddf0e4", "measure": "#fcecd8", "head": "#efe2f4", "out": "#fbe1e1",
        "result": "#f6c9c9", "fallback": "#eef0f2"}
EDGE = {"input": "#5b7fb0", "embed": "#4f9a6a", "measure": "#c98a3c", "head": "#8d64a3", "out": "#c26a6a",
        "result": "#a84848", "fallback": "#8a949e"}


def box(ax, x, y, w, h, text, kind, size=10.0, bold=False, pad=0.12):
    """A rounded box with `text` centred, the font shrunk until the text fits inside with `pad` margins."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0",
                                fc=FILL[kind], ec=EDGE[kind], lw=1.2))
    size *= 1.7
    t = ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK,
                weight="bold" if bold else "normal", linespacing=1.3)
    fig = ax.figure
    renderer = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    while size > 5:
        bb = t.get_window_extent(renderer)
        (x0, y0), (x1, y1) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
        if x1 - x0 <= w - 2 * pad and y1 - y0 <= h - 2 * pad:
            break
        size -= 0.25
        t.set_fontsize(size)


def arrow(ax, a, b, colour=INK, lw=1.3):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, color=colour, lw=lw,
                                 shrinkA=0, shrinkB=0))


def heading(ax, x, y, text, size=13):
    ax.text(x, y, text, fontsize=size * 1.5, weight="bold", color=INK, va="bottom")


def canvas(width, height):
    fig, ax = plt.subplots(figsize=(width, height))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, width), ax.set_ylim(0, height), ax.set_aspect("equal"), ax.axis("off")
    fig.canvas.draw()
    return fig, ax


def full() -> Path:
    fig, ax = canvas(17, 11)

    # 1. inputs
    heading(ax, 0.3, 10.3, "1 · Inputs of one trial")
    box(ax, 0.3, 7.0, 2.9, 3.0, "Signal window\n15 s: from 5 s before\nthe clip to its end\n\nEEG band power (1 Hz)\n"
        "heart (ECG)\nbreathing\nskin conductance (EDA)", "input")
    box(ax, 0.3, 3.4, 2.9, 3.0, "22 per-trial measures\n\nskin, heart and breathing\nchanges during the clip\n"
        "EEG 1/f exponent, offset\ntheta, alpha, beta, muscle\nby region\n+ place in the session", "measure")
    ax.text(0.3, 3.1, "All centred within the participant\nor the session. Never read: the\nperson's ratings, eye data, video.",
            fontsize=13, color=GREY, va="top", linespacing=1.4)

    # 2. members
    heading(ax, 3.8, 10.3, "2 · Six members, each gives a probability of high arousal")
    for x, w, label in ((5.1, 3.6, "encoder (no rating)"), (8.9, 1.9, "trial summary"), (11.0, 2.0, "head")):
        ax.text(x + w / 2, 9.95, label, fontsize=13, color=GREY, ha="center", style="italic")
    rows = [
        ("fusion\n(inspired\nby CLIP)*", "4 small conv. encoders, one per signal\n(EEG, heart, breathing, skin), aligned\n"
         "across signals by contrastive learning\non 518 sessions", "peak-end:\nwindows at\n0, +2, +4 s",
         "weighted\nlogistic regr.\nC chosen\n5 seeds", 8.85),
        ("body", "same alignment; heart read by frozen\nHuBERT-ECG, breathing and skin by\nfrozen Mantis "
         "(pre-trained models\ndownloaded at prediction)", "peak-end:\nwindows at\n0, +2, +4 s",
         "weighted\nlogistic regr.\n5 seeds", 7.6),
        ("predictive\n(inspired\nby JEPA)**", "4 encoders trained by joint-embedding\nprediction: each signal predicted from\nthe others "
         "(EMA target, no negatives)", "body 6 s after\nthe EEG;\npeak-end", "weighted\nlogistic regr.\n5 seeds", 6.35),
        ("flow\n(flow\nmatching)***", "4 encoders trained by conditional flow\nmatching: each signal generated from noise,\n"
         "conditioned on the others, + the loss of fusion", "body 6 s after\nthe EEG;\npeak-end", "weighted\nlogistic regr.\n5 seeds", 5.1),
    ]
    h = 1.1
    for name, enc, summ, head, y in rows:
        box(ax, 3.8, y, 1.1, h, name, "embed", size=12, bold=True)
        box(ax, 5.1, y, 3.6, h, enc, "embed", size=10)
        box(ax, 8.9, y, 1.9, h, summ, "embed", size=10)
        box(ax, 11.0, y, 2.0, h, head, "head", size=10)
        for a, b in ((4.9, 5.1), (8.7, 8.9), (10.8, 11.0)):
            arrow(ax, (a, y + h / 2), (b, y + h / 2))
    for name, text, y in (("logistic", "logistic regression on the measures, weighted trials", 3.95),
                          ("boosting", "gradient-boosted trees on the same measures, weighted trials", 2.85)):
        box(ax, 3.8, y, 1.1, 0.85, name, "measure", size=11, bold=True)
        box(ax, 5.1, y, 7.9, 0.85, text, "head", size=10.5)
        arrow(ax, (4.9, y + 0.425), (5.1, y + 0.425))
    ax.text(5.1, 2.7, "Encoders give 32 dimensions per signal, z-scored within the participant; "
            "each training trial weighs |rating - person's median|.", fontsize=13, color=GREY, va="top")

    # inputs -> members
    for name, enc, summ, head, y in rows:
        arrow(ax, (3.2, 8.5), (3.8, y + h / 2), LINE, 1.1)
    for y in (4.375, 3.275):
        arrow(ax, (3.2, 4.9), (3.8, y), LINE, 1.1)

    # members -> collector bar -> combination
    ys = [r[4] + h / 2 for r in rows] + [4.375, 3.275]
    for y in ys:
        ax.plot([13.0, 13.4], [y, y], color=INK, lw=1.3, solid_capstyle="butt")
    ax.plot([13.4, 13.4], [min(ys), max(ys)], color=INK, lw=1.3)

    heading(ax, 13.8, 10.3, "3 · Combination")
    steps = [("mean of the six\nprobabilities", 8.475, "out", False),
             ("smoothing with neighbouring\ntrials of the session:\n0.9 own + 0.1 neighbours\n(if < 120 s apart)", 6.6, "out", False),
             ("recentring: on the person's\nmedian, then on the session's,\nthe session shift shrunk\nby n / (n + 32)", 4.6, "out", False),
             ("p_high_arousal\n> 0.5: rated above the\nperson's own median", 2.85, "result", True)]
    sh = [1.1, 1.45, 1.6, 1.35]
    arrow(ax, (13.4, 9.025), (13.8, 9.025))
    for i, ((text, y, kind, bold), hh) in enumerate(zip(steps, sh)):
        box(ax, 13.8, y, 2.9, hh, text, kind, size=10.5, bold=bold)
        if i:
            prev_y = steps[i - 1][1]
            arrow(ax, (15.25, prev_y), (15.25, y + hh))

    # 4. when something is missing
    heading(ax, 3.8, 1.75, "4 · When something is missing, the mean of the models a trial has", size=12)
    fallbacks = ["the six models\n(above)", "no encoder weights:\nwithout body",
                 "no window:\nlogistic + boosting", "0.5\nnone of the six"]
    xs, fw = [3.8, 7.25, 10.7, 14.15], 2.55
    for i, (text, x) in enumerate(zip(fallbacks, xs)):
        box(ax, x, 0.55, fw, 0.95, text, "out" if i == 0 else "fallback", size=10)
        if i:
            arrow(ax, (xs[i - 1] + fw, 1.025), (x, 1.025), GREY)
            ax.text((xs[i - 1] + fw + x) / 2, 1.12, "missing", fontsize=12, color=GREY, ha="center")
    ax.text(0.3, 1.5, "Training: 240 confirmation\nparticipants, 14,849 rated trials.\nOn people never seen:\n"
            "balanced accuracy 0.571 (seeds 1-5)\n(chance 0.5, video 0.697).", fontsize=13, color=INK, va="top",
            linespacing=1.4)
    ax.text(3.8, 0.3, NOTE, fontsize=12, color=GREY, va="top")
    return save(fig, "architecture.png")


def compact() -> Path:
    fig, ax = canvas(11, 4.6)
    heading(ax, 0.2, 4.2, "Inputs", 11)
    box(ax, 0.2, 2.35, 2.2, 1.6, "15 s signal window\nEEG, heart, breathing,\nskin conductance", "input", 9.5)
    box(ax, 0.2, 0.4, 2.2, 1.6, "22 per-trial measures\n(body changes, EEG\nrhythms, muscle, place)", "measure", 9.5)

    heading(ax, 3.0, 4.2, "Six members", 11)
    members = [("fusion (inspired by CLIP)*:\nsignals aligned by contrastive learning", "embed"),
               ("body: frozen HuBERT-ECG and Mantis encoders", "embed"),
               ("predictive (inspired by JEPA)**:\ncross-signal prediction, body read 6 s later", "embed"),
               ("flow (flow matching)***: each signal generated\nfrom the others, body read 6 s later", "embed"),
               ("logistic regression on the measures", "measure"),
               ("gradient-boosted trees on the measures", "measure")]
    for i, (text, kind) in enumerate(members):
        y = 3.45 - i * 0.62
        box(ax, 3.0, y, 4.0, 0.52, text, kind, 9.5, pad=0.06)
        src = (2.4, 3.15) if i < 4 else (2.4, 1.2)
        arrow(ax, src, (3.0, y + 0.26), LINE, 1.0)
        ax.plot([7.0, 7.25], [y + 0.26, y + 0.26], color=INK, lw=1.1)
    ax.plot([7.25, 7.25], [3.45 - 5 * 0.62 + 0.26, 3.71], color=INK, lw=1.1)

    heading(ax, 7.6, 4.2, "Combination", 11)
    box(ax, 7.6, 1.6, 3.2, 2.35, "mean of the six\n↓\nsmoothing with\nneighbouring trials\n↓\n"
        "recentring on the person\nand the session", "out", 9.5)
    arrow(ax, (7.25, 2.575), (7.6, 2.575))
    box(ax, 7.6, 0.4, 3.2, 0.9, "p_high_arousal\n(above the person's median)", "result", 10, bold=True, pad=0.08)
    arrow(ax, (9.2, 1.6), (9.2, 1.3))
    ax.text(0.2, 0.25, NOTE, fontsize=10, color=GREY, va="top")
    return save(fig, "architecture_compact.png")


def save(fig, name) -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    out = FIGURES / name
    fig.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.15, facecolor="white")
    plt.close(fig)
    print(f"wrote {out}")
    return out


def main_architecture() -> None:
    with plt.rc_context(ARCHITECTURE_STYLE):
        full()
        compact()


COMMANDS = {"hypotheses": main_hypotheses, "model_findings": main_model_findings,
            "delivered_figures": main_delivered_figures, "secondary_metrics": main_secondary_metrics,
            "summaries": main_summaries, "figures": main_figures, "architecture": main_architecture}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        sys.exit(f"usage: python {sys.argv[0]} {{{'|'.join(COMMANDS)}}} [options]")
    command = sys.argv.pop(1)
    sys.argv[0] = f"{sys.argv[0]} {command}"
    COMMANDS[command]()
