"""The figures of analysis/reproduce/README.md, from the outputs of analysis/reproduce/model_findings.py,
hypotheses.py and two_parts.py (each figure is drawn when its files exist).

    python analysis/reproduce/figures.py   # score, shared_personal, hypotheses and two_parts .png in figures/

Figure 4 passes each reader of arousal, the six signals of Q3 and the delivered model, through the same
regression on the clip's part and the person's part (analysis/reproduce/two_parts.py, stimulus/personal.py).

Figure 3 shows H1 and its two cardiac controls, the replication of H1 on FACED in standardised units,
and the H3 slope against its 200 "same video, other person" permutations (analysis/hypotheses/confirm.py,
analysis/hypotheses/faced.py).

Figure 1 places the delivered model and its members (six since 30 November) between chance and the two references:
the video identity (out/confirmation/decode.json, analysis/measures/decode.py; never a model input) and the
ceiling of a perfect predictor of the reliable part of a rating (analysis/readout/ceiling.py). Figure 2 shows
how the model's prediction correlates with the clip's part and with the person's part of arousal
(analysis/readout/components.py). Both draw the first five training seeds only, without naming them, to keep the
figures simple; seeds 6 to 10, used to check every change, stay in the result files. Only aggregate
values are drawn.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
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
    six = "delivered" in score["jepa_models"]       # delivered_figures.py: six members; model_findings.py: five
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


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", default=str(ROOT / "out" / "reproduce"))
    p.add_argument("--decode", default=str(ROOT / "out" / "confirmation" / "decode.json"))
    p.add_argument("--out", default=str(ROOT / "analysis" / "reproduce" / "figures"))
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


if __name__ == "__main__":
    main()
