"""The two figures of reproduce/README.md, from the aggregate outputs of reproduce/model_findings.py.

    python reproduce/figures.py        # writes reproduce/figures/score.png and reproduce/figures/shared_personal.png

Figure 1 places the delivered model and its five members between chance and the two references:
the video identity (out/confirmation/decode.json, analysis/decode.py; never a model input) and the
ceiling of a perfect predictor of the reliable part of a rating (analysis/ceiling.py). Figure 2 shows
how the model's prediction correlates with the arousal shared by everyone and with the personal
deviation from it (analysis/components.py), on both seed sets. Only aggregate values are drawn.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
VIDEO_DOCUMENTED = {"balanced_accuracy": 0.697, "ci": [0.683, 0.710]}   # docs/RESULTATS.md, section 7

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


def score_figure(score: dict, score_new: dict, ceiling: dict, video: dict, path: Path) -> None:
    rows = [("fusion", "Fusion (contrastive alignment)"), ("body", "Body (pre-trained encoders)"),
            ("jepa_member", "JEPA (predictive alignment)"),
            ("logistic", "Per-trial measures, regression"), ("boosting", "Per-trial measures, trees"),
            ("jepa", "Delivered model (mean of five)")]
    fig, ax = plt.subplots(figsize=(7.2, 3.9), facecolor=SURFACE)
    _style(ax)
    for i, (key, label) in enumerate(rows[::-1]):
        for res, dy, mk in ((score, 0.12, "o"), (score_new, -0.12, "s")):
            m = res["jepa_models"][key]
            ax.plot(m["ci"], [i + dy] * 2, color=BLUE, linewidth=1.5, solid_capstyle="round")
            ax.plot(m["balanced_accuracy"], i + dy, mk, color=BLUE, markersize=6)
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
    ax.set_xlabel("Balanced accuracy on participants never seen (95 % interval)", color=INK)
    ax.plot([], [], "o", color=BLUE, label="seeds 1–5")
    ax.plot([], [], "s", color=BLUE, label="seeds 6–10")
    ax.legend(loc="lower right", frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def shared_personal_figure(comp: dict, path: Path) -> None:
    sets = [("seeds_1_5", "seeds 1–5"), ("seeds_6_10", "seeds 6–10")]
    parts = [("r_shared", "arousal shared by everyone", BLUE), ("r_personal", "personal deviation from it", ORANGE)]
    fig, ax = plt.subplots(figsize=(6.4, 2.6), facecolor=SURFACE)
    _style(ax)
    h = 0.34
    for i, (key, label) in enumerate(sets[::-1]):
        for j, (part, name, color) in enumerate(parts):
            r = comp[key][part]
            y = i + (h / 2 + 0.02) * (1 if j == 0 else -1)
            ax.barh(y, r["r"], height=h, color=color, edgecolor=SURFACE, linewidth=2)
            ax.plot(r["ci"], [y, y], color=INK, linewidth=1.2)
            ax.text(r["ci"][1] + 0.006, y, f"{r['r']:.2f}", color=INK, fontsize=8, va="center")
    ax.set_yticks(range(len(sets)), [s[1] for s in sets[::-1]], color=INK)
    ax.set_xlim(0, 0.32)
    ax.set_xlabel("Correlation with the model's prediction (95 % interval)", color=INK)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c, label=n) for _, n, c in parts],
              loc="lower right", frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", default=str(ROOT / "out" / "reproduce"))
    p.add_argument("--decode", default=str(ROOT / "out" / "confirmation" / "decode.json"))
    p.add_argument("--out", default=str(ROOT / "reproduce" / "figures"))
    a = p.parse_args()
    res = Path(a.results)
    load = lambda f: json.loads((res / f).read_text(encoding="utf-8"))  # noqa: E731
    video = VIDEO_DOCUMENTED
    if Path(a.decode).exists():
        video = json.loads(Path(a.decode).read_text(encoding="utf-8"))["video"]["video"]["mixed"]["logistic"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    score_figure(load("score.json"), load("score_new.json"), load("ceiling.json"), video, out / "score.png")
    shared_personal_figure(load("components.json"), out / "shared_personal.png")
    print("wrote", out / "score.png", "and", out / "shared_personal.png")


if __name__ == "__main__":
    main()
