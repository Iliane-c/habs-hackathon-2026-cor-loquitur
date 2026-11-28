"""Draw the architecture of the delivered arousal model (docs/ARCHITECTURE_DU_MODELE.md).

    python analysis/reproduce/architecture.py      # writes analysis/reproduce/figures/architecture.png

A diagram only: it reads no data. What it shows is model/MODEL_CARD.md and model/combined.py.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parent / "figures" / "architecture.png"
INK, GREY = "#222222", "#777777"
COLOURS = {"input": "#e8eef7", "embed": "#dcefe3", "measure": "#fbeedd", "head": "#f3e3f3", "out": "#fde2e2",
           "fallback": "#eeeeee"}


def box(ax, x, y, w, h, text, kind, size=8.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.01",
                                fc=COLOURS[kind], ec=INK, lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK,
            weight="bold" if bold else "normal")


def arrow(ax, a, b, colour=INK):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=10, color=colour, lw=0.9))


def main() -> None:
    fig, ax = plt.subplots(figsize=(18, 11))
    ax.set_xlim(0, 1.8), ax.set_ylim(0, 1.1), ax.axis("off")
    title = dict(fontsize=12, weight="bold", color=INK)

    # 1. inputs
    ax.text(0.01, 1.07, "1 · Inputs of one trial", **title)
    box(ax, 0.01, 0.80, 0.22, 0.22, "Window from 5 s before\nthe clip to its end (15 s)\n\nEEG band power (1 Hz)\n"
        "heart (ECG), breathing,\nskin conductance (EDA)", "input")
    box(ax, 0.01, 0.40, 0.22, 0.22, "19 per-trial measures\nskin, heart, breathing changes,\nEEG 1/f exponent and offset,\n"
        "theta / alpha / beta by region\n+ place in the session", "measure")
    ax.text(0.01, 0.37, "centred within the participant\nor the session; no rating of\nthe person read; no eye data,\nno video",
            fontsize=8, color=GREY, va="top")

    # 2. members
    ax.text(0.30, 1.07, "2 · Five members, each gives a probability of high arousal", **title)
    xn, xe, xs, xh = 0.30, 0.40, 0.71, 0.89
    wn, we, ws, wh, h = 0.08, 0.29, 0.16, 0.17, 0.13
    rows = [
        ("fusion", "4 conv. encoders: EEG, heart,\nbreathing, skin; aligned across\nsignals (contrastive), no rating,\n518 sessions",
         "peak-end summary\nwindows moved\n0, +2, +4 s", "logistic regression\nweighted trials,\nC chosen, 5 seeds", 0.88),
        ("body", "same alignment; heart read by\nfrozen HuBERT-ECG, breathing\nand skin by frozen Mantis\n(pre-trained, downloaded)",
         "peak-end summary\nwindows moved\n0, +2, +4 s", "logistic regression\nweighted trials,\n5 seeds", 0.715),
        ("jepa", "4 encoders trained by joint-\nembedding prediction: each signal\npredicted from the others\n(EMA target, no negatives)",
         "body read 6 s\nafter the EEG\n(one window)", "logistic regression\nweighted trials,\n5 seeds", 0.55),
    ]
    for name, enc, summ, head, y in rows:
        box(ax, xn, y, wn, h, name, "embed", size=11, bold=True)
        box(ax, xe, y, we, h, enc, "embed")
        box(ax, xs, y, ws, h, summ, "embed")
        box(ax, xh, y, wh, h, head, "head")
        for a, b in ((xn + wn, xe), (xe + we, xs), (xs + ws, xh)):
            arrow(ax, (a + 0.006, y + h / 2), (b - 0.006, y + h / 2))
        arrow(ax, (0.236, 0.91), (xn - 0.006, y + h / 2), GREY)
    for name, head, y in (("logistic", "logistic regression on the measures, weighted trials", 0.41),
                          ("boosting", "gradient-boosted trees on the same measures, weighted trials", 0.27)):
        box(ax, xn, y, wn, 0.10, name, "measure", size=9.5, bold=True)
        box(ax, xe, y, xh + wh - xe, 0.10, head, "head", size=9)
        arrow(ax, (xn + wn + 0.006, y + 0.05), (xe - 0.006, y + 0.05))
        arrow(ax, (0.236, 0.51), (xn - 0.006, y + 0.05), GREY)
    ax.text(xe, 0.25, "embeddings: 32 dimensions per signal, z-scored within the participant before the regression",
            fontsize=8, color=GREY, va="top")

    # 3. combination
    ax.text(1.12, 1.07, "3 · Combination", **title)
    box(ax, 1.12, 0.62, 0.17, 0.13, "mean of the\nfive probabilities", "out", size=10)
    for y in (0.945, 0.78, 0.615, 0.46, 0.32):
        arrow(ax, (xh + wh + 0.008, y), (1.114, 0.685))
    box(ax, 1.345, 0.85, 0.25, 0.13, "smoothing with neighbouring\ntrials of the session:\n0.9 own + 0.1 neighbours (< 120 s)", "out")
    box(ax, 1.345, 0.62, 0.25, 0.15, "centred on the participant's\nmedian, then on the session's,\nthe session shift shrunk by\nits size n: n / (n + 32)", "out")
    box(ax, 1.345, 0.42, 0.25, 0.13, "p_high_arousal\n> 0.5: rated above the\nperson's own median", "out", size=10, bold=True)
    arrow(ax, (1.296, 0.70), (1.354, 0.90))
    arrow(ax, (1.47, 0.844), (1.47, 0.776))
    arrow(ax, (1.47, 0.614), (1.47, 0.556))

    # 4. fallbacks
    ax.text(1.12, 0.33, "4 · Fallbacks, so that every trial gets an answer", **title)
    fallbacks = [("combined model\ncannot run (no torch,\nno weights, bad session)", 1.12, 0.17),
                 ("earlier multimodal\nmodel\n(fusion_model.npz)", 1.33, 0.15),
                 ("two-signal model\nheart + skin", 1.52, 0.13), ("0.5\nno signal", 1.69, 0.08)]
    for text, x, w in fallbacks:
        box(ax, x, 0.16, w, 0.12, text, "fallback", size=8)
    for a, b in ((1.29, 1.33), (1.48, 1.52), (1.65, 1.69)):
        arrow(ax, (a + 0.004, 0.22), (b - 0.006, 0.22), GREY)

    # training
    ax.text(0.01, 0.13, "Training", **title)
    ax.text(0.01, 0.10,
            "240 confirmation participants, 14,849 rated trials (split frozen on 11 November 2026). The encoders learn "
            "without any rating; only the regressions, the trees and C see the ratings.\nEach training trial weighs "
            "|rating - median of the participant's ratings|. Score on people never seen: balanced accuracy 0.571 / 0.569 "
            "(seeds 1-5 / 6-10); chance 0.5, video identity 0.697, ceiling about 0.75.",
            fontsize=9, color=INK, va="top")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=150, bbox_inches="tight")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
