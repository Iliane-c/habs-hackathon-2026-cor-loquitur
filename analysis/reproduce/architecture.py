"""Draw the architecture of the delivered arousal model (docs/MODEL_ARCHITECTURE.md).

    python analysis/reproduce/architecture.py      # writes figures/architecture.png and architecture_compact.png

architecture.png is the full diagram; architecture_compact.png is a condensed one for the report.
Diagrams only: they read no data. What they show is model/MODEL_CARD.md and model/combined.py.
Every text is shrunk until it fits inside its box, so no text overflows.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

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
            "balanced accuracy 0.574 (seeds 1-5)\n(chance 0.5, video 0.697).", fontsize=13, color=INK, va="top",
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


def main() -> None:
    full()
    compact()


if __name__ == "__main__":
    main()
