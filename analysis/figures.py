"""Figures of the article, drawn from the result files only (nothing is fitted here).

Figure 1 (effects): the estimate and its 95 % interval for
  H1  exponent against rated arousal: the confirmatory test, then the placebo test on the trials
      that have a neighbour (rating of the same trial, of the previous one, of the next one);
  H3  exponent against the change of heart rate: the confirmatory test, then the sessions with
      little and with much heartbeat artefact in the EEG, and the model's estimate without any.
  The two panels have their own axis: the units differ (per rating point, per beat per minute).
  Only the first row of each panel is confirmatory; the others are exploratory and labelled so.
Figure 2 (prediction, exploratory): balanced accuracy of the leak-free prediction of rated arousal,
  (a) per set of signals, participants and videos left out, with its 95 % interval;
  (b) against the number of training participants (learning curve), participants left out.

Each figure is written as PNG and PDF, with the table of the plotted values next to it (CSV).
The figures hold group estimates only, no participant data.

    python analysis/figures.py --folder out/confirmation --out out/figures
"""
import argparse
import json
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator  # noqa: E402
import pandas as pd  # noqa: E402

SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#dddcd7"
SERIES = ("#2a78d6", "#eb6834", "#1baf7a")          # first three categorical slots: distinct for every pair
MARKERS = ("o", "s", "^")                           # shape repeats the colour, for print
SET_LABELS = {"heart_eda": "Cœur et conductance", "body": "Signaux du corps", "eyes": "Mouvements des yeux",
              "aperiodic": "Exposant et offset EEG", "band": "Puissance par bande", "band_corrected":
              "Puissance au-dessus du fond 1/f", "eeg": "EEG (apériodique et bandes)", "all": "Tous les signaux",
              "body_aperiodic": "Corps et exposant EEG"}
CURVE_SETS = ("heart_eda", "body", "aperiodic")


def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)


def _first(folder: Path, *names: str) -> dict:
    """The first of the named result files that exists and is complete."""
    for name in names:
        path = Path(folder) / f"{name}.json"
        if path.exists():
            content = json.loads(path.read_text(encoding="utf-8"))
            if content.get("status") == "complete":
                return content
    raise FileNotFoundError(f"none of {names} is a complete result file in {folder}")


def effect_rows(results: dict, checks: dict, counter: dict) -> pd.DataFrame:
    """The rows of figure 1: panel, label, kind, estimate, interval, p, number of trials."""
    def row(panel, label, kind, node, effect=None):
        pick = (lambda x: x[effect]) if effect else (lambda x: x)
        lo, hi = pick(node["ci"])
        return {"panel": panel, "label": label, "kind": kind, "beta": pick(node["beta"]), "lo": lo, "hi": hi,
                "p": pick(node["p"]), "n_trials": node.get("n_trials")}

    placebo, leak = checks["placebo"], counter["h3_leak"]
    return pd.DataFrame([
        row("H1", "Test de confirmation", "confirmatoire", results["h1"], "arousal_w"),
        row("H1", "Note du même essai", "exploratoire", placebo["own"], "arousal_w"),
        row("H1", "Note de l'essai précédent", "exploratoire", placebo["previous"], "arousal_w"),
        row("H1", "Note de l'essai suivant", "exploratoire", placebo["next"], "arousal_w"),
        row("H3", "Test de confirmation", "confirmatoire", results["h3"]),
        row("H3", "Sessions à faible artefact cardiaque", "exploratoire", leak["low"]),
        row("H3", "Sessions à fort artefact cardiaque", "exploratoire", leak["high"]),
        row("H3", "Estimation sans artefact", "exploratoire", leak["interaction"]["at_zero_leak"])])


def figure_effects(rows: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(6.6, 5.0), facecolor=SURFACE)
    titles = {"H1": ("H1 : exposant EEG et arousal noté", "Variation de l'exposant (en millièmes) par point de note"),
              "H3": ("H3 : exposant EEG et rythme cardiaque",
                     "Variation de l'exposant (en millièmes) par battement par minute")}
    for ax, (panel, g) in zip(axes, rows.groupby("panel", sort=False)):
        _style(ax)
        y = range(len(g) - 1, -1, -1)
        ax.axvline(0, color=MUTED, lw=1)
        for yi, r in zip(y, g.itertuples()):
            main = r.kind == "confirmatoire"
            ax.plot([r.lo, r.hi], [yi, yi], color=SERIES[0], lw=2, solid_capstyle="round")
            ax.plot(r.beta, yi, "o", ms=8, color=SERIES[0] if main else SURFACE, mec=SERIES[0], mew=2)
        ax.set_yticks(list(y), [f"{r.label}" for r in g.itertuples()], color=INK, fontsize=8.5)
        ax.set_ylim(-0.6, len(g) - 0.4)
        ax.xaxis.grid(True, color=GRID, lw=0.6)
        ax.xaxis.set_major_locator(MaxNLocator(6))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{1000 * v:+.0f}".replace("+0", "0")))
        ax.set_axisbelow(True)
        ax.set_title(titles[panel][0], loc="left", fontsize=10, color=INK, fontweight="bold")
        ax.set_xlabel(titles[panel][1], fontsize=8.5, color=MUTED)
    fig.text(0.01, 0.01, "Point plein : test de confirmation. Points creux : analyses exploratoires. "
             "Barres : intervalles à 95 %.", fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1), h_pad=1.6)
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200, facecolor=SURFACE)
    plt.close(fig)


def prediction_rows(decode: dict, scheme: str = "participants_videos", model: str = "logistic") -> pd.DataFrame:
    """Balanced accuracy and interval of every set of signals, best first."""
    rows = [{"set": name, "label": SET_LABELS.get(name, name), "balanced_accuracy": r[scheme][model]["balanced_accuracy"],
             "lo": r[scheme][model]["ci"][0], "hi": r[scheme][model]["ci"][1], "auc": r[scheme][model]["auc"],
             "p_perm": r[scheme][model].get("p_perm"), "n_trials": r[scheme][model]["n_trials"]}
            for name, r in decode["own"].items()]
    return pd.DataFrame(rows).sort_values("balanced_accuracy", ascending=False).reset_index(drop=True)


def curve_rows(learning: dict, scheme: str = "participants", model: str = "logistic") -> pd.DataFrame:
    """Balanced accuracy against the number of training participants, for the sets of CURVE_SETS."""
    rows = []
    for name in CURVE_SETS:
        if name not in learning["curve"]:
            continue
        c = learning["curve"][name]
        for size, r in c[scheme][model].items():
            rows.append({"set": name, "label": SET_LABELS.get(name, name),
                         "n_train": c["n_train_participants"] if size == "all" else int(size),
                         "balanced_accuracy": r["balanced_accuracy"]})
    return pd.DataFrame(rows)


def figure_prediction(sets: pd.DataFrame, curve: pd.DataFrame, out: Path) -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.3), facecolor=SURFACE, gridspec_kw={"width_ratios": [1, 1.1]})
    for ax in (a, b):
        _style(ax)
        ax.set_axisbelow(True)
    y = range(len(sets) - 1, -1, -1)
    a.axvline(50, color=MUTED, lw=1)
    for yi, r in zip(y, sets.itertuples()):
        a.plot([100 * r.lo, 100 * r.hi], [yi, yi], color=SERIES[0], lw=2, solid_capstyle="round")
        a.plot(100 * r.balanced_accuracy, yi, "o", ms=8, color=SURFACE, mec=SERIES[0], mew=2)
        a.annotate(f"{100 * r.balanced_accuracy:.1f} %".replace(".", ","), (100 * r.hi, yi), xytext=(5, 0),
                   textcoords="offset points",
                   va="center", fontsize=8, color=INK)
    a.set_yticks(list(y), list(sets.label), color=INK, fontsize=8.5)
    a.set_ylim(-0.6, len(sets) - 0.4)
    a.set_xlim(48, max(56, 100 * sets.hi.max() + 2))
    a.xaxis.grid(True, color=GRID, lw=0.6)
    a.set_xlabel("Exactitude équilibrée (%), le hasard est à 50 %", fontsize=8.5, color=MUTED)
    a.set_title("a. Personnes et vidéos jamais vues", loc="left", fontsize=10, color=INK, fontweight="bold")
    b.axhline(50, color=MUTED, lw=1)
    for i, (name, g) in enumerate(curve.groupby("set", sort=False)):
        g = g.sort_values("n_train")
        b.plot(g.n_train, 100 * g.balanced_accuracy, color=SERIES[i], lw=2, marker=MARKERS[i], ms=6,
               mec=SURFACE, mew=1.5, label=g.label.iloc[0])
        b.annotate(g.label.iloc[0], (g.n_train.iloc[-1], 100 * g.balanced_accuracy.iloc[-1]), xytext=(6, 0),
                   textcoords="offset points", va="center", fontsize=8, color=INK)
    b.set_xlim(0, curve.n_train.max() * 1.9 if len(curve) else 1)
    b.set_xticks([t for t in (0, 50, 100, 150, 200) if not len(curve) or t <= curve.n_train.max() + 10])
    b.set_ylim(49, 55)
    b.yaxis.grid(True, color=GRID, lw=0.6)
    b.set_xlabel("Participants dans l'apprentissage", fontsize=8.5, color=MUTED)
    b.set_ylabel("Exactitude équilibrée (%)", fontsize=8.5, color=MUTED)
    b.set_title("b. Plus de participants n'aide pas", loc="left", fontsize=10, color=INK, fontweight="bold")
    b.legend(loc="upper left", fontsize=7.5, frameon=False, labelcolor=MUTED, ncol=1)
    fig.text(0.01, 0.01, "Analyses exploratoires. Régression logistique, cible : note au-dessus de la médiane de la "
             "personne. Barres : intervalles à 95 %.", fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200, facecolor=SURFACE)
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--folder", required=True, help="folder holding the result files")
    p.add_argument("--out", required=True, help="folder of the figures")
    a = p.parse_args(argv)
    folder, out = Path(a.folder), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    effects = effect_rows(_first(folder, "results"), _first(folder, "checks"), _first(folder, "counter"))
    effects.to_csv(out / "figure1_effects.csv", index=False)
    figure_effects(effects, out / "figure1_effects")
    sets = prediction_rows(_first(folder, "decode", "decode_first"))
    curve = curve_rows(_first(folder, "learning", "learning_first"))
    sets.to_csv(out / "figure2_prediction_sets.csv", index=False)
    curve.to_csv(out / "figure2_prediction_curve.csv", index=False)
    figure_prediction(sets, curve, out / "figure2_prediction")
    print(f"wrote the figures in {out}")


if __name__ == "__main__":
    main()
