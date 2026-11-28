"""Figures of the article, drawn from the result files only (nothing is fitted here).

Figure 1 (effects): the estimate and its 95 % interval for
  H1  exponent against rated arousal: the confirmatory test, then the placebo test on the trials
      that have a neighbour (rating of the same trial, of the previous one, of the next one);
  H3  exponent against the change of heart rate: the confirmatory test, then the sessions with
      little and with much heartbeat artefact in the EEG, and the model's estimate without any.
  The two panels have their own axis: the units differ (per rating point, per beat per minute).
  Only the first row of each panel is confirmatory; the others are exploratory and labelled so.
Figure 2 (prediction, exploratory): balanced accuracy of the leak-free prediction of rated arousal
  per set of signals, participants and videos left out, with its 95 % interval.
Figure 3 (multimodal model, exploratory): on the left, the balanced accuracy of the two-signal
  model and of the multimodal model at each step that was kept (participants left out, the same
  trials); on the right, what each change that was tried adds, as a paired difference on these
  trials, with its 95 % interval. A filled dot is a difference whose interval excludes zero.
  One of the changes uses an external dataset, BBBD (Madsen, Kuppa, Parra 2025, bioRxiv,
  doi:10.1101/2025.04.29.651259; Zenodo, doi:10.5281/zenodo.19241964, CC-BY-4.0): it is cited on
  the figure. Drawn only when the six result files of the model exist.

Each figure is written as PNG and PDF, with the table of the plotted values next to it (CSV).
The figures hold group estimates only, no participant data.

    python analysis/experiments/article_figures.py --folder out/confirmation --out out/figures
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
SET_LABELS = {"heart_eda": "Cœur et conductance", "body": "Signaux du corps", "eyes": "Mouvements des yeux",
              "aperiodic": "Exposant et offset EEG", "band": "Puissance par bande", "band_corrected":
              "Puissance au-dessus du fond 1/f", "eeg": "EEG (apériodique et bandes)", "all": "Tous les signaux",
              "body_aperiodic": "Corps et exposant EEG"}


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


def figure_prediction(sets: pd.DataFrame, out: Path) -> None:
    fig, a = plt.subplots(figsize=(5.4, 3.3), facecolor=SURFACE)
    _style(a)
    a.set_axisbelow(True)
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
    a.set_title("Personnes et vidéos jamais vues", loc="left", fontsize=10, color=INK, fontweight="bold")
    fig.text(0.01, 0.01, "Analyses exploratoires. Régression logistique, cible : note au-dessus de la médiane de la "
             "personne. Barres : intervalles à 95 %.", fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200, facecolor=SURFACE)
    plt.close(fig)


MODEL_FILES = ("fusion", "finetune", "scalp", "pretrain", "pretrain_seeds", "ensemble")


def model_rows(r: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The steps of the multimodal model (levels) and the changes that were tried (paired differences).

    r: the content of the MODEL_FILES, by name.
    """
    two, seeds, ens = r["fusion"]["models"]["heart_eda"], r["pretrain_seeds"], r["ensemble"]["models"]["fusion_pre"]
    steps = pd.DataFrame([
        ("heart_eda", "Cœur et conductance seuls", two["balanced_accuracy"], *two["ci"]),
        ("fusion", "Fusion des quatre signaux", seeds["mean"]["fusion"], *seeds["mean_ci"]["fusion"]),
        ("fusion_pre", "+ alignement sur plus d'enregistrements", seeds["mean"]["fusion_pre"],
         *seeds["mean_ci"]["fusion_pre"]),
        ("ensemble", "+ moyenne de cinq modèles (livré)", ens["ensemble"], *ens["ensemble_ci"]),
    ], columns=["step", "label", "balanced_accuracy", "lo", "hi"])

    def diff(name, label, d, kept):
        return name, label, d["difference"], *d["ci"], bool(d["ci"][0] > 0), kept
    pre = r["pretrain"]["differences"]
    changes = pd.DataFrame([
        diff("finetune", "Encodeurs entraînés avec les notes", r["finetune"]["differences"]["finetune_minus_fusion"], False),
        diff("scalp", "Puissance de chaque électrode", r["scalp"]["differences"]["fusion_scalp_minus_fusion"], False),
        diff("dense", "Alignement sur les enregistrements entiers", pre["fusion_dense_minus_fusion"], False),
        diff("exploration", "+ participants d'exploration (5 graines)",
             {"difference": seeds["mean_difference"], "ci": seeds["ci"]}, True),
        diff("bbbd", "+ jeu externe BBBD", pre["fusion_bbbd_minus_fusion"], False),
        diff("ensemble", "Moyenne de cinq modèles, contre un seul", ens, True),
    ], columns=["change", "label", "difference", "lo", "hi", "excludes_zero", "kept"])
    return steps, changes


def figure_model(steps: pd.DataFrame, changes: pd.DataFrame, out: Path) -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.6, 3.5), facecolor=SURFACE, gridspec_kw={"width_ratios": (1, 1.25)})
    for ax in (a, b):
        _style(ax)
        ax.set_axisbelow(True)
        ax.xaxis.grid(True, color=GRID, lw=0.6)
    comma = lambda v, f: f.format(v).replace(".", ",")   # noqa: E731
    y = range(len(steps) - 1, -1, -1)
    a.axvline(50, color=MUTED, lw=1)
    for yi, r in zip(y, steps.itertuples()):
        a.plot([100 * r.lo, 100 * r.hi], [yi, yi], color=SERIES[0], lw=2, solid_capstyle="round")
        a.plot(100 * r.balanced_accuracy, yi, "o", ms=8, color=SURFACE, mec=SERIES[0], mew=2)
        a.annotate(comma(100 * r.balanced_accuracy, "{:.1f} %"), (100 * r.hi, yi), xytext=(5, 0),
                   textcoords="offset points", va="center", fontsize=8, color=INK)
    a.set_yticks(list(y), list(steps.label), color=INK, fontsize=8.5)
    a.set_ylim(-0.6, len(steps) - 0.4)
    a.set_xlim(49, 100 * steps.hi.max() + 1.6)
    a.set_xlabel("Exactitude équilibrée (%), le hasard est à 50 %", fontsize=8.5, color=MUTED)
    a.set_title("Le modèle, étape par étape", loc="left", fontsize=10, color=INK, fontweight="bold")
    y = range(len(changes) - 1, -1, -1)
    b.axvline(0, color=MUTED, lw=1)
    for yi, r in zip(y, changes.itertuples()):
        b.plot([100 * r.lo, 100 * r.hi], [yi, yi], color=SERIES[0], lw=2, solid_capstyle="round")
        b.plot(100 * r.difference, yi, "o", ms=8, color=SERIES[0] if r.excludes_zero else SURFACE, mec=SERIES[0], mew=2)
        b.annotate(comma(round(100 * r.difference, 1) + 0.0, "{:+.1f}").replace("-", "−").replace("+0,0", "0,0"),
                   (100 * r.hi, yi), xytext=(5, 0), textcoords="offset points",
                   va="center", fontsize=8, color=INK)
    b.set_yticks(list(y), list(changes.label), color=INK, fontsize=8.5)
    b.set_ylim(-0.6, len(changes) - 0.4)
    b.set_xlim(100 * changes.lo.min() - 0.3, 100 * changes.hi.max() + 0.8)
    b.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace("-", "−").replace(".", ",")))
    b.set_xlabel("Écart d'exactitude (points), sur les mêmes essais", fontsize=8.5, color=MUTED)
    b.set_title("Ce que chaque changement apporte", loc="left", fontsize=10, color=INK, fontweight="bold")
    fig.text(0.01, 0.045, "Analyses exploratoires, personnes jamais vues, cible : note au-dessus de la médiane de la "
             "personne. Barres : intervalles à 95 %. Point plein : l'intervalle exclut zéro.", fontsize=7.5, color=MUTED)
    fig.text(0.01, 0.005, "BBBD : Madsen, Kuppa, Parra (2025), bioRxiv, doi:10.1101/2025.04.29.651259 ; données "
             "Zenodo, doi:10.5281/zenodo.19241964.", fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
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
    sets.to_csv(out / "figure2_prediction_sets.csv", index=False)
    figure_prediction(sets, out / "figure2_prediction")
    if all((folder / f"{name}.json").exists() for name in MODEL_FILES):
        steps, changes = model_rows({name: _first(folder, name) for name in MODEL_FILES})
        steps.to_csv(out / "figure3_model_steps.csv", index=False)
        changes.to_csv(out / "figure3_model_changes.csv", index=False)
        figure_model(steps, changes, out / "figure3_model")
    print(f"wrote the figures in {out}")


if __name__ == "__main__":
    main()
