"""Does the JEPA read better when the body is predicted a few seconds after the brain? EXPLORATORY.

    python analysis/representation/pretrain_seeds.py --sessions out/confirmation --extra out/exploration_v2 \
        --split analysis/config/split_v1.json --embeddings --jepa --epochs 160 --jepa-lag 2 \
        --out out/confirmation/pretrain_seeds_jepa160_lag2.json          # the same with --jepa-lag 4
    python analysis/experiments/jepa_lag.py --sessions out/confirmation --split analysis/config/split_v1.json \
        --fusion out/confirmation/pretrain_seeds_gpu --body out/confirmation/pretrain_seeds_combined_emb \
        --jepa out/confirmation/pretrain_seeds_jepa160 \
        --lagged 2=out/confirmation/pretrain_seeds_jepa160_lag2 4=out/confirmation/pretrain_seeds_jepa160_lag4 \
        --out out/confirmation/jepa_lag.json
    # seeds 6 to 10: the *_new seed files, with --lagged holding only the lags that passed on seeds 1 to 5

Forty-fifth test, written on 26 November 2026 before any run. Source: docs/ETAT_DE_L_ART_JEPA.md, part 2.1.
In CardioState-JEPA (arXiv:2608.12944, table 4), cross-modal latent prediction without its delay loses
5.6 points on ECG and 11.5 on PPG, and with the delay the JEPA beats SimCLR and BYOL on the same pipeline.
Our JEPA (analysis/representation/jepa.py) predicts each modality from the others in the same window, while the body
answers seconds after the event (the +2 and +4 s windows of the peak-end summary, analysis/representation/stack.py).

The change: the windows of the heart, the breathing and the skin start `lag` s after the window of the
brain (analysis/representation/variants.py, `lagged`), in the JEPA's training and at prediction; a trial whose later
window cannot be used keeps its window without lag, so the scored trials do not change. Everything else is
the JEPA of the delivered model: 160 epochs, EMA 0.99 to 1, two-layer predictors, 2 - 2 cos, the same
seeds, groups and trials. Two lags only, fixed here: 2 s (the lag of the contrastive test of variants.py)
and 4 s (the latest window of the peak-end summary). The lag is not learned.

Each JEPA member is refitted as in analysis/representation/stack.py (logistic regression on its embeddings, training
trials weighted by |rating - median|, mean over the seeds).

Rule, written before the run:
  primary    for each lag, the lagged JEPA member minus the JEPA member without lag. The lag helps the JEPA
             only if the difference is positive and its interval excludes zero on seeds 1 to 5, with a
             98.75 % interval (Bonferroni over the two lags), then again on seeds 6 to 10 for the lags
             that passed (95 % for one lag, 98.75 % for two).
  secondary  reported, not decided on: the lagged JEPA member minus the contrastive member (`fusion`),
             and the five-member model with the lagged JEPA minus the four members (`position`). Putting
             a lagged JEPA in the delivered model would need the project's rule on that second
             difference (positive, interval excluding zero, seeds 1 to 5 and 6 to 10).
A collapsed JEPA (analysis/representation/jepa.py, `collapsed`) stops the run, as in analysis/representation/stack.py.
The output holds no value of a single participant or session.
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
from fusion import _stats  # noqa: E402
from jepa import COLLAPSE_LEVEL  # noqa: E402
from pretrain_seeds import _balanced  # noqa: E402

import pandas as pd  # noqa: E402

LAGS = (2, 4)


def difference(y: np.ndarray, a: np.ndarray, b: np.ndarray, who: np.ndarray, level: float,
               n_boot: int = 2000, seed: int = 0) -> dict:
    """Balanced accuracy of a minus b on the same trials, with a `level` interval (participants resampled)."""
    codes, ids = pd.factorize(who)
    draws = np.random.default_rng(seed).integers(0, len(ids), (n_boot, len(ids)))
    sa, sb, everybody = _stats(y, a, codes, len(ids)), _stats(y, b, codes, len(ids)), np.arange(len(ids))
    boot = _balanced(sa, draws) - _balanced(sb, draws)
    tail = 100 * (1 - level) / 2
    return {"difference": float(_balanced(sa, everybody) - _balanced(sb, everybody)),
            "ci": [float(q) for q in np.nanpercentile(boot, [tail, 100 - tail])], "level": level}


def compare(base: dict, lagged: dict[int, dict], n_boot: int = 2000, seed: int = 0) -> dict:
    """`base` and each value of `lagged`: the `keep` of stack.summarise (proba, y, who) of one JEPA set."""
    y, who = base["y"], base["who"]
    level = 1 - 0.05 / len(lagged)
    out = {}
    for lag, got in sorted(lagged.items()):
        assert np.array_equal(got["y"], y) and np.array_equal(got["who"], who), "not the same trials"
        p, q = got["proba"], base["proba"]
        primary = difference(y, p["jepa_member"], q["jepa_member"], who, level, n_boot, seed)
        out[str(lag)] = {
            "lagged_minus_unlagged_member": primary,
            "lagged_minus_fusion_member": difference(y, p["jepa_member"], p["fusion_member"], who, 0.95, n_boot, seed),
            "five_lagged_minus_four": difference(y, p["jepa"], p["position"], who, 0.95, n_boot, seed),
            "five_lagged_minus_five": difference(y, p["jepa"], q["jepa"], who, 0.95, n_boot, seed),
            "the_lag_helps_on_these_seeds": bool(primary["ci"][0] > 0)}
    return out


def members(a: argparse.Namespace, base_folder: Path, folders: dict) -> tuple[dict, dict, dict, dict, dict]:
    """The `keep` of stack.summarise for the JEPA of `base_folder` and for each JEPA of `folders`, their models,
    the smallest spread of each, and the counts. A collapsed JEPA stops the run."""
    from blend import scored_measures
    from longer import load
    from negatives import load as load_sessions
    from stack import position_of, sessions_of, summarise
    spread = {}
    for name, folder in [("0", base_folder), *((str(k), v) for k, v in folders.items())]:
        stats = [json.loads(f.read_text()) for f in sorted(Path(folder).glob("seed*.collapse.json"))]
        assert stats, f"no collapse statistic in {folder}"
        if any(s["collapsed"] for s in stats):
            raise SystemExit(f"the JEPA of {folder} collapsed")
        spread[name] = min(v for s in stats for f in s["spread_per_fold"] for v in f.values())
    trials, sessions, _ = load_sessions(a.sessions, a.extra, a.split, a.participants)
    y, who, hand = scored_measures(trials, sessions)
    fusion, body = load(a.fusion), load(a.body)
    session, position = sessions_of(trials, sessions), position_of(trials, sessions)

    def kept(folder: Path) -> tuple[dict, dict]:
        mine = {}
        got = summarise(fusion, body, hand["measures"], keep=mine, session=session, weigh_trials=True,
                        position=position, jepa=load(folder))
        return mine, {n: got["models"][n] for n in ("jepa_member", "fusion_member", "position", "jepa")}
    base, base_models = kept(Path(base_folder))
    others, models = {}, {"0": base_models}
    for k, folder in sorted(folders.items()):
        others[k], models[str(k)] = kept(Path(folder))
    n = {"seeds": sorted(fusion), "n_trials": int(len(y)), "n_participants": int(len(set(who)))}
    return base, others, models, spread, n


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--sessions", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--fusion", required=True)
    p.add_argument("--body", required=True)
    p.add_argument("--jepa", required=True, help="seed files of the JEPA without lag (160 epochs)")
    p.add_argument("--lagged", nargs="+", required=True, help="LAG=folder of the seed files of the lagged JEPA")
    p.add_argument("--out", required=True)
    p.add_argument("--extra", default=str(ROOT / "out" / "exploration_v2"))
    p.add_argument("--participants", default=str(ROOT / "data" / "participants_train.csv"))
    a = p.parse_args(argv)
    folders = {int(k): Path(v) for k, v in (item.split("=", 1) for item in a.lagged)}
    assert set(folders) <= set(LAGS), f"only the lags {LAGS} were written before the run"
    base, lagged, models, spread, n = members(a, Path(a.jepa), folders)
    results = {"code_version": confirm.code_version(), "status": "complete", "exploratory": True,
               **n, "lags_s": sorted(folders), "min_spread": spread, "collapse_level": COLLAPSE_LEVEL,
               "models": models,
               "comparisons": compare(base, lagged),
               "rule": {"text": "the lag helps the JEPA only if the lagged member minus the member without lag is "
                                "positive with an interval excluding zero (98.75 % for two lags) on seeds 1 to 5, "
                                "then on seeds 6 to 10 for the lags that passed"}}
    Path(a.out).write_text(json.dumps(confirm._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
