"""Does each member of the delivered model help it? EXPLORATORY.

    python analysis/experiments/members_loo.py --sessions out/confirmation --split analysis/config/split_v1.json \
        --fusion out/confirmation/pretrain_seeds_gpu --body out/confirmation/pretrain_seeds_combined_emb \
        --jepa out/confirmation/pretrain_seeds_jepa160_lag6 --out out/confirmation/members_loo.json
    # seeds 6 to 10: the *_new seed files

Fifty-third test, written on 27 November 2026 before any run. The delivered model is the mean of five
members (fusion, body, logistic, boosting, jepa read 6 s later), weighted trials, the place in the session,
then the shift by the session's median (analysis/representation/stack.py, `jepa`). For each member, the same model
without it (mean of the four others, then the shift) is compared with the five, on the same trials. The C
chosen for the fusion on 27 November is not reproduced here (C = 1, as in analysis/representation/stack.py).
A member is called useful when the five minus the four without it is positive with a 95 % interval
excluding zero (participants resampled), harmful when the interval lies below zero; with five members the
interval is Bonferroni-corrected (99 %). Only seeds 1 to 5 AND 6 to 10 together decide.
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
from jepa_lag import difference  # noqa: E402

NAMES = ("fusion", "body", "logistic", "boosting", "jepa")


def compare(keep: dict, session: np.ndarray, n_boot: int = 2000) -> dict:
    from threshold import shift
    y, who, parts = keep["y"], keep["who"], keep["parts"]
    level = 1 - 0.05 / len(NAMES)
    five = shift(np.mean([parts[n] for n in NAMES], axis=0), session)
    out = {}
    for n in NAMES:
        four = shift(np.mean([parts[m] for m in NAMES if m != n], axis=0), session)
        d = difference(y, five, four, who, n_boot=n_boot, level=level)
        out[n] = {"five_minus_without": d, "useful_on_these_seeds": bool(d["ci"][0] > 0),
                  "harmful_on_these_seeds": bool(d["ci"][1] < 0)}
    return out


def main(argv: Sequence[str] | None = None) -> None:
    from blend import scored_measures
    from longer import load
    from negatives import load as load_sessions
    from stack import position_of, sessions_of, summarise
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for arg in ("--sessions", "--split", "--fusion", "--body", "--jepa", "--out"):
        p.add_argument(arg, required=True)
    p.add_argument("--extra", default=str(ROOT / "out" / "exploration_v2"))
    p.add_argument("--participants", default=str(ROOT / "data" / "participants_train.csv"))
    a = p.parse_args(argv)
    trials, sessions, _ = load_sessions(a.sessions, a.extra, a.split, a.participants)
    _, _, hand = scored_measures(trials, sessions)
    session = sessions_of(trials, sessions)
    keep = {}
    got = summarise(load(a.fusion), load(a.body), hand["measures"], keep=keep, session=session,
                    weigh_trials=True, position=position_of(trials, sessions), jepa=load(a.jepa))
    results = {"code_version": confirm.code_version(), "status": "complete", "exploratory": True,
               "seeds": got["seeds"], "n_trials": got["n_trials"], "five": got["models"]["jepa"],
               "without_each": compare(keep, session)}
    Path(a.out).write_text(json.dumps(confirm._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")
    print(f"wrote {a.out}", {n: (round(v["five_minus_without"]["difference"], 4),
                                 [round(c, 4) for c in v["five_minus_without"]["ci"]]) for n, v in results["without_each"].items()})


if __name__ == "__main__":
    main()
