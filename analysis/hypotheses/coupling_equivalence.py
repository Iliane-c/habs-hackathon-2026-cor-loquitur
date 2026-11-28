"""Is the brain-heart co-movement's share of the person's part smaller than what the model reads?
EXPLORATORY equivalence test, rule written before the run (25 November).

    python analysis/hypotheses/coupling_equivalence.py     # same trials as analysis/hypotheses/coupling_personal.py

coupling_personal.py found no link between the co-movement e*h and the person's part ("not shown").
A null is not an absence: this test asks whether the link, if any, is smaller than a bound that matters.

Bound, fixed from a result older than this test: the delivered model reads the person's part at
r = 0.058 (analysis/readout/components.py, 24 November, seeds 1 to 5, the smaller of the two seed sets). The bound
was chosen after the 95 % intervals of coupling_personal.py were seen, but it is that number, not one
picked to pass. personal_part and e*h, both already centred within each person, are divided by their
standard deviation over all the trials, so the e*h coefficient is a standardised slope, comparable to a correlation (it is a partial
slope, adjusted for e and h, which the model's r is not).

Models A and B of coupling_personal.py, on the standardised outcome and co-movement; 90 % intervals (two
one-sided tests at 5 %) from 2 000 draws of the same pigeonhole bootstrap.

Rule. "The co-movement carries less of the person's part than the model reads" only if the 90 % interval
of the standardised e*h coefficient lies within (-0.058, +0.058) in A AND in B. Otherwise "undetermined".
Reported without a decision: the smallest symmetric bound the data would accept (the largest absolute end
of the 90 % interval), in A and B.
Interpretation note, written before: the exponent is noisy (split-half reliability about 0.24), so the
bound applies to the co-movement as measured per trial, not to a noise-free coupling.

The output holds no value of a single participant, session or clip.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
import coupling_personal as cp  # noqa: E402

BOUND = 0.058


def standardise(d: pd.DataFrame) -> pd.DataFrame:
    """personal_part and eh divided by their standard deviation over all the trials (both are centred
    within the person already), so the eh coefficient is a standardised slope."""
    return d.assign(personal_part=d.personal_part / d.personal_part.std(), eh=d.eh / d.eh.std())


def equivalence(d: pd.DataFrame, terms: Sequence[str], bound: float = BOUND, n_boot: int = 2000,
                seed: int = 0) -> dict:
    X = np.column_stack([np.ones(len(d)), *[d[t].to_numpy(float) for t in terms]])
    y = d.personal_part.to_numpy(float)
    k = 1 + list(terms).index("eh")
    est = cp._wls(X, y, np.ones(len(d)))[k]
    p_idx, people = pd.factorize(d.participant_id)
    v_idx, videos = pd.factorize(d.video)
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot)
    for b in range(n_boot):
        c1 = np.bincount(rng.integers(0, len(people), len(people)), minlength=len(people))
        c2 = np.bincount(rng.integers(0, len(videos), len(videos)), minlength=len(videos))
        boot[b] = cp._wls(X, y, (c1[p_idx] * c2[v_idx]).astype(float))[k]
    lo, hi = float(np.quantile(boot, 0.05)), float(np.quantile(boot, 0.95))
    return {"coef_std": float(est), "ci90": [lo, hi], "within_bound": bool(-bound < lo and hi < bound),
            "smallest_bound_accepted": float(max(abs(lo), abs(hi))), "n_trials": int(len(d))}


def main(argv: Sequence[str] | None = None) -> None:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--sessions", default=str(ROOT / "out" / "confirmation"))
    a.add_argument("--split", default=str(ROOT / "analysis" / "config" / "split_v1.json"))
    a.add_argument("--data", default=str(ROOT / "data"))
    a.add_argument("--boot", type=int, default=2000)
    a.add_argument("--out", default=str(ROOT / "out" / "reproduce" / "coupling_equivalence.json"))
    o = a.parse_args(argv)
    d = standardise(cp.load_design(o.sessions, o.split, o.data))
    import confirm
    res: dict = {"exploratory": True, "written": "25 November 2026, before the run", "bound": BOUND}
    for name, terms in cp.TERMS.items():
        res[name] = equivalence(d, terms, n_boot=o.boot)
    ok = all(res[m]["within_bound"] for m in cp.TERMS)
    res["rule"] = {"text": f"less than the model reads only if the 90 % interval lies within +/-{BOUND} in A and B",
                   "verdict": "smaller than the model's reading" if ok else "undetermined"}
    out = Path(o.out)
    out.write_text(json.dumps(confirm._json_safe(res), indent=1, allow_nan=False), encoding="utf-8")
    print("wrote", out)
    for m in cp.TERMS:
        r = res[m]
        print(m, f"coef {r['coef_std']:+.4f}  90% [{r['ci90'][0]:+.4f} ; {r['ci90'][1]:+.4f}]  "
                 f"within +/-{BOUND}: {r['within_bound']}  smallest bound {r['smallest_bound_accepted']:.4f}")
    print("verdict", res["rule"]["verdict"])


if __name__ == "__main__":
    main()
