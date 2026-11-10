"""Cleaning subset: a reproducible draw of confirmation participants, proportional to cohort size."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def clean_subset(split: dict, n: int = 30, seed: int = 1, cohort_of: dict | None = None) -> list[str]:
    """`n` participants drawn from split["confirmation"], stratified by cohort in proportion.

    Quotas are floor(n * share), the remainder going to the largest fractional parts (ties:
    first cohort). A missing or NaN cohort forms the stratum "unknown". Without `cohort_of` (participant -> cohort) all participants form one stratum.
    """
    pool = sorted(split["confirmation"])
    strata: dict = {}
    for p in pool:
        c = (cohort_of or {}).get(p)
        strata.setdefault("unknown" if c is None or c != c else c, []).append(p)   # c != c: NaN
    n = min(n, len(pool))
    keys = sorted(strata, key=str)
    exact = [n * len(strata[k]) / len(pool) for k in keys]
    quota = [int(x) for x in exact]
    for i in sorted(range(len(keys)), key=lambda i: (quota[i] - exact[i], i))[:n - sum(quota)]:
        quota[i] += 1
    rng = np.random.default_rng(seed)
    chosen = []
    for k, q in zip(keys, quota):
        chosen += [strata[k][i] for i in rng.choice(len(strata[k]), size=q, replace=False)]
    return sorted(chosen)


def main(argv: list[str] | None = None) -> None:
    """Draw the subset from a split file and write {"participants", "seed", "n"} as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--labels", default="data/labels_train.csv", help="gives each participant's cohort")
    args = parser.parse_args(argv)
    split = json.loads(Path(args.split).read_text())
    labels = Path(args.labels)
    if not labels.exists():
        raise SystemExit(f"labels file not found: {labels} (needed for the cohort strata; pass --labels)")
    cohort_of = pd.read_csv(labels, na_values=["TESTSUBJECT"]).groupby("participant_id")["cohort"].first().to_dict()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"participants": clean_subset(split, 30, 1, cohort_of), "seed": 1, "n": 30,
                                "stratified": True}, indent=1))


if __name__ == "__main__":
    main()
