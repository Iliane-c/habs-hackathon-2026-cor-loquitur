"""Does a JEPA with the body read 6 or 8 s after the brain improve the model? EXPLORATORY.

    python analysis/representation/pretrain_seeds.py --sessions out/confirmation --extra out/exploration_v2 \
        --split analysis/config/split_v1.json --embeddings --jepa --epochs 160 --jepa-lag 6 \
        --out out/confirmation/pretrain_seeds_jepa160_lag6.json          # the same with --jepa-lag 8
    python analysis/experiments/jepa_lag_long.py --sessions out/confirmation --split analysis/config/split_v1.json \
        --fusion out/confirmation/pretrain_seeds_gpu --body out/confirmation/pretrain_seeds_combined_emb \
        --jepa out/confirmation/pretrain_seeds_jepa160 \
        --lagged 6=out/confirmation/pretrain_seeds_jepa160_lag6 8=out/confirmation/pretrain_seeds_jepa160_lag8 \
        --out out/confirmation/jepa_lag_long.json
    # seeds 6 to 10: the *_new seed files, with --lagged holding only the lags that passed on seeds 1 to 5

Forty-seventh test, written on 27 November 2026 after the forty-fifth (analysis/experiments/jepa_lag.py) and before any
run of these lags. The forty-fifth test failed its rule, but its numbers rose with the lag: the lagged JEPA
member minus the unlagged one was -0.0050 at 2 s and +0.0014 at 4 s, and the five-member model minus the four
members -0.0037 at 2 s and +0.0027 at 4 s (interval containing zero). This test was chosen after seeing those
numbers, so it is exploratory and only its own seeds can support it.

The change is the one of the forty-fifth test (analysis/representation/variants.py, `lagged`) with two lags only, fixed here:
6 s and 8 s. Everything else is the JEPA of the delivered model.

Rule, written before the run. The criterion is the one that decides a delivery, not the member alone:
  primary    for each lag, the five-member model with the lagged JEPA minus the four members (`position`).
             The lag is kept only if the difference is positive and its interval excludes zero on seeds 1 to 5,
             with a 98.75 % interval (Bonferroni over the two lags), then again on seeds 6 to 10 for the lags
             that passed (95 % for one lag, 98.75 % for two).
  secondary  reported, not decided on: the lagged member minus the unlagged member and minus the contrastive
             member, the five-member model with the lagged JEPA minus the delivered five, and the smallest spread.
A collapsed JEPA stops the run.

Forty-eighth test, added on 27 November 2026 after the forty-seventh failed (five minus four: +0.0012 at 6 s,
-0.0008 at 8 s; lagged minus unlagged member: -0.0050, +0.0014, +0.0073, -0.0041 at 2, 4, 6, 8 s). One lag
only, 5 s, chosen from those numbers: run alone (`--lagged 5=...`), the same primary with a 95 % interval.
Since five lags have now been looked at, a pass on seeds 1 to 5 counts for nothing until seeds 6 to 10 repeat it.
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
from jepa import COLLAPSE_LEVEL  # noqa: E402
from jepa_lag import difference, members  # noqa: E402

LAGS = (5, 6, 8)                 # 5: the forty-eighth test, run alone


def compare(base: dict, lagged: dict[int, dict], n_boot: int = 2000, seed: int = 0) -> dict:
    """`base` and each value of `lagged`: the `keep` of stack.summarise (proba, y, who) of one JEPA set."""
    y, who = base["y"], base["who"]
    level = 1 - 0.05 / len(lagged)
    out = {}
    for lag, got in sorted(lagged.items()):
        assert np.array_equal(got["y"], y) and np.array_equal(got["who"], who), "not the same trials"
        p, q = got["proba"], base["proba"]
        primary = difference(y, p["jepa"], p["position"], who, level, n_boot, seed)
        out[str(lag)] = {
            "five_lagged_minus_four": primary,
            "lagged_minus_unlagged_member": difference(y, p["jepa_member"], q["jepa_member"], who, 0.95, n_boot, seed),
            "lagged_minus_fusion_member": difference(y, p["jepa_member"], p["fusion_member"], who, 0.95, n_boot, seed),
            "five_lagged_minus_five": difference(y, p["jepa"], q["jepa"], who, 0.95, n_boot, seed),
            "the_lag_helps_on_these_seeds": bool(primary["ci"][0] > 0)}
    return out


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
               "models": models, "comparisons": compare(base, lagged),
               "rule": {"text": "a lag is kept only if the five-member model with the lagged JEPA minus the four "
                                "members is positive with an interval excluding zero (98.75 % for two lags) on "
                                "seeds 1 to 5, then on seeds 6 to 10 for the lags that passed"}}
    Path(a.out).write_text(json.dumps(confirm._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
