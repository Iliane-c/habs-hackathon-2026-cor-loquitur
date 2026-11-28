"""Does the JEPA read better when its embeddings are kept from collapsing at every step? EXPLORATORY.

    python analysis/pretrain_seeds.py --sessions out/confirmation --extra out/exploration_v2 \
        --split analysis/config/split_v1.json --embeddings --jepa --epochs 160 --jepa-regulariser vicreg \
        --out out/confirmation/pretrain_seeds_jepa160_vicreg.json        # the same with sigreg
    python analysis/archive/analysis/jepa_reg.py --sessions out/confirmation --split analysis/config/split_v1.json \
        --fusion out/confirmation/pretrain_seeds_gpu --body out/confirmation/pretrain_seeds_combined_emb \
        --jepa out/confirmation/pretrain_seeds_jepa160 \
        --regularised vicreg=out/confirmation/pretrain_seeds_jepa160_vicreg \
                      sigreg=out/confirmation/pretrain_seeds_jepa160_sigreg \
        --out out/confirmation/jepa_reg.json
    # seeds 6 to 10: the *_new seed files, with --regularised holding only the terms that passed on seeds 1 to 5

Forty-sixth test, written on 26 November 2026 before any run. Source: docs/ETAT_DE_L_ART_JEPA.md, parts 0 and
2.2. The JEPA of the delivered model did not collapse by its rule, but its smallest spread (mean over
dimensions of the standard deviation of the unit embeddings) was 0.027 at 40 epochs and 0.048 at 160, against
1/sqrt(32) = 0.177 for isotropic unit vectors: a dimensional collapse. Going from 40 to 160 epochs halved the
gap of the JEPA member to the contrastive member (-0.0085 then -0.0039). The variance term of the forty-second
test was a fallback used only below the collapse level, and was never used.

The changes (analysis/jepa.py, `regulariser`; everything else is the JEPA of the delivered model: 160 epochs,
two-layer predictors, the same seeds, groups and trials, no lag):
  vicreg  VICReg's variance and covariance terms at every step, the EMA target kept; VICReg's own weights.
  sigreg  LeJEPA: no EMA target, no stop-gradient, SIGReg with LeJEPA's default weight 0.05.
Only these two, with these settings, fixed here before any run.

Rule, written before the run, the same as the forty-fifth test (analysis/jepa_lag.py):
  primary    for each term, the regularised JEPA member minus the JEPA member without it. The term helps
             only if the difference is positive and its interval excludes zero on seeds 1 to 5, with a
             98.75 % interval (Bonferroni over the two terms), then again on seeds 6 to 10 for the terms that
             passed (95 % for one, 98.75 % for two).
  diagnostic reported, decided on by nobody: the smallest spread of each set; a term that does not raise it
             above 0.048 did not do what it is for, whatever its score.
  secondary  reported, not decided on: the regularised member minus the contrastive member, and the
             five-member model with it minus the four members (the project's rule decides any delivery).
If the lag of the forty-fifth test passes, combining it with a term that passes is a new test with its own rule.
The output holds no value of a single participant or session.
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT))
import confirm  # noqa: E402
from jepa import COLLAPSE_LEVEL, REGULARISERS  # noqa: E402
from jepa_lag import difference, members  # noqa: E402

SPREAD_BEFORE = 0.048          # the smallest spread of the delivered JEPA, 160 epochs, seeds 1 to 5


def compare(base: dict, regularised: dict[str, dict], n_boot: int = 2000, seed: int = 0) -> dict:
    """`base` and each value of `regularised`: the `keep` of stack.summarise (proba, y, who) of one JEPA set."""
    y, who = base["y"], base["who"]
    level = 1 - 0.05 / len(regularised)
    out = {}
    for name, got in sorted(regularised.items()):
        assert np.array_equal(got["y"], y) and np.array_equal(got["who"], who), "not the same trials"
        p, q = got["proba"], base["proba"]
        primary = difference(y, p["jepa_member"], q["jepa_member"], who, level, n_boot, seed)
        out[name] = {
            "regularised_minus_plain_member": primary,
            "regularised_minus_fusion_member": difference(y, p["jepa_member"], p["fusion_member"], who, 0.95, n_boot, seed),
            "five_regularised_minus_four": difference(y, p["jepa"], p["position"], who, 0.95, n_boot, seed),
            "five_regularised_minus_five": difference(y, p["jepa"], q["jepa"], who, 0.95, n_boot, seed),
            "the_term_helps_on_these_seeds": bool(primary["ci"][0] > 0)}
    return out


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--sessions", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--fusion", required=True)
    p.add_argument("--body", required=True)
    p.add_argument("--jepa", required=True, help="seed files of the JEPA without the term (160 epochs)")
    p.add_argument("--regularised", nargs="+", required=True, help="TERM=folder of the seed files of the regularised JEPA")
    p.add_argument("--out", required=True)
    p.add_argument("--extra", default=str(ROOT / "out" / "exploration_v2"))
    p.add_argument("--participants", default=str(ROOT / "data" / "participants_train.csv"))
    a = p.parse_args(argv)
    folders = dict(item.split("=", 1) for item in a.regularised)
    assert set(folders) <= set(REGULARISERS), f"only the terms {REGULARISERS} were written before the run"
    base, regularised, models, spread, n = members(a, Path(a.jepa), folders)
    results = {"code_version": confirm.code_version(), "status": "complete", "exploratory": True, **n,
               "terms": sorted(folders), "min_spread": spread, "spread_before": SPREAD_BEFORE,
               "spread_raised": {k: bool(v > SPREAD_BEFORE) for k, v in spread.items() if k != "0"},
               "collapse_level": COLLAPSE_LEVEL, "models": models, "comparisons": compare(base, regularised),
               "rule": {"text": "a term helps the JEPA only if the regularised member minus the member without it is "
                                "positive with an interval excluding zero (98.75 % for two terms) on seeds 1 to 5, "
                                "then on seeds 6 to 10 for the terms that passed"}}
    Path(a.out).write_text(json.dumps(confirm._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
