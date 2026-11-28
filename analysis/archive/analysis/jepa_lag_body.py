"""Does a JEPA with one lag per body modality, taken from the literature, improve the model? EXPLORATORY.

    python analysis/pretrain_seeds.py --sessions out/confirmation --extra out/exploration_v2 \
        --split analysis/config/split_v1.json --embeddings --jepa --epochs 160 --jepa-lags heart=2 resp=4 eda=4 \
        --out out/confirmation/pretrain_seeds_jepa160_lagbody.json
    python analysis/archive/analysis/jepa_lag_body.py --sessions out/confirmation --split analysis/config/split_v1.json \
        --fusion out/confirmation/pretrain_seeds_gpu --body out/confirmation/pretrain_seeds_combined_emb \
        --jepa out/confirmation/pretrain_seeds_jepa160 --lagged out/confirmation/pretrain_seeds_jepa160_lagbody \
        --out out/confirmation/jepa_lag_body.json
    # seeds 6 to 10: the *_new seed files

Forty-ninth test, written on 27 November 2026 and WITHDRAWN BEFORE ANY RESULT: its run was stopped after a
few minutes, no seed file was finished and nothing was compared. Kept so that the record is whole.

The lags below were fixed from the literature, but the heart's was the wrong response: 2 s is the orienting
deceleration of the heart rate, which follows attention and novelty, not arousal. Arousal shows in the
acceleration that follows, around 3 to 6 s (the triphasic response to emotional pictures), as the skin
conductance response does (onset within about 3 s, peak around 4 to 6 s); no agreed latency was found for
the breathing. Corrected, the lags fall near the single lag of 5 or 6 s already run by the forty-seventh and
forty-eighth tests (analysis/jepa_lag_long.py), so the test would have said almost nothing new.
  heart  2 s  (the withdrawn value)
  resp   4 s  no agreed latency
  eda    4 s  the skin conductance response
Rule as written then: the five-member model with this JEPA minus the four members, positive with a 95 %
interval excluding zero on seeds 1 to 5, then on seeds 6 to 10. The configuration is still runnable
(--jepa-lags of analysis/pretrain_seeds.py, analysis/variants.py `lagged`); running it now would be a new test.
The output holds no value of a single participant or session.
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT))
import confirm  # noqa: E402
from jepa import COLLAPSE_LEVEL  # noqa: E402
from jepa_lag import members  # noqa: E402
from jepa_lag_long import compare  # noqa: E402

LAGS = {"heart": 2, "resp": 4, "eda": 4}       # s, fixed before the run
NAME = "heart2_resp4_eda4"


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for arg in ("--sessions", "--split", "--fusion", "--body", "--jepa", "--lagged", "--out"):
        p.add_argument(arg, required=True)
    p.add_argument("--extra", default=str(ROOT / "out" / "exploration_v2"))
    p.add_argument("--participants", default=str(ROOT / "data" / "participants_train.csv"))
    a = p.parse_args(argv)
    run = json.loads(Path(a.lagged).with_suffix(".json").read_text()) if Path(a.lagged).with_suffix(".json").exists() else {}
    assert run.get("jepa_lag", LAGS) == LAGS, f"the seed files were not trained with {LAGS}"
    base, lagged, models, spread, n = members(a, Path(a.jepa), {NAME: Path(a.lagged)})
    results = {"code_version": confirm.code_version(), "status": "complete", "exploratory": True, **n,
               "lags_s": LAGS, "min_spread": spread, "collapse_level": COLLAPSE_LEVEL, "models": models,
               "comparisons": compare(base, lagged),
               "rule": {"text": "kept only if the five-member model with this JEPA minus the four members is positive "
                                "with a 95 % interval excluding zero on seeds 1 to 5, then on seeds 6 to 10"}}
    Path(a.out).write_text(json.dumps(confirm._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
