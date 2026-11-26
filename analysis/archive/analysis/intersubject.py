"""Does aligning the participants on the video they share improve the delivered ensemble? EXPLORATORY.

    python analysis/pretrain_seeds.py ... --isc --out out/confirmation/pretrain_seeds_isc.json
    python analysis/archive/analysis/intersubject.py --base out/confirmation/pretrain_seeds --isc out/confirmation/pretrain_seeds_isc
        --out out/confirmation/intersubject.json

Run after the one-shot confirmatory analysis: every number here is exploratory. The alignment of
the delivered model only brings together the brain and the body of one person at one moment.
CLISA (Shen et al. 2023, IEEE Trans. Affective Computing 14(3), arXiv:2109.09559) brings together
the EEG of different persons who watch the same video; the heart and the eyes of viewers also
synchronise (Madsen and Parra 2022, PNAS Nexus). Here a second term is added to the alignment
(analysis/pretrain.py, train_isc): for each modality, the windows of two training participants on
the same video are positives, those on other videos negatives. Nothing else changes: same seeds
(1 to 5), same groups of participants, same encoders, same number of epochs, same regression.

What this uses: the identity of the video of the training trials, during training only. The
ratings are not read by the alignment, and the delivered prediction still reads the physiology
only. The participants of the test group and their videos never enter the term.
What it cannot show: the test participants watch videos that the training participants also
watched. A gain may come from encoders that recognise the video; it says nothing about videos
that nobody has seen.

Compared, for `fusion_pre`, on the same trials: the ensemble of the five seeds with the term
against the ensemble of the five seeds without it (the delivered one).
Rule, written before the run: the term is delivered only if the ensemble with it minus the
ensemble without it is positive and its interval excludes zero (participants resampled).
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
from longer import load, summarise  # noqa: E402


def compare(base: dict[int, dict], isc: dict[int, dict], n_boot: int = 2000, seed: int = 0) -> dict:
    """longer.summarise with the names of this comparison."""
    r = summarise(base, isc, n_boot, seed)
    d = r["long_minus_short"]
    return {"seeds": r["seeds"], "n_trials": r["n_trials"], "n_participants": r["n_participants"], "model": r["model"],
            "without": r["short"], "with": r["long"], "with_minus_without": d,
            "rule": {"text": "deliver the inter-subject term only if the ensemble with it minus the ensemble "
                             "without it is positive and its interval excludes zero",
                     "deliver_the_term": bool(d["ci"][0] > 0)}}


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--base", required=True, help="folder of the seed files of the delivered alignment")
    p.add_argument("--isc", required=True, help="folder of the seed files with the inter-subject term")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    results = {"code_version": confirm.code_version(), "status": "complete", "exploratory": True,
               **compare(load(a.base), load(a.isc))}
    Path(a.out).write_text(json.dumps(confirm._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
