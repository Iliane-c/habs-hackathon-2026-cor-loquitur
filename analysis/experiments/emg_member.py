"""Test 54: the muscle in the EEG as an input of the measure members. EXPLORATORY.

    python analysis/experiments/emg_member.py      # writes out/emg_test/emg_member.json (about 40 min, CPU)

Rule written on 28 November 2026, before any computation (run once; it was not met, and the candidate
was then delivered by decision of the author, model/reweight_combined.py --emg):
  Candidate   the delivered model (five members, trial weights, place in the session, session shift; the
              `jepa` member read 6 s later; fusion C at 1, as in stack.py) with three measures added to the
              per-trial measures of the `logistic` and `boosting` members: emg_frontal_video,
              emg_central_video, emg_posterior_video (mean log10 power 30-45 Hz of the EEG during the video,
              extraction/aperiodic.emg_proxy), centred within the participant like the other measures; a
              missing value becomes 0 (the participant's mean) so that the scored trials do not change.
  Reference   the same model without them, on the same 10,247 trials and the same groups.
  Rule        deliver only if candidate minus reference is positive with a 95 % interval excluding zero
              (participants resampled 2000 times) on seeds 1 to 5 AND on seeds 6 to 10.
  Then, whatever the verdict (descriptive): the slopes of the candidate's and the reference's probability
              on the clip's part and the person's part of the rating (analysis/reproduce/two_parts.py), to see
              which part the muscle adds.
  Written in advance: the muscle can follow the clip (a start, a loud sound) rather than the person.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out" / "emg_test"
sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401
sys.path.insert(0, str(ROOT))
from blend import scored_measures  # noqa: E402
from fusion import centre_rows, paired_difference  # noqa: E402
from pretrain import load as load_sessions  # noqa: E402
from pretrain_seeds import load_runs as load  # noqa: E402
from stack import _scored, position_of, sessions_of, summarise  # noqa: E402

O = ROOT / "out" / "confirmation"
EMG = ["emg_frontal_video", "emg_central_video", "emg_posterior_video"]
SEEDS = {"seeds_1_5": ("pretrain_seeds_gpu", "pretrain_seeds_combined_emb", "pretrain_seeds_jepa160_lag6"),
         "seeds_6_10": ("pretrain_seeds_gpu_new", "pretrain_seeds_combined_emb_new", "pretrain_seeds_jepa160_lag6_new")}


def main() -> None:
    trials, sessions, _ = load_sessions(str(O), str(ROOT / "out" / "exploration_v2"),
                                        str(ROOT / "analysis" / "config" / "split_v1.json"),
                                        str(ROOT / "data" / "participants_train.csv"))
    y, who, hand = scored_measures(trials, sessions)
    t, _, scored = _scored(trials, sessions)
    emg = centre_rows(t[EMG].to_numpy(float)[scored], who)
    print("missing EMG values set to 0:", int(np.isnan(emg).sum()), flush=True)
    emg = np.nan_to_num(emg)
    x = hand["measures"]
    session, position = sessions_of(trials, sessions), position_of(trials, sessions)
    OUT.mkdir(parents=True, exist_ok=True)
    out = {"rule": __doc__, "emg": EMG}
    probas = {}
    for name, (f, b, j) in SEEDS.items():
        fusion, body, jepa = load(O / f), load(O / b), load(O / j)
        got = {}
        for label, xm in (("reference", x), ("candidate", np.column_stack([x, emg]))):
            keep = {}
            summarise(fusion, body, xm, session=session, weigh_trials=True, position=position,
                      jepa=jepa, keep=keep)
            got[label] = keep["proba"]["jepa"]
            assert np.array_equal(keep["y"], y)
        d = paired_difference(y, got["candidate"], got["reference"], who, 2000, 0)
        half = np.full(len(y), 0.5)
        out[name] = {k: 0.5 + paired_difference(y, p, half, who, 200, 0)["difference"] for k, p in got.items()}
        out[name]["candidate_minus_reference"] = d
        out[name]["passes"] = bool(d["ci"][0] > 0 and d["difference"] > 0)
        probas[name] = got
        print(name, json.dumps(out[name]), flush=True)
    out["delivered_by_rule"] = out["seeds_1_5"]["passes"] and out["seeds_6_10"]["passes"]
    np.savez(OUT.joinpath("emg_proba.npz"), y=y, who=who,
             **{f"{s}_{k}": v for s, g in probas.items() for k, v in g.items()})
    OUT.joinpath("emg_member.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("delivered by rule:", out["delivered_by_rule"])


if __name__ == "__main__":
    main()
