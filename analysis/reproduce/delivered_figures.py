"""The score and the two parts of the delivered model (six members, 1 December 2026), for figures 2 and 4.

    python analysis/reproduce/delivered_figures.py                                    # about 1 h 20, CPU
    python analysis/reproduce/figures.py --results out/reproduce_delivered            # the figures

model_findings.py computed the findings on 25 November, with the `jepa` member read without lag and
without the muscle measures (0.567). This script recomputes, for the delivered model (`jepa` read 6 s
later, the muscle seen in the EEG among the measures of `logistic` and `boosting`, as in test 54,
analysis/experiments/emg_member.py at the git tag archive-2026-11-29; the sixth member `flow`, test 60;
`jepa` and `flow` on the peak-end summary, test 61, with the seed files of test 61), on seeds 1 to 5:

  score.json                   balanced accuracy of the delivered model ("delivered") and of its six
                               members (analysis/representation/stack.py), under "jepa_models" as figures.py reads it
  delivered.proba.npy          its out-of-fold probability, one value per scored trial
  two_parts.json               every signal and this probability on the clip's part and the person's part
                               (analysis/reproduce/two_parts.py)
  ceiling_delivered.json       the share of the variance of centred ratings it explains (analysis/readout/ceiling.py)

ceiling.json, components.json, hypotheses.json and faced.json are copied from out/reproduce/, which they
do not depend on the delivered model for (the ceiling, the hypotheses) or describe as of 25 November
(components). Descriptive: no rule is tested here. Aggregate values only, in out/reproduce_delivered/.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))   # two_parts.py, next to this file
from blend import scored_measures  # noqa: E402
from fusion import centre_rows  # noqa: E402
from pretrain import load as load_sessions  # noqa: E402
from pretrain_seeds import load_runs as load  # noqa: E402
from stack import _scored, position_of, sessions_of, summarise  # noqa: E402

import ceiling  # noqa: E402
import two_parts  # noqa: E402

O = ROOT / "out" / "confirmation"
REPRO = ROOT / "out" / "reproduce"
OUT = ROOT / "out" / "reproduce_delivered"
SPLIT = ROOT / "analysis" / "config" / "split_v1.json"
EMG = ["emg_frontal_video", "emg_central_video", "emg_posterior_video"]


def _plain(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    trials, sessions, _ = load_sessions(str(O), str(ROOT / "out" / "exploration_v2"), str(SPLIT),
                                        str(ROOT / "data" / "participants_train.csv"))
    y, who, hand = scored_measures(trials, sessions)
    t, _, scored = _scored(trials, sessions)
    emg = np.nan_to_num(centre_rows(t[EMG].to_numpy(float)[scored], who))   # as in test 54
    x = np.column_stack([hand["measures"], emg])
    keep = {}
    print("[1/3] score of the delivered model and its members (seeds 1-5)", flush=True)
    res = summarise(load(O / "pretrain_seeds_gpu"), load(O / "pretrain_seeds_combined_emb"), x,
                    session=sessions_of(trials, sessions), weigh_trials=True,
                    position=position_of(trials, sessions), jepa=load(O / "pretrain_seeds_jepa160_lag6_pe"),
                    flow=load(O / "pretrain_seeds_flowcon160_lag6_pe"), peak_end=True, keep=keep)
    m = res["models"]
    res["jepa_models"] = {**m, "jepa_member": m["jepa_pe_member"], "flow_member": m["flow_pe_member"],
                          "delivered": m["flow_sixth_pe"]}
    (OUT / "score.json").write_text(json.dumps(res, indent=1, default=_plain), encoding="utf-8")
    proba = OUT / "delivered.proba.npy"
    np.save(proba, keep["proba"]["flow_sixth_pe"])
    print("delivered model:", round(m["flow_sixth_pe"]["balanced_accuracy"], 4), m["flow_sixth_pe"]["ci"], flush=True)
    for f in ("ceiling.json", "components.json", "hypotheses.json", "faced.json"):
        if (REPRO / f).exists():
            shutil.copy(REPRO / f, OUT / f)
    common = ["--sessions", str(O), "--split", str(SPLIT)]
    print("[2/3] the two parts", flush=True)
    two_parts.main([*common, "--proba", str(proba), "--out", str(OUT)])
    print("[3/3] share of variance explained", flush=True)
    ceiling.main([*common, "--fusion", str(O / "pretrain_seeds_gpu"), "--body", str(O / "pretrain_seeds_combined_emb"),
                  "--out", str(OUT / "ceiling_delivered.json"), "--proba", str(proba)])


if __name__ == "__main__":
    main()
