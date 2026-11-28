"""Reproduce the main findings of the arousal model, in one command.

    python analysis/reproduce/model_findings.py            # about one hour on a laptop CPU
    python analysis/reproduce/figures.py                   # the two figures of analysis/reproduce/README.md

It needs the per-trial tables and the seed files (see analysis/reproduce/README.md, "Before"). It writes, in
out/reproduce/ (git-ignored, aggregate values only):

  score.json, score_new.json   balanced accuracy of the delivered model and of its five members, on
                               participants never seen in training (analysis/representation/stack.py), seeds 1-5 and 6-10
                               (under "jepa_models"; "jepa" is the delivered mean of five)

The three analyses below read the mean of the first four members (0.570 and 0.572; since the eye data
was withdrawn, the fifth, jepa, lowers the score, see model/MODEL_CARD.md):
  readability.json             is the readability of a participant stable across days?
                               (analysis/readout/readability.py, with its replication on the exploration participants)
  ceiling.json                 how much of a rating is predictable at all (analysis/readout/ceiling.py)
  components.json              does the body read the arousal shared by everyone or the personal deviation?
                               (analysis/readout/components.py)

Each analysis states its rule, written before its first run, in its own docstring.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
sys.path.insert(0, str(ROOT))

import ceiling  # noqa: E402
import components  # noqa: E402
import readability  # noqa: E402
import stack  # noqa: E402

O = ROOT / "out" / "confirmation"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--sessions", default=str(O))
    p.add_argument("--split", default=str(ROOT / "analysis" / "config" / "split_v1.json"))
    p.add_argument("--fusion", default=str(O / "pretrain_seeds_gpu"), help="fusion seed files, seeds 1-5")
    p.add_argument("--body", default=str(O / "pretrain_seeds_combined_emb"), help="body seed files, seeds 1-5")
    p.add_argument("--fusion-new", default=str(O / "pretrain_seeds_gpu_new"), help="seeds 6-10")
    p.add_argument("--body-new", default=str(O / "pretrain_seeds_combined_emb_new"), help="seeds 6-10")
    p.add_argument("--jepa", default=str(O / "pretrain_seeds_jepa160"), help="JEPA seed files, seeds 1-5 (the findings: without lag; delivered since 27 November: pretrain_seeds_jepa160_lag6)")
    p.add_argument("--jepa-new", default=str(O / "pretrain_seeds_jepa160_new"), help="seeds 6-10")
    p.add_argument("--exploration-seeds", default=f"{O / 'lab_fusion'},{O / 'lab_body'}",
                   help="seed files that also hold the exploration participants (replication)")
    p.add_argument("--out", default=str(ROOT / "out" / "reproduce"))
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    common = ["--sessions", a.sessions, "--split", a.split]
    for cache in ("readability.proba.npy", "components_new.proba.npy"):
        (out / cache).unlink(missing_ok=True)      # never reuse probabilities of an earlier model

    for name, fusion, body, jepa in (("score", a.fusion, a.body, a.jepa),
                                     ("score_new", a.fusion_new, a.body_new, a.jepa_new)):
        print(f"[1/4] score of the delivered model ({name})", flush=True)
        stack.main([*common, "--fusion", fusion, "--body", body, "--out", str(out / f"{name}.json"),
                    "--session-shift", "--trial-weights", "--position", "--jepa", jepa])

    print("[2/4] readability across days", flush=True)
    readability.main([*common, "--fusion", a.fusion, "--body", a.body, "--out", str(out / "readability.json"),
                      "--replication-seeds", a.exploration_seeds])
    proba = out / "readability.proba.npy"          # the out-of-fold probabilities, reused below

    print("[3/4] ceiling of the score", flush=True)
    ceiling.main([*common, "--fusion", a.fusion, "--body", a.body, "--out", str(out / "ceiling.json"),
                  "--proba", str(proba)])

    print("[4/4] shared or personal arousal", flush=True)
    components.main([*common, "--seeds", f"{a.fusion},{a.body}", "--seeds-new", f"{a.fusion_new},{a.body_new}",
                     "--out", str(out / "components.json")])

    s, s2 = (json.loads((out / f).read_text(encoding="utf-8")) for f in ("score.json", "score_new.json"))
    c = json.loads((out / "components.json").read_text(encoding="utf-8"))
    print("\nDelivered model, balanced accuracy: "
          f"{s['jepa_models']['jepa']['balanced_accuracy']:.3f} (seeds 1-5), "
          f"{s2['jepa_models']['jepa']['balanced_accuracy']:.3f} (seeds 6-10); chance 0.5")
    print(f"Body reads the shared part: r = {c['seeds_1_5']['r_shared']['r']:.2f}, "
          f"the personal part: r = {c['seeds_1_5']['r_personal']['r']:.2f} (verdict: {c['rule']['verdict']})")


if __name__ == "__main__":
    main()
