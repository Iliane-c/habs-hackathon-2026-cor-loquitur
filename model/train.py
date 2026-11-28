"""Train the delivered model of rated arousal (model/model.py) and rehearse its use.

    python -m model.train --sessions out/confirmation --split analysis/config/split_v1.json
        --decode out/confirmation/decode.json --out model/arousal_model.json

1. The signals are chosen by the rule of model/model.py from the results of analysis/measures/decode.py
   (--decode: the full pass once it exists).
2. Dress rehearsal: N training participants (drawn at random, seed 0) are set aside, the model is
   fitted on the others, and their trials are predicted exactly as the organisers' held-out
   participants will be (all their trials, missing signals filled, no rating used). Their
   balanced accuracy, with an interval from resampling participants, is stored. It checks the
   delivered code on people the model has not seen; it is smaller and noisier than the
   cross-validation of analysis/measures/decode.py, which gives the expected performance.
3. The model is fitted on every training participant and written with the chosen set, its
   cross-validated balanced accuracy (the expected performance) and how it was made.
The file holds coefficients over all the training participants: no participant data.
"""
import argparse
import datetime
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
import confirm  # noqa: E402
from decode import BAND, BAND_CORRECTED, prepare, score  # noqa: E402
from model.model import MODEL_FILE, choose, fit, predict, save  # noqa: E402
from extras import EYES  # noqa: E402

N_REHEARSAL = 25
EXTRA = set(EYES) | set(BAND) | set(BAND_CORRECTED)      # measured by extraction.extra


def rehearse(trials: pd.DataFrame, features: Sequence[str], n: int = N_REHEARSAL, seed: int = 0,
             n_boot: int = 2000) -> dict:
    """Fit without n random participants, then predict all their trials as held-out participants."""
    ids = np.array(sorted(trials.participant_id.unique()))
    out = set(np.random.default_rng(seed).choice(ids, n, replace=False))
    held = trials.participant_id.isin(out)
    m = fit(trials[~held], features)
    test = trials[held].reset_index(drop=True)
    p = predict(m, test)
    rated = test.y.notna().to_numpy()
    s = score(test.y.to_numpy(float)[rated], p.p_high_arousal.to_numpy()[rated], test.participant_id.to_numpy()[rated],
              test.arousal_c.to_numpy(float)[rated], n_boot, seed)
    return {"n_participants": n, "seed": seed, "n_trials": int(rated.sum()),
            "share_trials_without_signal": float((p.n_signals[rated] == 0).mean()),
            "balanced_accuracy": s["balanced_accuracy"], "ci": list(s["ci"]), "auc": s["auc"],
            "majority_accuracy": s["majority_accuracy"]}


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--sessions", required=True, help="folder holding sessions/ (the training tables)")
    p.add_argument("--split", required=True)
    p.add_argument("--decode", required=True, help="result file of analysis/measures/decode.py")
    p.add_argument("--out", default=str(MODEL_FILE))
    p.add_argument("--rehearse", type=int, default=N_REHEARSAL, help="participants set aside for the rehearsal")
    p.add_argument("--participants", default=str(ROOT / "data" / "participants_train.csv"))
    a = p.parse_args(argv)
    decode = json.loads(Path(a.decode).read_text(encoding="utf-8"))
    if decode.get("status") != "complete":
        raise SystemExit(f"{a.decode} is not complete")
    choice = choose(decode)
    features = choice["features"]
    trials, _ = prepare(a.sessions, a.split, a.participants, no_extra=not EXTRA & set(features))
    rehearsal = rehearse(trials, features, a.rehearse)
    model = fit(trials, features)
    model.update({
        "set": choice["set"], "target": "video rated above the participant's own median arousal",
        "uses_video": False, "choice": choice,
        "expected": {"balanced_accuracy": choice["scores"][choice["set"]], "ci": choice["ci"],
                     "scheme": choice["scheme"], "source": Path(a.decode).name},
        "rehearsal": rehearsal, "trained_on": {"subset": "confirmation", "n_participants": model["n_participants"],
                                               "n_trials": model["n_trials"]},
        "code_version": confirm.code_version(), "date": datetime.date.today().isoformat()})
    save(model, Path(a.out))
    print(f"wrote {a.out}: set {choice['set']}, expected balanced accuracy "
          f"{100 * model['expected']['balanced_accuracy']:.1f} %, rehearsal {100 * rehearsal['balanced_accuracy']:.1f} %")


if __name__ == "__main__":
    main()
