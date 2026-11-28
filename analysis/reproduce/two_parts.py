"""The project's thread in one table: what reads the clip's part of arousal, and what reads the person's.

    python analysis/reproduce/two_parts.py      # after model_findings.py; about twenty minutes on a CPU
    python analysis/reproduce/figures.py        # draws analysis/reproduce/figures/two_parts.png

Each rating is split into the clip's part (what the clip makes people feel) and the person's part (the
rating minus it), as Q3 of the stimulus module does (stimulus/personal.py, rule of 18 November 2026).
This script, written on 25 November 2026 before its run, puts three things side by side:

  agreement  the two definitions of the clip's part the project uses (stimulus/targets.py): EXPLORATION,
             the clip's mean among the exploration raters (Q3), and OTHERS, among the other confirmation
             participants (analysis/readout/components.py). Pearson correlation of the two, each centred within
             the participant, on the scored confirmation trials. Descriptive.
  q3         Q3 itself, rerun as registered: the steps of `python -m stimulus personal --sessions ...`
             (stimulus/cli.run_personal, default settings of analysis/config/stimulus_v1.json), called directly
             because stimulus/cli.py loads cv2 for the clip features, which Q3 never uses. The slope of each
             of six signals on the two parts, Holm over the six; its verdicts are those of its rule.
  model      the delivered model's out-of-fold probability (`position`, seeds 1 to 5, the file
             readability.proba.npy of model_findings.py) passed through the same regression, alone, on the
             trials it shares with Q3 (joined by session and trial). One reader, so no correction; it is
             descriptive and never enters the correction of the six signals.

The pupil stays among Q3's six signals: see PUPIL_NOTE. Only aggregate values are written
(out/reproduce/two_parts.json); no table of trials is written to disk.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
sys.path.insert(0, str(ROOT))

from stimulus import personal, targets  # noqa: E402

KEYS = ["session", "trial_ix"]
PUPIL_NOTE = ("The pupil stays in Q3: its rule, written on 18 November 2026, covers six signals with the pupil "
              "and corrects over the six, so removing it would change a rule after its run. On 25 November the "
              "organisers announced that the eye recordings are aligned neither with the other signals nor with "
              "the video timestamps: the pupil's line is read with that reserve. No model of the team reads the "
              "pupil, and no conclusion of the project rests on it.")


def _within(v: pd.Series, who: pd.Series) -> pd.Series:
    return v - v.groupby(who).transform("mean")


def definition_agreement(labels: pd.DataFrame, split: dict, scored: pd.DataFrame) -> dict:
    """Pearson correlation of the EXPLORATION and OTHERS clip parts on the scored trials (participant_id,
    video), each centred within the participant over the trials that have both."""
    e = targets.EXPLORATION
    expl = targets.clip_part(labels, split[e["raters"]], leave_out_self=e["leave_out_self"], repeats=e["repeats"])
    o = targets.OTHERS
    oth = targets.clip_part(labels, split[o["raters"]], leave_out_self=o["leave_out_self"], repeats=o["repeats"])
    d = (scored.merge(expl.rename(columns={"clip_part": "expl"}), on="video", how="inner")
               .merge(oth.rename(columns={"clip_part": "others"}), on=["participant_id", "video"], how="inner"))
    x, y = _within(d.expl, d.participant_id), _within(d.others, d.participant_id)
    return {"r": float(np.corrcoef(x, y)[0, 1]), "n_trials": int(len(d)),
            "n_participants": int(d.participant_id.nunique())}


def model_slopes(trials: pd.DataFrame, proba: pd.DataFrame, clip: pd.Series, rating: str, n_boot: int,
                 seed: int) -> dict:
    """Q3's regression for the model's probability alone, on the trials it shares with Q3 (KEYS)."""
    d = trials.merge(proba[[*KEYS, "model"]], on=KEYS, how="inner", validate="one_to_one")
    parts = personal.decompose(d, clip, rating)
    return {"n_common_trials": int(len(d)),
            "signals": personal.analyse(parts, ["model"], "model", None, n_boot, seed)}


def _scored_trials(sessions: str, split: str, participants: str) -> pd.DataFrame:
    """session, trial_ix, participant_id, video of the scored trials, in the order of blend.scored_measures."""
    import stack
    from blend import SCORED
    from fusion import DELIVERED, all_windows
    trials, sess, _ = stack.load_sessions(sessions, str(ROOT / "out" / "exploration_v2"), split, participants)
    t, _, usable = all_windows(trials, sess)
    scored = usable & t[[*SCORED, *DELIVERED, "y", "arousal_c"]].notna().all(axis=1).to_numpy()
    return t.loc[scored, ["session", "trial_ix", "participant_id", "video"]].reset_index(drop=True)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--sessions", default=str(ROOT / "out" / "confirmation"))
    p.add_argument("--split", default=str(ROOT / "analysis" / "config" / "split_v1.json"))
    p.add_argument("--data", default=str(ROOT / "data"))
    p.add_argument("--proba", default=str(ROOT / "out" / "reproduce" / "readability.proba.npy"),
                   help="out-of-fold probability of `position`, seeds 1 to 5 (model_findings.py)")
    p.add_argument("--out", default=str(ROOT / "out" / "reproduce"))
    a = p.parse_args(argv)
    from stimulus.config import Config
    from stimulus.tables import load_labels, load_split, rated
    config = ROOT / "analysis" / "config" / "stimulus_v1.json"               # stimulus/cli.py's DEFAULT_CONFIG
    cfg = Config.load(config) if config.exists() else Config()
    split = load_split(Path(a.split))
    labels = rated(load_labels(Path(a.data)), cfg.rating)
    participants = str(Path(a.data) / "participants_train.csv")

    print("[1/3] Q3, as registered", flush=True)
    trials = personal.team_trials(Path(a.sessions), split, Path(participants)).rename(columns={"arousal": cfg.rating})
    trials = trials[trials.participant_id.isin(set(split[cfg.eval_subset]))]
    clip = targets.clip_targets(labels, split[cfg.fit_subset], cfg.rating, cfg.center_ratings, cfg.min_raters).target
    signals = list(personal.TEAM_SIGNALS)
    q3 = personal.analyse(personal.decompose(trials, clip, cfg.rating), signals, signals[0], None, cfg.n_boot,
                          cfg.seed)

    print("[2/3] the model through the same regression", flush=True)
    scored = _scored_trials(a.sessions, a.split, participants)
    prob = np.load(a.proba)
    assert len(prob) == len(scored), "the probabilities are not those of the scored trials"
    model = model_slopes(trials, scored[KEYS].assign(model=prob), clip, cfg.rating, cfg.n_boot, cfg.seed)

    print("[3/3] agreement of the two definitions of the clip's part", flush=True)
    conf = scored[scored.participant_id.isin(set(split["confirmation"]))][["participant_id", "video"]]
    agreement = definition_agreement(labels, split, conf)

    res = {"exploratory": True, "written": "25 November 2026, before the run",
           "definitions": {"q3_and_model": "EXPLORATION", "components": "OTHERS"},
           "agreement": agreement, "q3": q3, "model": model, "pupil_note": PUPIL_NOTE}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "two_parts.json").write_text(json.dumps(res, indent=1, allow_nan=False), encoding="utf-8")
    m = model["signals"]["model"]
    print(f"\nagreement of the two definitions: r = {agreement['r']:.3f} ({agreement['n_trials']} trials)")
    print(f"model: clip part {m['clip']['slope']:+.3f} {m['clip']['ci']}, "
          f"person part {m['personal']['slope']:+.3f} {m['personal']['ci']} ({model['n_common_trials']} trials)")


if __name__ == "__main__":
    main()
