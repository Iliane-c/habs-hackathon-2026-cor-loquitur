"""Changes of the alignment chosen in an inner loop: overlapping negatives, the schedule. EXPLORATORY.

    python analysis/representation/negatives.py choose --sessions out/confirmation --extra out/exploration_v2
        --split analysis/config/split_v1.json --out out/confirmation/negatives_choice.json
    python analysis/representation/pretrain_seeds.py ... --exclude-overlap --out out/confirmation/pretrain_seeds_overlap.json
    python analysis/representation/negatives.py compare --base out/confirmation/pretrain_seeds
        --with out/confirmation/pretrain_seeds_overlap --choice out/confirmation/negatives_choice.json
        --out out/confirmation/variant_overlap.json
    python analysis/representation/negatives.py choose --change schedule ... --out out/confirmation/schedule_choice.json
    python analysis/representation/pretrain_seeds.py ... --schedule --out out/confirmation/pretrain_seeds_schedule.json
    python analysis/representation/negatives.py compare --change schedule --base out/confirmation/pretrain_seeds_gpu
        --with out/confirmation/pretrain_seeds_schedule --choice out/confirmation/schedule_choice.json
        --out out/confirmation/variant_schedule.json

Run after the one-shot confirmatory analysis: every number here is exploratory.

The change. The alignment takes windows of PRE + POST = 15 s every 5 s through each session, and the
negatives of a window are the other windows of its session in the batch. Two neighbouring windows
share 10 s: when both are drawn, the loss pushes apart two windows that are alike by construction
(false negatives; part 14.4 of analysis/archive/journal/ETAT_DE_L_ART_MODELE_DETAIL.md). Here two windows of a session less than
15 s apart are not negatives of each other (fusion.loo_loss with `time`). Nothing else changes, and
there is no setting to choose.

How it is judged. Nine changes of the alignment have already been compared on the same groups of
test participants (part 14.1). This one is chosen inside each group instead: for each seed (1 to 5)
and each group k, `choose` runs the whole cross-validation (pretrain.run, fusion_pre alone) on the
training participants of group k only, without and with the change, and keeps the change if its
balanced accuracy there is higher (a tie keeps the plain alignment). The test participants of group
k never enter that choice. `compare` then builds, for each seed, the predictions of each group from
the alignment chosen for it, and compares their ensemble with the delivered alignment: this nested
estimate is the honest one. The plain comparison (the change in every group) is given beside it,
for reference only.

Rule, written before the runs: the change is delivered only if the nested ensemble minus the
ensemble without it is positive and its interval excludes zero (participants resampled), as in
analysis/representation/variants.py. It is the tenth change of the alignment tested on these trials.
Second change (`--change schedule`), written on 16 November after the first run and before this one.
Part 14.5 of analysis/archive/journal/ETAT_DE_L_ART_MODELE_DETAIL.md: the published recipes raise the step linearly over the first 10 %
of the steps, then lower it along a cosine, with a weight decay of 0.01 to 0.05; ours keeps a constant
step and a weight decay of 1e-4. Here: a linear rise over the first WARMUP of the steps, then a cosine
down to zero, and a weight decay of SCHEDULE_DECAY (fusion.train_encoders with `schedule`). The peak
step (1e-3) and the 40 epochs do not change: those recipes are for large encoders, ours are small and
start from nothing. No early stopping: it would add a choice. Chosen and judged as the first change,
in the inner loop, with the same rule. The reference of `compare` is the one retrained on the graphics
card (pretrain_seeds_gpu), since every run of this change is trained there. It is the eleventh change
tested on these trials.

Third change (`--change cross`), written on 17 November after the second and before this one. Part
14.3 of analysis/archive/journal/ETAT_DE_L_ART_MODELE_DETAIL.md: InfoNCE needs many negatives, and ours are the 15 other windows of the
same session. Here the negatives of a window come from all the sessions of the batch (8 sessions x
16 windows: up to 127), except windows of the same video: two people who saw the same video respond
alike (part 12.1), so such a pair is not a negative. A window has a video when a video onset is within
2.5 s of its start (pretrain.window_videos); other windows, and every window of the extra sessions
(no ratings, no onsets), keep only the windows of their own session as negatives. The loss, its
temperature, the optimiser and the epochs do not change, and there is no setting to choose; the sigmoid
loss is not tried. Chosen and judged as the others, in the inner loop, against the reference
retrained on the graphics card. It is the twelfth change tested on these trials.

Fourth change (`--change sigmoid`), written on 17 November after the third and before this one. Part
14.3: the sigmoid loss of SigLIP (Zhai et al. 2023) does better than the softmax one when the
negatives are few. Here each allowed pair of the batch (same session, windows apart) is judged alone:
+1 for the pair of the same window, -1 for the others, logit = similarity x temperature + a bias, the
bias learned and starting at -10 as in SigLIP; the loss is summed over the allowed pairs and divided
by the number of windows (fusion.loo_loss with `bias`). The temperature keeps its start (10) and its
range; the negatives, the optimiser and the epochs do not change. Chosen and judged as the others, in
the inner loop, against the reference retrained on the graphics card. It is the thirteenth change
tested on these trials.

Fifth change (`--change external --external out/pavlov`), written on 19 November before it is run.
More people in the alignment: the EEG and the ECG of the 65 people of Pavlov et al. 2022 (Scientific
Data, doi:10.1038/s41597-022-01414-2, CC0; analysis/archive/analysis/pavlov.py), at rest and in a digit span task,
added to the alignment of fusion_pre as BBBD was to fusion_bbbd: their sessions have the brain and
the heart only, so the alignment is trained with pretrain.train_mixed, which accepts a missing
modality. The HABS sessions, the regression and the scored trials do not change. Chosen and judged as
the others, in the inner loop, against the reference retrained on the graphics card (that reference
uses fusion.train_encoders: the change is the data and the trainer that takes them). It is the
fourteenth change tested on these trials.
The outputs hold no value of a single participant or session (the choice file, kept in `out/`,
holds the group of each participant, needed by `compare`).
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
sys.path.insert(0, str(ROOT))
import confirm  # noqa: E402
import pretrain  # noqa: E402
from align import EPOCHS, K_FOLDS  # noqa: E402
from fusion import all_windows  # noqa: E402

SEEDS = (1, 2, 3, 4, 5)
CHANGES = {"overlap": "exclude_overlap", "schedule": "schedule", "cross": "cross_session", "sigmoid": "sigmoid", "external": "pre_external"}
EXTERNAL: list[dict] = []           # sessions of the change `external`, set by main   # name -> argument of pretrain.run


def inner_score(trials: pd.DataFrame, sessions: list[dict], extra: list[dict], keep_pids: set, seed: int,
                changed: bool, epochs: int = EPOCHS, change: str = "overlap") -> float:
    """Balanced accuracy of fusion_pre cross-validated on the participants of `keep_pids` alone, with or
    without the change."""
    sub = trials[trials.participant_id.isin(keep_pids)].reset_index(drop=True)
    res = pretrain.run(sub, [s for s in sessions if s["pid"] in keep_pids], extra, seed=seed, names=("fusion_pre",),
                       n_boot=20, epochs=epochs,
                       **{CHANGES[change]: (EXTERNAL if changed else []) if change == "external" else changed})
    return float(res["models"]["fusion_pre"]["balanced_accuracy"])


def choose(trials: pd.DataFrame, sessions: list[dict], extra: list[dict], seed: int, epochs: int = EPOCHS,
           change: str = "overlap") -> dict:
    """For each group of `run` with this seed: the inner scores without and with the change, and the choice."""
    who = all_windows(trials, sessions)[0].participant_id.to_numpy()
    fold_of = pretrain.folds_of(who, seed)
    groups = []
    for k in range(K_FOLDS):
        train = {p for p, f in fold_of.items() if f != k}
        plain, changed = (inner_score(trials, sessions, extra, train, seed, flag, epochs, change=change)
                          for flag in (False, True))
        groups.append({"plain": plain, "changed": changed, "use_change": bool(changed > plain)})
        print(f"seed {seed} group {k}: {plain:.4f} without, {changed:.4f} with", flush=True)
    return {"groups": groups, "fold_of": {str(p): int(f) for p, f in fold_of.items()}}


def nested(base: dict[int, dict], changed: dict[int, dict], choice: dict[str, dict]) -> dict[int, dict]:
    """Per seed, the predictions of each group from the alignment chosen for that group."""
    out = {}
    for seed, b in base.items():
        c, pick = changed[seed], choice[str(seed)]
        assert np.array_equal(b["y"], c["y"]) and np.array_equal(b["who"], c["who"]), "not the same trials"
        use = np.array([pick["groups"][pick["fold_of"][str(p)]]["use_change"] for p in b["who"]])
        out[seed] = {**b, "fusion_pre": np.where(use, c["fusion_pre"], b["fusion_pre"])}
    return out


def load(sessions_folder: str, extra_folder: str, split: str, participants: str) -> tuple:
    """The trials, sessions and extra sessions of analysis/representation/pretrain_seeds.py."""
    import decode
    from align import load_session
    folder = Path(sessions_folder) / "sessions"
    trials, _ = decode.prepare(sessions_folder, split, participants)
    ecg_ok = confirm.session_ecg_ok(folder)
    sessions = [load_session(folder, stem, tr) for stem, tr in trials.groupby("session") if ecg_ok.get(stem, False)]
    allowed = set(json.loads(Path(split).read_text())["exploration"])
    extra = [s for s in pretrain.load_extra(Path(extra_folder) / "sessions") if s["pid"] in allowed]
    return trials, [s for s in sessions if s is not None], extra


def labelled_extra(extra_folder: str, split: str, participants: str) -> tuple:
    """The rated trials and the sessions of the exploration participants (analysis/representation/stack.py, thirty-fourth
    test): their ratings are read, for training only."""
    import decode
    from align import load_session
    folder = Path(extra_folder) / "sessions"
    trials, _ = decode.prepare(extra_folder, split, participants, subset="exploration")
    ecg_ok = confirm.session_ecg_ok(folder)
    sessions = [load_session(folder, stem, tr) for stem, tr in trials.groupby("session") if ecg_ok.get(stem, False)]
    return trials, [s for s in sessions if s is not None]


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("choose")
    c.add_argument("--sessions", required=True)
    c.add_argument("--extra", required=True)
    c.add_argument("--split", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    c.add_argument("--change", choices=CHANGES, default="overlap")
    c.add_argument("--external", help="with --change external: folder of analysis/archive/analysis/pavlov.py")
    c.add_argument("--participants", default=str(ROOT / "data" / "participants_train.csv"))
    m = sub.add_parser("compare")
    m.add_argument("--base", required=True)
    m.add_argument("--with", dest="changed", required=True)
    m.add_argument("--choice", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--change", choices=CHANGES, default="overlap")
    a = p.parse_args(argv)
    if a.command == "choose":
        out = Path(a.out)
        done = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
        todo = [k for k in a.seeds if str(k) not in done]
        if todo:
            trials, sessions, extra = load(a.sessions, a.extra, a.split, a.participants)
            if a.change == "external":
                EXTERNAL[:] = pretrain.load_external(Path(a.external) / "sessions")
                assert EXTERNAL, "no external session"
            for k in todo:
                done[str(k)] = choose(trials, sessions, extra, k, change=a.change)
                tmp = out.with_suffix(".tmp")
                tmp.write_text(json.dumps(done), encoding="utf-8")
                tmp.replace(out)
        print(f"choices in {out}")
        return
    from longer import load as load_runs
    from variants import compare
    base, changed = load_runs(a.base), load_runs(a.changed)
    choice = json.loads(Path(a.choice).read_text(encoding="utf-8"))
    groups = [g for k in base for g in choice[str(k)]["groups"]]
    results = {"code_version": confirm.code_version(), "status": "complete", "exploratory": True,
               "n_groups_with_change": int(sum(g["use_change"] for g in groups)), "n_groups": len(groups),
               "change": a.change,
               "nested": compare(base, nested(base, changed, choice), f"{a.change}_nested"),
               "plain_for_reference": compare(base, changed, f"{a.change}_everywhere")}
    Path(a.out).write_text(json.dumps(confirm._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
