"""Overlapping windows left out of the negatives of the alignment, chosen in an inner loop. EXPLORATORY.

    python analysis/negatives.py choose --sessions out/confirmation --extra out/exploration_v2
        --split config/split_v1.json --out out/confirmation/negatives_choice.json
    python analysis/pretrain_seeds.py ... --exclude-overlap --out out/confirmation/pretrain_seeds_overlap.json
    python analysis/negatives.py compare --base out/confirmation/pretrain_seeds
        --with out/confirmation/pretrain_seeds_overlap --choice out/confirmation/negatives_choice.json
        --out out/confirmation/variant_overlap.json

Run after the one-shot confirmatory analysis: every number here is exploratory.

The change. The alignment takes windows of PRE + POST = 15 s every 5 s through each session, and the
negatives of a window are the other windows of its session in the batch. Two neighbouring windows
share 10 s: when both are drawn, the loss pushes apart two windows that are alike by construction
(false negatives; part 14.4 of docs/ETAT_DE_L_ART.md). Here two windows of a session less than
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
analysis/variants.py. It is the tenth change of the alignment tested on these trials.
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT))
import confirm  # noqa: E402
import pretrain  # noqa: E402
from align import EPOCHS, K_FOLDS  # noqa: E402
from fusion import all_windows  # noqa: E402

SEEDS = (1, 2, 3, 4, 5)


def inner_score(trials: pd.DataFrame, sessions: list[dict], extra: list[dict], keep_pids: set, seed: int,
                exclude_overlap: bool, epochs: int = EPOCHS) -> float:
    """Balanced accuracy of fusion_pre cross-validated on the participants of `keep_pids` alone."""
    sub = trials[trials.participant_id.isin(keep_pids)].reset_index(drop=True)
    res = pretrain.run(sub, [s for s in sessions if s["pid"] in keep_pids], extra, seed=seed, names=("fusion_pre",),
                       n_boot=20, epochs=epochs, exclude_overlap=exclude_overlap)
    return float(res["models"]["fusion_pre"]["balanced_accuracy"])


def choose(trials: pd.DataFrame, sessions: list[dict], extra: list[dict], seed: int, epochs: int = EPOCHS) -> dict:
    """For each group of `run` with this seed: the inner scores without and with the change, and the choice."""
    who = all_windows(trials, sessions)[0].participant_id.to_numpy()
    fold_of = pretrain.folds_of(who, seed)
    groups = []
    for k in range(K_FOLDS):
        train = {p for p, f in fold_of.items() if f != k}
        plain, changed = (inner_score(trials, sessions, extra, train, seed, flag, epochs) for flag in (False, True))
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
    """The trials, sessions and extra sessions of analysis/pretrain_seeds.py."""
    import decode
    from align import load_session
    folder = Path(sessions_folder) / "sessions"
    trials, _ = decode.prepare(sessions_folder, split, participants)
    ecg_ok = confirm.session_ecg_ok(folder)
    sessions = [load_session(folder, stem, tr) for stem, tr in trials.groupby("session") if ecg_ok.get(stem, False)]
    allowed = set(json.loads(Path(split).read_text())["exploration"])
    extra = [s for s in pretrain.load_extra(Path(extra_folder) / "sessions") if s["pid"] in allowed]
    return trials, [s for s in sessions if s is not None], extra


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("choose")
    c.add_argument("--sessions", required=True)
    c.add_argument("--extra", required=True)
    c.add_argument("--split", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    c.add_argument("--participants", default=str(ROOT / "data" / "participants_train.csv"))
    m = sub.add_parser("compare")
    m.add_argument("--base", required=True)
    m.add_argument("--with", dest="changed", required=True)
    m.add_argument("--choice", required=True)
    m.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if a.command == "choose":
        out = Path(a.out)
        done = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
        todo = [k for k in a.seeds if str(k) not in done]
        if todo:
            trials, sessions, extra = load(a.sessions, a.extra, a.split, a.participants)
            for k in todo:
                done[str(k)] = choose(trials, sessions, extra, k)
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
               "nested": compare(base, nested(base, changed, choice), "overlap_nested"),
               "plain_for_reference": compare(base, changed, "overlap_everywhere")}
    Path(a.out).write_text(json.dumps(confirm._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
