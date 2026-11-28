"""Train the combined model (model/combined.py) on the training participants. Needs torch and a GPU.

    python -m model.train_combined --sessions out/confirmation --split analysis/config/split_v1.json
        --extra out/exploration_v2 --heart-encoder out/ecg_emb --heart-weights out/hubert_ecg
        --body-encoder out/mantis --rule out/confirmation/combined.json out/confirmation/combined_new.json

Decision of 19 November 2026: the combined candidate of analysis/representation/stack.py met its rule, written before
its run (combined minus the delivered blend positive with an interval excluding zero on seeds 1 to 5 AND
on seeds 6 to 10). The script refuses to run unless both result files say so.

It is trained as it was tested, now on every training participant of the confirmation set:
  fusion   five members (seeds 1 to 5), aligned on the windows taken every 5 s through the recordings
           of the training participants and of the exploration participants (no rating read), then the
           two-class regression on the embeddings of the rated trials (fusion_pre of analysis/representation/pretrain.py);
  body     the same with the heart read by HuBERT-ECG (Coppola et al. 2024, doi:10.1101/2024.11.14.24317328,
           CC BY-NC 4.0) and the respiration and the skin by Mantis (Feofanov et al. 2025, arXiv:2502.15637,
           Apache-2.0), both frozen, and the negatives from every session except the same video;
  logistic the regression on the 24 per-trial measures (model/model.fit), as `blend` of the delivered file;
  boosting gradient-boosted trees on the same measures, centred within the participant (analysis/measures/decode.py).
The expected performance stored is that of analysis/representation/stack.py on seeds 1 to 5 (cross-validated). No
dress rehearsal is run: the combined model was scored on participants left out of training only by
that cross-validation. The weights of the pre-trained encoders are not in the files.
"""
import argparse
import datetime
import json
import sys
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
import confirm  # noqa: E402
import decode  # noqa: E402
from align import DEVICE, load_session  # noqa: E402
from model import combined  # noqa: E402
from model import model as two_signals  # noqa: E402
from model.train_fusion import MEASURES, fit  # noqa: E402
from fusion import all_windows  # noqa: E402
from pretrain import dense_windows, load_extra  # noqa: E402

SEEDS = (1, 2, 3, 4, 5)


def boosting_fit(trials, features: Sequence[str] = MEASURES):
    data = decode.centre(trials.dropna(subset=[*features, "y"]).reset_index(drop=True), list(features))
    return decode._model("boosting").fit(data[list(features)].to_numpy(float), data.y.to_numpy(float))


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--sessions", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--extra", required=True)
    p.add_argument("--heart-encoder", required=True, help="folder of the embeddings of analysis/representation/heart_encoder.py")
    p.add_argument("--heart-weights", help="folder of the HuBERT-ECG weights (only recorded in meta)")
    p.add_argument("--body-encoder", required=True, help="folder of the Mantis weights")
    p.add_argument("--rule", nargs=2, required=True, help="the two result files of analysis/representation/stack.py --session-shift")
    p.add_argument("--out", default=str(combined.MODEL_FILE))
    p.add_argument("--boosting-out", default=str(combined.BOOSTING_FILE))
    p.add_argument("--participants", default=str(ROOT / "data" / "participants_train.csv"))
    a = p.parse_args(argv)
    rule = [json.loads(Path(f).read_text(encoding="utf-8")) for f in a.rule]
    if not all(r.get("status") == "complete" and r.get("candidate") == "combined" and r["rule"]["passes_on_these_seeds"]
               for r in rule):
        raise SystemExit("the rule of analysis/representation/stack.py does not ask for the combined model")
    import body_encoders
    import heart_encoder
    folder = Path(a.sessions) / "sessions"
    trials, _ = decode.prepare(a.sessions, a.split, a.participants)
    ecg_ok = confirm.session_ecg_ok(folder)
    sessions = [load_session(folder, stem, tr) for stem, tr in trials.groupby("session") if ecg_ok.get(stem, False)]
    sessions = [s for s in sessions if s is not None]
    trials, win, usable = all_windows(trials, sessions)
    allowed = set(json.loads(Path(a.split).read_text())["exploration"])
    extra = [s for s in load_extra(Path(a.extra) / "sessions") if s["pid"] in allowed]
    assert not {s["pid"] for s in extra} & set(trials.participant_id), "an exploration participant is trained on"
    print(f"{len(sessions)} sessions, {len(extra)} extra sessions", flush=True)

    align = [dense_windows(s) for s in [*sessions, *extra]]
    fusion_members = []
    for k in SEEDS:
        fusion_members.append(fit(trials, win, usable, seed=k, align=align))
        print(f"fusion member {k} done", flush=True)
    del align

    heart_encoder.attach(sessions, a.heart_encoder), heart_encoder.attach(extra, a.heart_encoder)
    embed = body_encoders.embedder(body_encoders.load_model(a.body_encoder, DEVICE), DEVICE)
    body_encoders.attach(sessions, embed), body_encoders.attach(extra, embed)
    body, _ = body_encoders.trial_body(trials, sessions, win)
    body_win = {**win, **body}
    align = [body_encoders.dense_with(s, videos=True) for s in [*sessions, *extra]]
    body_members = []
    for k in SEEDS:
        body_members.append(fit(trials, body_win, usable, seed=k, align=align, cross_session=True))
        print(f"body member {k} done", flush=True)

    blend = two_signals.fit(trials, MEASURES)
    boosting = boosting_fit(trials)
    r = rule[0]
    lg = fusion_members[0][1]
    meta = {"model": "combined", "date": datetime.date.today().isoformat(), "code_version": confirm.code_version(),
            "decision": "delivered on 19 November 2026 by the rule of analysis/representation/stack.py (--session-shift)",
            "member_seeds": list(SEEDS), "uses_video": False,
            "target": "video rated above the participant's own median arousal",
            "models": ["fusion", "body", "logistic", "boosting"], "then": "shift by the median of the session",
            "expected": {"balanced_accuracy": r["models"]["combined"]["balanced_accuracy"],
                         "ci": r["models"]["combined"]["ci"], "scheme": "participants", "seeds": "1 to 5",
                         "source": Path(a.rule[0]).name,
                         "minus_reference": [x["combined_minus_reference"] for x in rule]},
            "encoders": {"heart": "HuBERT-ECG base, Edoardo-BS/hubert-ecg-base (CC BY-NC 4.0), Coppola et al. 2024, "
                                  "doi:10.1101/2024.11.14.24317328",
                         "general": "Mantis-8M, paris-noah/Mantis-8M (Apache-2.0), Feofanov et al. 2025, "
                                    "arXiv:2502.15637",
                         "frozen": True, "in_the_file": False},
            "blend": blend,
            "trained_on": {"subset": "confirmation", "n_participants": lg["n_participants"], "n_trials": lg["n_trials"],
                           "n_alignment_sessions": lg["n_alignment_sessions"]},
            "fallback": "model/fusion_model.npz, then model/arousal_model.json, then 0.5"}
    combined.save(fusion_members, body_members, boosting, meta, Path(a.out), Path(a.boosting_out))
    print(f"wrote {a.out} and {a.boosting_out}: expected balanced accuracy "
          f"{100 * meta['expected']['balanced_accuracy']:.1f} %")


if __name__ == "__main__":
    main()
