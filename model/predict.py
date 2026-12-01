"""Predict rated arousal for the participants without any label (the organisers' held-out participants).

For every session of these participants (or of the participants given in COR_PREDICT_PIDS, or
`predict_pids` in analysis/config/run.json), the measures of the model are computed with the code that
produced the training tables (extraction.extract, extraction.peripheral and extraction.extra, with the
rules of analysis/measures/multimodal.py), the windows of its encoders are read from the recording, and the
combined model of model/combined.py gives each trial the probability of being rated above the
participant's own median arousal. No rating is read.

The combined model is the mean of the models a trial has, then a shift by the session: `fusion`, `jepa`
and `flow` (numpy only), `body` (the pre-trained encoders of model/body.py, weights downloaded from Hugging Face at
run time), `logistic` and `boosting` on the measures. When the encoders cannot be had (no torch, no
download), `body` is left out for every trial; when a session's windows cannot be read, its trials keep
the models on the measures; when its extra measures fail, the body measures alone are kept. A session that
cannot be read at all is listed in failed.tsv and its trials get the trivial answer 0.5.

Writes into out_dir:
  predictions.csv            participant_id, day, start_marker, video, p_high_arousal,
                             high_arousal (p > 0.5), n_signals (measures of the model found in the trial),
                             model (`combined`, or `none` for the trivial answer)
  predictions_summary.json   the model, its expected performance, counts and failures
"""
import json
import os
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
sys.path.insert(0, str(ROOT / "docs" / "starter_kit" / "starting_notebooks"))
from extraction.extra import extra_session  # noqa: E402
from extraction.extract import extract_session, log_failure, read_labels  # noqa: E402
from extraction.locate import source_of  # noqa: E402
from extraction.peripheral import peripheral_session  # noqa: E402
from model import combined, fusion  # noqa: E402
from extras import EYES, add_extra  # noqa: E402
from multimodal import BODY, add_signals  # noqa: E402

ID = ["participant_id", "day", "start_marker", "video"]
HEART = ("hr_pre", "hr_video", "n_rr_pre", "n_rr_video")


def targets(labels: pd.DataFrame, pids: Sequence[str] | None = None) -> list[tuple[str, int]]:
    """(participant, day) of the sessions to predict: the given participants, else those without any label."""
    if labels.empty:
        return []
    if pids:
        rows = labels[labels.participant_id.isin(pids)]
    else:
        unlabelled = labels.groupby("participant_id").final_emotion_label.apply(lambda s: s.isna().all())
        rows = labels[labels.participant_id.isin(unlabelled[unlabelled].index)]
    return sorted({(p, int(d)) for p, d in zip(rows.participant_id, rows.day) if pd.notna(d)})


def session_features(data_dir: Path, pid: str, day: int, labels: pd.DataFrame, features: Sequence[str],
                     settings: list[dict]) -> pd.DataFrame:
    """The model's signals for every trial of one session, as in the training tables."""
    return _session(data_dir, pid, day, labels, features, settings)[0].drop(columns="onset")


def _session(data_dir: Path, pid: str, day: int, labels: pd.DataFrame, features: Sequence[str],
             settings: list[dict]) -> tuple[pd.DataFrame, np.ndarray]:
    """session_features with the onset of each trial (s), and the R-peak times of the session."""
    eeg = [f for f in features if f.startswith(("exp_", "off_", "emg_"))]
    more = [f for f in features if f in EYES or f.startswith(("osc_", "pow_"))]     # measures of extraction.extra
    if unsupported := [f for f in features if f not in BODY and f not in eeg and f not in more]:
        raise NotImplementedError(f"the prediction path cannot measure {unsupported} yet")
    if more and not settings:
        raise ValueError("the measures of extraction.extra need the frozen settings")
    own = labels[labels.participant_id == pid]
    rows, summary, beats = extract_session(Path(data_dir), pid, day, own, settings if eeg or more else [])
    rows = rows.reindex(columns=[*rows.columns, *(c for c in HEART if c not in rows)])
    session = f"{pid}_day-{day}"
    rows = rows.assign(session=session, ecg_ok=bool(summary["ecg_ok"]),
                       rr_rejected_fraction=summary["rr_rejected_fraction"] if summary["rr_rejected_fraction"]
                       is not None else np.nan)
    for c in ("exp_0_all_video", *(f for f in eeg if f.startswith("emg_"))):
        if c not in rows:                             # no trial kept its EEG
            rows[c] = np.nan
    periph = peripheral_session(Path(data_dir), pid, day, own)
    periph = periph.assign(session=session, trial_ix=np.arange(len(periph)))
    t, _ = add_signals(rows, periph)
    if more:                                          # as analysis/decode.prepare
        extra = extra_session(Path(data_dir), pid, day, own, settings[0])
        extra = extra.assign(session=session, trial_ix=np.arange(len(extra)))
        t, _ = add_extra(t.drop(columns="trial_ix"), extra)
        regional = [c for c in more if c not in t]
        t = t.merge(extra[["session", "trial_ix", *regional]], on=["session", "trial_ix"], how="left",
                    validate="one_to_one")
    for c in (*eeg, *(c for c in more if c not in EYES)):
        t[c] = t[c].where(t.keep_eeg.astype(bool))
    return (t.rename(columns={"marker": "start_marker"})[["participant_id", "day", "start_marker", "onset", *features]],
            np.asarray(beats, float))


def assemble(table: pd.DataFrame, windows: dict) -> tuple[dict, np.ndarray]:
    """The windows of every row of `table` from those of each session ((pid, day) -> start markers, windows,
    usable trials), and the usable rows; ({}, nothing usable) without any window."""
    usable = np.zeros(len(table), bool)
    win: dict = {}
    for (pid, day), (markers, w, ok) in windows.items():
        where = {int(m): i for i, m in enumerate(markers)}
        rows = np.flatnonzero((table.participant_id == pid).to_numpy() & (table.day == day).to_numpy())
        src = np.array([where.get(int(m), -1) for m in table.start_marker.to_numpy()[rows]], int)
        rows, src = rows[src >= 0], src[src >= 0]
        for m in w:
            win.setdefault(m, np.zeros((len(table), *w[m].shape[1:]), "float32"))[rows] = w[m][src]
        usable[rows] = ok[src]
    return win, usable


def load_encoders(out_dir: Path) -> dict | None:
    """The pre-trained encoders of `body`, or None when they cannot be had (no torch, or no download)."""
    try:
        from model import body
        return body.load_encoders()
    except Exception as err:
        log_failure(out_dir, "encoders", f"{type(err).__name__}: {err}")
        print(f"pre-trained encoders unavailable, `body` is left out: {type(err).__name__}: {err}", flush=True)
        return None


def body_session(encoders: dict, data_dir: Path, pid: str, day: int, s: dict, win: dict, onsets: np.ndarray,
                 moved: Sequence[tuple[dict, np.ndarray]] = ()) -> tuple:
    """The windows of `body` for one session (model/body.py), the trials that have a heart trace, and the body
    windows of each pair of windows and onsets in `moved`, the heart read once."""
    from model import body
    try:
        hub = body.heart_embeddings(encoders, *body.read_ecg(fusion.recording(data_dir, pid, day)))
    except Exception:                                 # as at training: no trace, a heart window of zeros
        hub = None
    own = body.trial_windows(encoders, s, win, onsets, hub)
    return (*own, [body.trial_windows(encoders, s, w, o, hub)[0] for w, o in moved])


def combined_answers(model: dict, table: pd.DataFrame, windows: dict, body_windows: dict,
                     moved: Sequence[dict] = (), body_moved: Sequence[dict] = (),
                     jepa_windows: dict | None = None, jepa_moved: Sequence[dict] = ()) -> np.ndarray:
    """Probability of the combined model for every row of `table` (with `onset`); NaN for a row without
    any of its models. `body_windows` like `windows` (empty: no `body`); `moved`, `body_moved`: one dict like
    `windows` per shift of fusion.PEAK_END_SHIFTS; `jepa_windows`: the body read after the brain, and
    `jepa_moved` the same per shift."""
    win, usable = assemble(table, windows)
    body_win, body_usable = assemble(table, body_windows)
    t = table.assign(session=[f"{p}_day-{d}" for p, d in zip(table.participant_id, table.day)])
    mv = [assemble(table, w)[0] for w in moved] if moved else None
    bmv = [assemble(table, w)[0] for w in body_moved] if body_moved else None
    jw = assemble(table, jepa_windows)[0] if jepa_windows else {}
    jmv = [assemble(table, w)[0] for w in jepa_moved] if jepa_moved else None
    return combined.predict(model, t, win, usable, body_win, body_usable, mv, bmv, jw, jmv)[0]


def _pids() -> list[str] | None:
    if env := os.environ.get("COR_PREDICT_PIDS"):
        return [p.strip() for p in env.split(",") if p.strip()]
    run = ROOT / "analysis" / "config" / "run.json"
    return json.loads(run.read_text(encoding="utf-8")).get("predict_pids") if run.exists() else None


def process(data_dir: Path, out_dir: Path, pids: Sequence[str] | None = None,
            model_file: Path = combined.MODEL_FILE) -> None:
    t0 = time.time()
    data_dir, out_dir, model_file = Path(data_dir), Path(out_dir), Path(model_file)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = combined.load(model_file, model_file.with_name(combined.BOOSTING_FILE.name))
    features = [f for f in model["meta"]["blend"]["features"] if f != combined.PLACE]
    settings_file = ROOT / "analysis" / "config" / "settings_v1.json"
    settings = json.loads(settings_file.read_text(encoding="utf-8"))["settings"] if settings_file.exists() else []
    labels = read_labels(data_dir)
    sessions = targets(labels, pids if pids is not None else _pids())
    print(f"{len(sessions)} session(s) to predict", flush=True)
    encoders = load_encoders(out_dir) if sessions else None
    lag = model["meta"].get("jepa", {}).get("lag_s", 0)
    shifts = fusion.PEAK_END_SHIFTS if "peak_end" in model["meta"] else ()
    windows, body_windows, jepa_windows = {}, {}, {}
    moved, body_moved, jepa_moved = {d: {} for d in shifts}, {d: {} for d in shifts}, {d: {} for d in shifts}
    found, failed, windows_failed, body_failed, measures_failed = [], [], [], [], []
    sources: dict[str, int] = {}

    def failure(stem: str, what: str, err: Exception, into: list) -> None:
        into.append(stem)
        log_failure(out_dir, stem, f"{what}{type(err).__name__}: {err}")
        print(f"{stem}: {what}FAILED {type(err).__name__}: {err}", flush=True)

    for pid, day in sessions:
        stem = f"{pid}_day-{day}"
        try:
            try:
                t, beats = _session(data_dir, pid, day, labels, features, settings)
            except Exception as err:                  # the body measures alone
                t, beats = _session(data_dir, pid, day, labels, [f for f in features if f in BODY], settings)
                failure(stem, "measures ", err, measures_failed)
        except Exception as err:                      # one unreadable session must not stop the others
            failure(stem, "", err, failed)
            continue
        found.append(t)
        src = source_of(data_dir, pid, day)
        sources[src] = sources.get(src, 0) + 1
        print(f"{stem}: ok ({src})", flush=True)
        try:
            onsets, markers = t.onset.to_numpy(float), t.start_marker.to_numpy()
            s = fusion.session_of(data_dir, pid, day, beats, onsets)
            w, ok = fusion.trial_windows(s, onsets)
            windows[(pid, day)] = (markers, w, ok)
            if lag:                                   # `jepa` and `flow` read the body lag s after the brain
                jw = fusion.lagged_windows(s, onsets, lag)[0]
                jepa_windows[(pid, day)] = (markers, jw, ok)
                for d in shifts:                      # an unusable moved window: the trial's own
                    wd, okd = fusion.lagged_windows(s, onsets + d, lag)
                    jepa_moved[d][(pid, day)] = (markers, {m: np.where(okd.reshape(-1, *[1] * (v.ndim - 1)), wd[m], v)
                                                           for m, v in jw.items()}, ok)
            pairs = []
            for d in shifts:                          # an unusable moved window: the trial's own
                wd, okd = fusion.trial_windows(s, onsets + d)
                pairs.append(({m: np.where(okd.reshape(-1, *[1] * (v.ndim - 1)), wd[m], v) for m, v in w.items()},
                              onsets + d))
                moved[d][(pid, day)] = (markers, pairs[-1][0], ok)
        except Exception as err:                      # the models on the measures answer for this session
            failure(stem, "windows ", err, windows_failed)
            continue
        if encoders is None:
            continue
        try:
            got = body_session(encoders, data_dir, pid, day, s, w, onsets, pairs)
            body_windows[(pid, day)] = (markers, got[0], ok)
            for d, bd in zip(shifts, got[2]):
                body_moved[d][(pid, day)] = (markers, bd, ok)
        except Exception as err:                      # `body` is left out for this session
            failure(stem, "body ", err, body_failed)
    keys = ["participant_id", "day", "start_marker"]
    wanted = labels[[(p, int(d)) in set(sessions) if pd.notna(d) else False
                     for p, d in zip(labels.participant_id, labels.day)]] if sessions else labels.iloc[0:0]
    wanted = wanted[ID].astype({"day": int, "start_marker": int}) if len(wanted) else pd.DataFrame(columns=ID)
    measured = pd.concat(found, ignore_index=True) if found else pd.DataFrame(columns=[*keys, "onset"])
    measured = measured.reindex(columns=[*keys, "onset", *features])
    table = wanted.merge(measured.astype({"day": int, "start_marker": int}), on=keys, how="left", validate="many_to_one")
    table[[*features, "onset"]] = table[[*features, "onset"]].astype(float)
    table[combined.PLACE] = combined.place(table.onset.to_numpy(),
                                           [f"{p}_day-{d}" for p, d in zip(table.participant_id, table.day)])
    p = combined_answers(model, table, windows, body_windows, [moved[d] for d in shifts],
                         [body_moved[d] for d in shifts if body_moved[d]], jepa_windows,
                         [jepa_moved[d] for d in shifts if jepa_moved[d]]) if len(table) \
        else np.zeros(0)
    pred = table[ID].copy()
    pred["p_high_arousal"] = np.where(np.isfinite(p), p, 0.5)
    pred["high_arousal"] = (pred.p_high_arousal > 0.5).astype(int)
    pred["n_signals"] = table[features].notna().sum(axis=1).astype(int)
    pred["model"] = np.where(np.isfinite(p), "combined", "none")
    pred.to_csv(out_dir / "predictions.csv", index=False)
    summary = {"model": {k: model["meta"].get(k) for k in ("decision", "models", "then", "trained_on", "expected",
                                                            "encoders", "code_version")},
               "encoders_available": encoders is not None, "data_sources": sources,
               "failed_sessions": failed, "windows_failed_sessions": windows_failed,
               "body_failed_sessions": body_failed, "measures_failed_sessions": measures_failed,
               "n_trials_by_model": {k: int(v) for k, v in pred.model.value_counts().items()},
               "n_sessions": len(sessions), "n_trials": int(len(pred)), "seconds": round(time.time() - t0, 1)}
    (out_dir / "predictions_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n",
                                                      encoding="utf-8")
    print(f"wrote {out_dir / 'predictions.csv'} ({len(pred)} trials)", flush=True)
