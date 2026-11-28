"""Predict rated arousal for the participants without any label (the organisers' held-out participants).

For every session of these participants (or of the participants given in COR_PREDICT_PIDS, or
`predict_pids` in analysis/config/run.json), the signals of the model are measured with the code that
produced the training tables (extraction.extract and extraction.peripheral, with the rules of
analysis/measures/multimodal.py), then model/model.py gives each trial the probability of being rated
above the participant's own median arousal. When model/fusion_model.npz exists, the multimodal
model of model/fusion.py (EEG, heart, respiration, skin) answers instead for every trial whose
window it can use; the two-signal model stays the fallback. When that file also holds a regression
on the per-trial measures (`blend`), these measures (body, eyes, aperiodic exponent, band power:
extraction.extra) are computed too, and a trial that has them all gets the mean of the two models. A
session that cannot be read is listed in failed.tsv and its trials get the trivial answer 0.5. A
session whose extra measures cannot be computed keeps the answer without them. No rating is read.

Since 19 November 2026 (rule of analysis/representation/stack.py), when model/combined_model.npz sits next to the
multimodal file, the combined model of model/combined.py answers first: the multimodal model, the
same alignment over the body read by the pre-trained encoders (model/body.py, weights downloaded
from Hugging Face at run time), the regression and the trees on the measures, averaged, then shifted
by the median of the session. If its file, torch or the weights cannot be had, or a session cannot
be read by it, the answers above are kept (model `combined` in predictions.csv otherwise).

Writes into out_dir:
  predictions.csv            participant_id, day, start_marker, video, p_high_arousal,
                             high_arousal (p > 0.5), n_signals (signals measured in the trial),
                             model (fusion_measures for the mean of the multimodal model and of
                             the regression on the measures, fusion, heart_eda, or none for the
                             trivial answer)
  predictions_summary.json   the model used, its expected performance, counts and failures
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
from model import model as delivered  # noqa: E402
from extras import EYES, add_extra  # noqa: E402
from multimodal import BODY, add_signals  # noqa: E402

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


def fusion_answers(model: dict, table: pd.DataFrame, windows: dict) -> np.ndarray:
    """Probability of the multimodal model for every row of `table`; NaN where it has no usable window.

    windows: per (participant, day), the start markers, the windows and the usable trials of the session.
    """
    win, usable = assemble(table, windows)
    if win is None:
        return np.full(len(table), np.nan)
    return fusion.predict_windows(model, win, usable, table.participant_id.to_numpy())


def assemble(table: pd.DataFrame, windows: dict) -> tuple[dict | None, np.ndarray]:
    """The windows of every row of `table` from those of each session (see fusion_answers), and the usable rows."""
    usable = np.zeros(len(table), bool)
    win = None
    for (pid, day), (markers, w, ok) in windows.items():
        where = {int(m): i for i, m in enumerate(markers)}
        rows = np.flatnonzero((table.participant_id == pid).to_numpy() & (table.day == day).to_numpy())
        src = np.array([where.get(int(m), -1) for m in table.start_marker.to_numpy()[rows]], int)
        rows, src = rows[src >= 0], src[src >= 0]
        if win is None:
            win = {m: np.zeros((len(table), *w[m].shape[1:]), "float32") for m in w}
        for m in w:
            win[m][rows] = w[m][src]
        usable[rows] = ok[src]
    return win, usable


def load_combined(out_dir: Path, model_file: Path = combined.MODEL_FILE) -> tuple[dict | None, dict | None]:
    """The combined model and its pre-trained encoders, or (None, None) when either cannot be had (no file,
    no torch, or the weights cannot be downloaded): the delivered model then answers."""
    if not model_file.exists():
        return None, None
    try:
        from model import body
        return combined.load(model_file, model_file.with_name(combined.BOOSTING_FILE.name)), body.load_encoders()
    except Exception as err:
        log_failure(out_dir, "combined", f"{type(err).__name__}: {err}")
        print(f"combined model unavailable, the delivered model answers: {type(err).__name__}: {err}", flush=True)
        return None, None


def body_session(encoders: dict, data_dir: Path, pid: str, day: int, s: dict, win: dict, onsets: np.ndarray,
                 moved: Sequence[tuple[dict, np.ndarray]] = ()) -> tuple:
    """The windows of the combined model for one session (model/body.py). With `moved` (pairs of windows and
    onsets moved together), also the body windows of each, the heart read once."""
    from model import body
    try:
        hub = body.heart_embeddings(encoders, *body.read_ecg(fusion.recording(data_dir, pid, day)))
    except Exception:                                 # as at training: no trace, a heart window of zeros
        hub = None
    own = body.trial_windows(encoders, s, win, onsets, hub)
    if not moved:
        return own
    return (*own, [body.trial_windows(encoders, s, w, o, hub)[0] for w, o in moved])


def combined_answers(model: dict, table: pd.DataFrame, windows: dict, body_windows: dict,
                     moved: Sequence[dict] = (), body_moved: Sequence[dict] = (),
                     jepa_windows: dict | None = None) -> np.ndarray:
    """Probability of the combined model for every row of `table`; NaN for the rows of a session without
    its windows (model/combined.py; `body_windows` as `windows`, with the body read by model/body.py).
    `moved`, `body_moved`: one dict like `windows` per shift of fusion.PEAK_END_SHIFTS (empty: no peak-end).
    `jepa_windows`: like `windows`, with the body read after the brain, for a `jepa` with a lag."""
    win, usable = assemble(table, windows)
    body_win, _ = assemble(table, body_windows)
    key = list(zip(table.participant_id, table.day))
    mine = np.array([k in body_windows for k in key], bool)
    if win is None or body_win is None or not mine.any():
        return np.full(len(table), np.nan)
    t = table.assign(session=[f"{p}_day-{d}" for p, d in key])
    mv = [assemble(table, w)[0] for w in moved] if moved and body_moved else None
    bmv = [assemble(table, w)[0] for w in body_moved] if mv else None
    jw = assemble(table, jepa_windows)[0] if jepa_windows else None
    p, _ = combined.predict(model, t, win, usable & mine, body_win, usable & mine, mv, bmv, jw)
    return np.where(mine, p, np.nan)


def _pids() -> list[str] | None:
    if env := os.environ.get("COR_PREDICT_PIDS"):
        return [p.strip() for p in env.split(",") if p.strip()]
    run = ROOT / "analysis" / "config" / "run.json"
    return json.loads(run.read_text(encoding="utf-8")).get("predict_pids") if run.exists() else None


def process(data_dir: Path, out_dir: Path, model_file: Path = delivered.MODEL_FILE,
            pids: Sequence[str] | None = None, fusion_file: Path | None = None,
            combined_file: Path | None = None) -> None:
    t0 = time.time()
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    m = delivered.load(model_file)
    fusion_file = fusion.MODEL_FILE if fusion_file is None else Path(fusion_file)
    multimodal = fusion.load(fusion_file) if fusion_file.exists() else None
    blend = multimodal["meta"].get("blend") if multimodal else None
    features = list(dict.fromkeys([*m["features"], *(blend["features"] if blend else [])]))
    windows, fusion_failed, measures_failed = {}, [], []
    body_windows, combined_failed, jepa_windows = {}, [], {}
    moved = {d: {} for d in fusion.PEAK_END_SHIFTS}
    body_moved = {d: {} for d in fusion.PEAK_END_SHIFTS}
    settings_file = ROOT / "analysis" / "config" / "settings_v1.json"
    settings = json.loads(settings_file.read_text(encoding="utf-8"))["settings"] if settings_file.exists() else []
    labels = read_labels(data_dir)
    sessions = targets(labels, pids if pids is not None else _pids())
    print(f"{len(sessions)} session(s) to predict", flush=True)
    stack, encoders = (None, None) if multimodal is None or not sessions else load_combined(
        out_dir, fusion_file.with_name(combined.MODEL_FILE.name) if combined_file is None else Path(combined_file))
    if stack is not None:                             # measures of the combined model only (the EMG since 28 Nov)
        features += [f for f in stack["meta"]["blend"]["features"] if f not in features and f != combined.PLACE]
    found, failed = [], []
    sources: dict[str, int] = {}
    for pid, day in sessions:
        try:
            try:
                t, beats = _session(data_dir, pid, day, labels, features, settings)
            except Exception as err:                  # the answer without the extra measures
                if not blend:
                    raise
                t, beats = _session(data_dir, pid, day, labels, m["features"], settings)
                measures_failed.append(f"{pid}_day-{day}")
                log_failure(out_dir, f"{pid}_day-{day}", f"measures {type(err).__name__}: {err}")
                print(f"{pid}_day-{day}: measures FAILED {type(err).__name__}: {err}", flush=True)
            found.append(t)
            sources[source_of(Path(data_dir), pid, day)] = sources.get(source_of(Path(data_dir), pid, day), 0) + 1
            print(f"{pid}_day-{day}: ok ({source_of(Path(data_dir), pid, day)})", flush=True)
        except Exception as err:                      # one unreadable session must not stop the others
            failed.append(f"{pid}_day-{day}")
            log_failure(out_dir, f"{pid}_day-{day}", f"{type(err).__name__}: {err}")
            print(f"{pid}_day-{day}: FAILED {type(err).__name__}: {err}", flush=True)
            continue
        if multimodal is None:
            continue
        try:
            onsets = t.onset.to_numpy(float)
            if stack is None:
                w = fusion.session_windows(data_dir, pid, day, beats, onsets)
            else:                                     # the combined model reads the session too
                s = fusion.session_of(data_dir, pid, day, beats, onsets)
                w = fusion.trial_windows(s, onsets)
            windows[(pid, day)] = (t.start_marker.to_numpy(), *w)
        except Exception as err:                      # the two-signal model answers for this session
            fusion_failed.append(f"{pid}_day-{day}")
            log_failure(out_dir, f"{pid}_day-{day}", f"fusion {type(err).__name__}: {err}")
            print(f"{pid}_day-{day}: fusion FAILED {type(err).__name__}: {err}", flush=True)
            continue
        if stack is None:
            continue
        try:
            markers, w, ok = windows[(pid, day)]
            pairs = []
            if "peak_end" in stack["meta"]:
                for d in fusion.PEAK_END_SHIFTS:         # an unusable moved window: the trial's own
                    wd, okd = fusion.trial_windows(s, onsets + d)
                    pairs.append(({m: np.where(okd.reshape(-1, *[1] * (v.ndim - 1)), wd[m], v) for m, v in w.items()},
                                  onsets + d))
            got = body_session(encoders, data_dir, pid, day, s, w, onsets, pairs)
            body_windows[(pid, day)] = (markers, got[0], ok)
            lag = stack["meta"].get("jepa", {}).get("lag_s", 0)
            if lag:                                   # the jepa reads the body lag s after the brain
                jepa_windows[(pid, day)] = (markers, fusion.lagged_windows(s, onsets, lag)[0], ok)
            for d, (wd, _), bd in zip(fusion.PEAK_END_SHIFTS, pairs, got[2] if pairs else []):
                moved[d][(pid, day)] = (markers, wd, ok)
                body_moved[d][(pid, day)] = (markers, bd, ok)
        except Exception as err:                      # the delivered model answers for this session
            combined_failed.append(f"{pid}_day-{day}")
            log_failure(out_dir, f"{pid}_day-{day}", f"combined {type(err).__name__}: {err}")
            print(f"{pid}_day-{day}: combined FAILED {type(err).__name__}: {err}", flush=True)
    keys = ["participant_id", "day", "start_marker"]
    wanted = labels[[(p, int(d)) in set(sessions) if pd.notna(d) else False
                     for p, d in zip(labels.participant_id, labels.day)]] if sessions else labels.iloc[0:0]
    wanted = wanted[[*keys, "video"]].astype({"day": int, "start_marker": int}) if len(wanted) else \
        pd.DataFrame(columns=[*keys, "video"])
    measured = pd.concat(found, ignore_index=True) if found else pd.DataFrame(columns=[*keys, *features])
    measured = measured.reindex(columns=[*keys, "onset", *features])
    table = wanted.merge(measured.astype({"day": int, "start_marker": int}), on=keys, how="left", validate="many_to_one")
    table[features] = table[features].astype(float)
    table[combined.PLACE] = combined.place(table.onset.astype(float).to_numpy(),
                                           [f"{p}_day-{d}" for p, d in zip(table.participant_id, table.day)])
    onset = table.onset.astype(float).to_numpy()
    table = table.drop(columns="onset")
    pred = delivered.predict(m, table) if len(table) else pd.DataFrame(
        columns=[*delivered.ID, "p_high_arousal", "high_arousal", "n_signals"])
    pred["model"] = np.where(pred.n_signals.to_numpy() > 0, "heart_eda", "none") if len(pred) else []
    if multimodal is not None and len(table):
        p = fusion_answers(multimodal, table, windows)
        ok = np.isfinite(p)
        name = np.where(ok, "fusion", pred.model.to_numpy())
        if blend:
            q = fusion.measures_proba(blend, table)
            name = np.where(ok & np.isfinite(q), "fusion_measures", name)
            p = fusion.blended(p, q)
        pred["p_high_arousal"] = np.where(ok, p, pred.p_high_arousal.to_numpy(float))
        pred["model"] = name
        if stack is not None and body_windows:
            q = combined_answers(stack, table.assign(onset=onset), windows, body_windows,
                                 [moved[d] for d in fusion.PEAK_END_SHIFTS if moved[d]],
                                 [body_moved[d] for d in fusion.PEAK_END_SHIFTS if body_moved[d]], jepa_windows)
            done = np.isfinite(q)
            pred["p_high_arousal"] = np.where(done, q, pred.p_high_arousal.to_numpy(float))
            pred["model"] = np.where(done, "combined", pred.model.to_numpy())
        pred["high_arousal"] = (pred.p_high_arousal > 0.5).astype(int)
    pred.to_csv(out_dir / "predictions.csv", index=False)
    summary = {"model": {k: m.get(k) for k in ("features", "set", "trained_on", "expected", "code_version")},
               "fusion": None if multimodal is None else {k: multimodal["meta"].get(k) for k in
                                                          ("members", "regression", "changes", "trained_on",
                                                           "expected", "code_version")},
               "combined": None if stack is None else {k: stack["meta"].get(k) for k in
                                                       ("decision", "models", "then", "trained_on", "expected",
                                                        "encoders", "code_version")},
               "data_sources": sources, "combined_failed_sessions": combined_failed,
               "fusion_failed_sessions": fusion_failed, "measures_failed_sessions": measures_failed,
               "n_trials_by_model": {k: int(v) for k, v in pred.model.value_counts().items()} if len(pred) else {},
               "n_sessions": len(sessions), "failed_sessions": failed, "n_trials": int(len(pred)),
               "n_trials_without_signal": int((pred.n_signals == 0).sum()) if len(pred) else 0,
               "seconds": round(time.time() - t0, 1)}
    (out_dir / "predictions_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n",
                                                      encoding="utf-8")
    print(f"wrote {out_dir / 'predictions.csv'} ({len(pred)} trials)", flush=True)
