"""Per-session extraction: one row per emotion video, plus a session summary and beat times.

For every trial, 1/f measures (exponent `exp_`, offset `off_`) of each setting and the EMG
proxy are computed per channel in four windows relative to video onset (video [0,10),
pre [-5,0), first_half [0,5), second_half [5,10) s) and reduced to region means. Heart rate
and the number of accepted RR intervals (`n_rr_`) are taken before, during and after the video.
EEG measures need `keep_eeg`, heart measures `keep_hr` (see extraction.trials); a trial failing one
keeps NaN in those columns and names the condition in `reason`.
"""
import functools
import json
import math
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np
import pandas as pd

from extraction import peripheral
from extraction.aperiodic import CANDIDATES, aperiodic, cardiac_leak, emg_proxy, region_means
from extraction.signals import FS, accepted_rr, heart_rate, load_session, rr_count
from extraction.trials import trial_table

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "analysis" / "config"
WINDOWS = {"video": (0, 10), "pre": (-5, 0), "first_half": (0, 5), "second_half": (5, 10)}
HR_WINDOWS = {"hr_pre": (-5, 0), "hr_video": (0, 10), "hr_late": (10, 20)}
LABEL_COLUMNS = ["participant_id", "day", "cohort", "start_marker", "rating_arousal", "rating_valence"]


def _safe(v: float):
    """JSON-safe float: NaN and inf become None."""
    return float(v) if math.isfinite(v) else None


@functools.cache
def code_version() -> str:
    """Short git SHA of the code ("-dirty" when tracked files changed), or "unknown" without git."""
    try:
        out = subprocess.run(["git", "describe", "--always", "--dirty", "--exclude=*"], cwd=ROOT,
                             capture_output=True, text=True, check=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return out or "unknown"


def extract_session(data_dir: Path, pid: str, day: int, labels: pd.DataFrame, settings: list[dict],
                    task: str = "emotion-video", out_dir: Path | None = None,
                    source: str = "bdf") -> tuple[pd.DataFrame, dict, np.ndarray]:
    """Trial rows, summary and beat times (float32 s from sample 0) of one session.

    `task` differs only in the sample check. `n_el_<region>` is the number of finite setting-0
    exponents in the video window (NaN when the trial has no EEG measures); per-setting and
    per-window counts are not stored, to keep the table narrow. With `source="clean"` the
    signals come from `<out_dir>/clean/<pid>_day-<day>.npz` (see extraction.clean); a missing or
    incomplete file raises, so the session is a failure. Metadata always comes from data_dir.
    """
    if source not in ("bdf", "clean"):
        raise ValueError(f"source must be 'bdf' or 'clean', got {source!r}")
    if source == "clean" and out_dir is None:
        raise ValueError("source='clean' requires out_dir (where <out_dir>/clean/ holds the .npz files)")
    t0 = time.time()
    from extraction.locate import session_folder
    folder = session_folder(Path(data_dir), pid, day)
    meta = json.loads((folder / f"{pid}_day-{day}_metadata.json").read_text(encoding="utf-8"))
    if source == "clean":
        sess = load_session(Path(out_dir) / "clean" / f"{pid}_day-{day}.npz")
    else:
        sess = load_session(folder / f"{pid}_day-{day}_task-{task}_multimodal.bdf")
    trials = trial_table(meta, labels)
    if task != "emotion-video":     # the trial times belong to the emotion-video file only
        trials = trials.iloc[0:0]
    # The metadata duration is not the array length: a shorter BDF must not give truncated windows.
    length_s = sess.eeg.shape[1] / FS
    for col, tail, why in (("keep_eeg", WINDOWS["video"][1], "short_eeg"),
                           ("keep_hr", HR_WINDOWS["hr_late"][1], "short_hr")):
        short = trials.onset + tail > length_s
        trials.loc[short, col] = False
        trials.loc[short, "reason"] = [f"{r};{why}" if r else why for r in trials.reason[short]]

    records = []
    for tr in trials.itertuples(index=False):
        rec = tr._asdict()
        if tr.keep_hr:
            for name, (a, b) in HR_WINDOWS.items():
                rec[name] = heart_rate(sess.t_peaks, tr.onset + a, tr.onset + b)
                rec["n_rr_" + name.removeprefix("hr_")] = rr_count(sess.t_peaks, tr.onset + a, tr.onset + b)
        if tr.keep_eeg:
            for w, (a, b) in WINDOWS.items():
                x = sess.eeg[:, round((tr.onset + a) * FS):round((tr.onset + b) * FS)].astype(float)
                for r, (m, _) in region_means(emg_proxy(x, FS), sess.electrodes).items():
                    rec[f"emg_{r}_{w}"] = m
                for i, setting in enumerate(settings):
                    exp, off = aperiodic(x, FS, setting)
                    for kind, vals in (("exp", exp), ("off", off)):
                        for r, (m, n) in region_means(vals, sess.electrodes).items():
                            rec[f"{kind}_{i}_{r}_{w}"] = m
                            if kind == "exp" and i == 0 and w == "video":
                                rec[f"n_el_{r}"] = n
        records.append(rec)

    rows = pd.DataFrame(records, columns=None if records else list(trials.columns))
    leak = cardiac_leak(sess.eeg, FS, sess.t_peaks)
    n_rr = max(sess.t_peaks.size - 1, 0)
    rejected = 1 - accepted_rr(sess.t_peaks)[1].size / n_rr if n_rr else float("nan")
    summary = {"n_beats": int(sess.t_peaks.size), "ecg_ok": bool(sess.ecg_ok),
               "rr_rejected_fraction": _safe(rejected),
               "leak": {e: _safe(v) for e, v in zip(sess.electrodes, leak)},
               "duration_s": length_s, "n_trials": len(rows),
               "seconds": round(time.time() - t0, 1)}
    return rows, summary, sess.t_peaks.astype(np.float32)


def _atomic(path: Path, write) -> None:
    """Write through `<name>.tmp` then rename, so a partial file is never a result."""
    tmp = path.with_name(path.name + ".tmp")
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _save_npy(path: Path, array: np.ndarray) -> None:
    with open(path, "wb") as f:        # a file object: np.save adds no ".npy" to the tmp name
        np.save(f, array)


def log_failure(folder: Path, stem: str, error: str) -> None:
    """Append (stem, error, local time) to folder/failed.tsv, writing the header first."""
    path = Path(folder) / "failed.tsv"
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", encoding="utf-8") as f:
        if new:
            f.write("stem\terror\ttime\n")
        f.write(f"{stem}\t{' '.join(error.split())}\t{time.strftime('%Y-%m-%dT%H:%M:%S')}\n")


def write_peripheral(data_dir: Path, out: Path, pid: str, day: int, labels: pd.DataFrame) -> bool:
    """Write `<stem>.periph.csv.gz` atomically; a failure is logged as "periph <Error>" and returns False."""
    stem = f"{pid}_day-{day}"
    try:
        res = peripheral.peripheral_session(data_dir, pid, day, labels)
        _atomic(Path(out) / f"{stem}.periph.csv.gz", lambda p: res.to_csv(p, index=False, compression="gzip"))
    except Exception as err:   # exploratory file: never fails the session
        log_failure(out, stem, f"periph {type(err).__name__}: {err}")
        return False
    return True


def _job(args: tuple) -> tuple[str, str | None, str]:
    """Process one session and write its files; (stem, error or None, log line).

    Top-level so it can be pickled. Written in order: json (with the settings and code
    version), beats, the peripheral file (bdf source only; its failure is logged as
    "periph <Error>" and does not fail the session), then the csv, whose presence marks the
    session as done; a failure writes no csv, so the session is retried on the next run.
    """
    data_dir, out, pid, day, labels, settings, task, out_dir, source = args
    stem = f"{pid}_day-{day}"
    try:
        rows, summary, beats = extract_session(data_dir, pid, day, labels, settings, task, out_dir, source)
        summary = {**summary, "settings": settings, "code_version": code_version()}
        _atomic(out / f"{stem}.json", lambda p: p.write_text(json.dumps(summary), encoding="utf-8"))
        _atomic(out / f"{stem}.beats.npy", lambda p: _save_npy(p, np.asarray(beats, np.float32)))
        if source == "bdf" and task == "emotion-video":
            write_peripheral(data_dir, out, pid, day, labels)
        _atomic(out / f"{stem}.csv.gz", lambda p: rows.to_csv(p, index=False, compression="gzip"))
    except Exception as err:   # one bad session must not abort the batch
        error = f"{type(err).__name__}: {err}"
        return stem, error, f"FAILED {stem}: {error}"
    return stem, None, f"{stem}: {len(rows)} trials, ecg_ok={summary['ecg_ok']}, {summary['seconds']} s"


def _isolated(job: tuple) -> tuple[str, str | None, str]:
    """Run one job in its own single-worker process, so a crash fails only that session."""
    stem = f"{job[2]}_day-{job[3]}"
    try:
        with ProcessPoolExecutor(1) as pool:
            return pool.submit(_job, job).result()
    except BrokenProcessPool as err:
        error = f"{type(err).__name__}: {err}"
        return stem, error, f"FAILED {stem}: {error}"


def _sessions(data_dir: Path, pids: list[str] | None) -> list[tuple[str, int]]:
    found = []
    for bdf in sorted(Path(data_dir).glob("PREPROCESSED/P*/P*_day-*_task-emotion-video_multimodal.bdf")):
        pid, day = bdf.name.split("_")[0], int(bdf.name.split("_")[1].removeprefix("day-"))
        if pids is None or pid in pids:
            found.append((pid, day))
    return found


def read_labels(data_dir: Path) -> pd.DataFrame:
    labels_file = Path(data_dir) / "labels_train.csv"
    return (pd.read_csv(labels_file, na_values=["TESTSUBJECT"]) if labels_file.exists()
            else pd.DataFrame(columns=LABEL_COLUMNS))


def run(data_dir: Path, out_dir: Path, pids: list[str] | None = None,
        settings: list[dict] = CANDIDATES, workers: int = 4, task: str = "emotion-video", source: str = "bdf") -> None:
    """Extract every session into out_dir/sessions/, skipping those already written.

    `source="clean"` reads the cleaned .npz files and writes to out_dir/sessions_clean/.

    Failures go to out_dir/sessions/failed.tsv. If a worker process dies (BrokenProcessPool),
    the sessions not finished yet are run one at a time, each in a fresh process.
    """
    data_dir, out = Path(data_dir), Path(out_dir) / ("sessions_clean" if source == "clean" else "sessions")
    out.mkdir(parents=True, exist_ok=True)
    labels = read_labels(data_dir)
    sessions = _sessions(data_dir, pids) if task == "emotion-video" else [("P001", 1)]
    todo = [(data_dir, out, p, d, labels[labels.participant_id == p], settings, task, Path(out_dir), source)
            for p, d in sessions if not (out / f"{p}_day-{d}.csv.gz").exists()]
    print(f"{len(sessions)} session(s), {len(sessions) - len(todo)} already done, {len(todo)} to do")
    results = []

    def report(res: tuple) -> None:
        results.append(res)
        print(res[2], flush=True)
        if res[1] is not None:
            log_failure(out, res[0], res[1])

    if workers <= 1 or len(todo) <= 1:
        for job in todo:
            report(_job(job))
    else:
        try:
            with ProcessPoolExecutor(workers) as pool:
                for res in pool.map(_job, todo):
                    report(res)
        except BrokenProcessPool as err:
            print(f"worker pool broken ({type(err).__name__}: {err}); running the remaining "
                  "sessions one at a time in fresh processes", flush=True)
            for job in todo[len(results):]:
                if not (out / f"{job[2]}_day-{job[3]}.csv.gz").exists():   # may have finished anyway
                    report(_isolated(job))
    failed = sum(err is not None for _, err, _ in results)
    print(f"done {len(results) - failed}, failed {failed}")


def process(data_dir: Path, out_dir: Path) -> None:
    """Platform entry: run the extraction.

    Settings: analysis/config/settings_v1.json (key `settings`, the frozen list) when it exists,
    else CANDIDATES. Participants: the optional analysis/config/run.json may hold `pids` (a list)
    and/or `slice` ("i/n": every n-th participant from the i-th, in sorted order); the
    environment variables COR_PIDS ("P001,P002") and COR_SLICE override them.
    Without labels_train.csv (docs/starter_kit/sample/) only the P001 artefact recording is run:
    it has no emotion-video events, so it yields zero trial rows, which still
    checks the chain from BDF to files.
    """
    data_dir = Path(data_dir)
    frozen = CONFIG / "settings_v1.json"
    settings = json.loads(frozen.read_text(encoding="utf-8"))["settings"] if frozen.exists() else CANDIDATES
    print(f"settings: {frozen.name if frozen.exists() else 'CANDIDATES'} ({len(settings)})")
    if not (data_dir / "labels_train.csv").exists():
        print("sample mode: no labels_train.csv; processing the P001 artefact recording "
              "(no emotion-video events, so zero trial rows)")
        run(data_dir, out_dir, settings=settings, workers=1, task="artefact")
        return
    run_file = CONFIG / "run.json"
    cfg = json.loads(run_file.read_text(encoding="utf-8")) if run_file.exists() else {}
    pids = [p for p in os.environ.get("COR_PIDS", "").split(",") if p] or cfg.get("pids") or None
    part = os.environ.get("COR_SLICE") or cfg.get("slice")
    if part:
        i, n = map(int, part.split("/"))
        pids = sorted({p for p, _ in _sessions(data_dir, pids)})[i::n]
    run(data_dir, out_dir, pids=pids, settings=settings)
