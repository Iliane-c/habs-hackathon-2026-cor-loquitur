"""Per-trial tables of a session (exponent, extra measures, second-by-second series) and the batch run.

    python extraction/extract.py COMMAND [options]      COMMAND: split, batch

Each section below keeps the documentation of the file it came from (DOC_...), with its rule.
"""

import argparse
import functools
import json
import math
import os
import re
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
import sys
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.signal import butter, spectrogram

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:                       # run as a script: python extraction/extract.py <command>
    sys.path.insert(0, str(ROOT))

from extraction import peripheral  # noqa: E402
from extraction.eeg import (CANDIDATES, aperiodic, cardiac_leak, emg_proxy, region_means, _psd,
                            filter_reference, subtract_beats, clean_session)  # noqa: E402
from extraction.signals import (FS, accepted_rr, heart_rate, load_session, rr_count, trial_table,
                                r_peaks, read_bdf, to_fs)  # noqa: E402
from extraction.peripheral import EDA_LOWPASS, RESP_BAND, _filtered, read_peripheral  # noqa: E402



# ====================================================================================================
# extract
# ====================================================================================================
DOC_EXTRACT = """Per-session extraction: one row per emotion video, plus a session summary and beat times.

For every trial, 1/f measures (exponent `exp_`, offset `off_`) of each setting and the EMG
proxy are computed per channel in four windows relative to video onset (video [0,10),
pre [-5,0), first_half [0,5), second_half [5,10) s) and reduced to region means. Heart rate
and the number of accepted RR intervals (`n_rr_`) are taken before, during and after the video.
EEG measures need `keep_eeg`, heart measures `keep_hr` (see extraction.signals); a trial failing one
keeps NaN in those columns and names the condition in `reason`.
"""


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
    signals come from `<out_dir>/clean/<pid>_day-<day>.npz` (see extraction.eeg); a missing or
    incomplete file raises, so the session is a failure. Metadata always comes from data_dir.
    """
    if source not in ("bdf", "clean"):
        raise ValueError(f"source must be 'bdf' or 'clean', got {source!r}")
    if source == "clean" and out_dir is None:
        raise ValueError("source='clean' requires out_dir (where <out_dir>/clean/ holds the .npz files)")
    t0 = time.time()
    from extraction.signals import session_folder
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
    Without labels_train.csv (tests/sample/) only the P001 artefact recording is run:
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


# ====================================================================================================
# extra
# ====================================================================================================
DOC_EXTRA = """Exploratory per-trial measures added after the confirmatory run: oscillations.

Written to `<stem>.extra.csv.gz`, one row per emotion-video trial in the order of the session
table; the frozen session tables are never touched.

EEG (trials with keep_eeg, windows `video` [0,10) and `pre` [-5,0) s, region means as in
extraction.extract), from the same Welch spectrum as the exponent:
  pow_<band>_<region>_<w>   mean log10 power in theta (4-7 Hz), alpha (8-13 Hz), beta (14-30 Hz)
  osc_<band>_<region>_<w>   the same minus the fitted aperiodic line of the frozen setting: the
                            power above the 1/f background, which is not tied to the exponent
                            by construction as the raw power is
  expf_<region>_video       exponent from a fit that models the oscillation peaks (fooof, 3-30 Hz)

Since 25 November 2026 the eye data (gaze and pupil) is not used outside stimulus/: the organisers
announced that it is aligned neither with the other signals nor with the video timestamps. The blink,
saccade and gaze measures this file wrote before that date are gone (the pupil of stimulus/ comes from
extraction.peripheral).
"""


BANDS = {"theta": (4, 7), "alpha": (8, 13), "beta": (14, 30)}
EEG_WINDOWS = {"video": (0, 10), "pre": (-5, 0)}
FOOOF_SETTING = {"method": "fooof", "band": (3, 30)}


def band_powers(x: np.ndarray, fs: float, setting: dict) -> dict[str, np.ndarray]:
    """Per channel: `pow_<band>` and `osc_<band>` (see the module docstring); NaN for a dead channel."""
    x = np.atleast_2d(x)
    f, p = _psd(x, fs)
    exp, off = aperiodic(x, fs, setting)
    out = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        logp = np.log10(p[:, 1:])
    line = off[:, None] - exp[:, None] * np.log10(f[1:])[None, :]
    for band, (lo, hi) in BANDS.items():
        sel = (f[1:] >= lo) & (f[1:] <= hi)
        ok = np.all(np.isfinite(logp[:, sel]), axis=1)
        out[f"pow_{band}"] = np.where(ok, np.where(ok[:, None], logp[:, sel], 0.0).mean(axis=1), np.nan)
        out[f"osc_{band}"] = np.where(ok, np.where(ok[:, None], (logp - line)[:, sel], 0.0).mean(axis=1), np.nan)
    return out


def eeg_trials(eeg: np.ndarray, electrodes: list[str], trials: pd.DataFrame, setting: dict) -> pd.DataFrame:
    """One row per trial: band powers per region and window, and the fooof exponent of the video."""
    out = []
    for tr in trials.itertuples(index=False):
        rec = {}
        if tr.keep_eeg:
            for w, (a, b) in EEG_WINDOWS.items():
                x = eeg[:, round((tr.onset + a) * FS):round((tr.onset + b) * FS)].astype(float)
                for name, vals in band_powers(x, FS, setting).items():
                    for r, (m, _) in region_means(vals, electrodes).items():
                        rec[f"{name}_{r}_{w}"] = m
                if w == "video":
                    for r, (m, _) in region_means(aperiodic(x, FS, FOOOF_SETTING)[0], electrodes).items():
                        rec[f"expf_{r}_video"] = m
        out.append(rec)
    return pd.DataFrame(out)


def extra_session(data_dir: Path, pid: str, day: int, labels: pd.DataFrame, setting: dict) -> pd.DataFrame:
    """The exploratory measures of every emotion-video trial of one session, with its identifiers."""
    from extraction.signals import session_folder
    folder = session_folder(Path(data_dir), pid, day)
    meta = json.loads((folder / f"{pid}_day-{day}_metadata.json").read_text(encoding="utf-8"))
    bdf = folder / f"{pid}_day-{day}_task-emotion-video_multimodal.bdf"
    trials = trial_table(meta, labels)
    sess = load_session(bdf)
    trials.loc[trials.onset + EEG_WINDOWS["video"][1] > sess.eeg.shape[1] / FS, "keep_eeg"] = False   # as extraction.extract
    eeg = eeg_trials(sess.eeg, sess.electrodes, trials, setting)
    del sess
    ids = trials[["participant_id", "day", "marker", "onset"]].reset_index(drop=True)
    return pd.concat([ids, eeg], axis=1)


def write_extra(data_dir: Path, out: Path, pid: str, day: int, labels: pd.DataFrame, setting: dict) -> bool:
    """Write `<stem>.extra.csv.gz` atomically; a failure is logged as "extra <Error>" and returns False."""
    stem = f"{pid}_day-{day}"
    try:
        res = extra_session(data_dir, pid, day, labels, setting)
        _atomic(Path(out) / f"{stem}.extra.csv.gz", lambda p: res.to_csv(p, index=False, compression="gzip"))
    except Exception as err:   # exploratory file: one bad session must not stop the pass
        log_failure(out, stem, f"extra {type(err).__name__}: {err}")
        return False
    return True


# ====================================================================================================
# series
# ====================================================================================================
DOC_SERIES = """Exploratory continuous brain and body series for the brain-body alignment model.

Added after the confirmatory run (extraction.extract batch --series-only); the frozen session tables are never
touched. Two files per session, on the time base of the trial onsets (s from the segment start):

`<stem>.series.csv.gz`, one row per second (2-s Hann windows, 50 % overlap, integrated over BANDS, as in the
PSV-SDG code of Candia-Rivera et al. 2022, PNAS, and 2023, MethodsX, rewritten from its equations):
  t                      window centre
  pow_<band>_<region>    band power (uV^2) of the EEG filtered 0.5-48 Hz and average-referenced
  powc_<band>_<region>   the same after the heartbeat-locked template is subtracted (extraction.eeg):
                         what is left of a band once the field of the heart is removed. The
                         template is a mean of 30 epochs, so it adds a few percent of noise power
A flat channel is dead: it is left out of every column (but stays in the average reference, as
in extraction.eeg). There is no separate muscle column: the released recordings are already low-passed
below 50 Hz (checked on the pilot session), so the only muscle index is the gamma band (30-45 Hz),
as in extraction.eeg.emg_proxy.

`<stem>.body.csv.gz`, one row per 1 / BODY_FS s, written first (the series file marks the session
as done):
  t      time
  resp   respiration, band-passed 0.1-1 Hz (extraction.peripheral.RESP_BAND), device units
  eda    skin conductance, low-passed at 1 Hz (uS)
A missing channel is NaN. The heart is not written: the R peaks are in `<stem>.beats.npy`.
The pupil is left out on purpose: it follows the luminance of the video.
"""


BODY_FS = 4
SERIES_BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 12), "beta": (12, 30), "gamma": (30, 45)}
REGIONS = ("frontal", "central", "posterior", "all")
WINDOW_S = 2.0


def band_series(x: np.ndarray, fs: float) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Window centres (s) and, per band, the channels x time band power (NaN for a flat channel)."""
    x = np.atleast_2d(x)
    n = int(WINDOW_S * fs)
    out, times = {}, None
    for ch, row in enumerate(x):                 # one channel at a time: a whole-session spectrogram is large
        row = np.asarray(row, dtype=float)
        f, times, p = spectrogram(row, fs=fs, window="hann", nperseg=n, noverlap=n // 2, scaling="density",
                                  detrend="constant")
        for band, (lo, hi) in SERIES_BANDS.items():
            sel = (f >= lo) & (f <= hi)
            out.setdefault(band, np.full((len(x), len(times)), np.nan))[ch] = (
                np.nan if np.ptp(row) == 0 else np.trapezoid(p[sel], f[sel], axis=0))
    return times, out


def _regions(power: np.ndarray, electrodes: list[str], dead: np.ndarray) -> dict[str, np.ndarray]:
    """Region means of a channels x time power array, dead channels left out."""
    power = np.where(dead[:, None], np.nan, power)
    means = [region_means(power[:, k], electrodes) for k in range(power.shape[1])]
    return {r: np.array([m[r][0] for m in means]) for r in REGIONS}


def series_table(eeg: np.ndarray, electrodes: list[str], t_peaks: np.ndarray, fs: float = FS) -> pd.DataFrame:
    """One row per second from EEG at `fs` Hz (uV) and the R-peak times (see the module docstring)."""
    eeg = np.atleast_2d(eeg)
    dead = np.ptp(eeg, axis=1) == 0
    filt = filter_reference(eeg)
    cols = {}
    for prefix, x in (("pow", filt), ("powc", subtract_beats(filt, t_peaks)[0])):
        cols["t"], power = band_series(x, fs)
        for band in SERIES_BANDS:
            for r, v in _regions(power[band], electrodes, dead).items():
                cols[f"{prefix}_{band}_{r}"] = v
    return pd.DataFrame(cols)


def body_table(sig: dict) -> pd.DataFrame:
    """Respiration and skin conductance of extraction.peripheral.read_peripheral, filtered, at BODY_FS Hz."""
    fs, n = float(sig["fs"]), int(sig["n"])
    resp = _filtered(np.asarray(sig["resp"], float), butter(2, RESP_BAND, "bandpass", fs=fs, output="sos"))
    eda = _filtered(np.asarray(sig["gsr_uS"], float), butter(2, EDA_LOWPASS, "lowpass", fs=fs, output="sos"))
    t = np.arange(int(n / fs * BODY_FS)) / BODY_FS
    rows = np.round(t * fs).astype(int)
    return pd.DataFrame({"t": t, "resp": resp[rows], "eda": eda[rows]})


def series_session(data_dir: Path, pid: str, day: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    bdf = Path(data_dir) / "PREPROCESSED" / pid / f"{pid}_day-{day}_task-emotion-video_multimodal.bdf"
    eeg, electrodes, ecg, fs = read_bdf(bdf)
    brain = series_table(np.ascontiguousarray(to_fs(eeg, fs)), electrodes, r_peaks(ecg, fs))
    del eeg
    return brain, body_table(read_peripheral(bdf))


def write_series(data_dir: Path, out: Path, pid: str, day: int) -> bool:
    """Write both files atomically, the series last; a failure is logged as "series <Error>" and returns False."""
    stem = f"{pid}_day-{day}"
    try:
        brain, body = series_session(data_dir, pid, day)
        for name, tab in ((f"{stem}.body.csv.gz", body), (f"{stem}.series.csv.gz", brain)):
            _atomic(Path(out) / name, lambda p, tab=tab: tab.to_csv(p, index=False, compression="gzip",
                                                                    float_format="%.6g"))
    except Exception as err:   # exploratory files: one bad session must not stop the pass
        log_failure(out, stem, f"series {type(err).__name__}: {err}")
        return False
    return True


# ====================================================================================================
# split
# ====================================================================================================
DOC_SPLIT = """Exploration/confirmation participant split.

Roughly `frac` of the participants of each cohort go to exploration (where all
tuning happens); the rest are confirmation and stay untouched until the freeze.
"""


# The 8 participants of the 9 November pilot: already inspected with their
# notes, so always placed in exploration. They count in their cohort's quota.
PILOT = ("P067", "P119", "P207", "P221", "P319", "P337", "P340", "P448")

_PATTERN = re.compile(r"^PREPROCESSED/[^/]+/(?P<pid>[^/_]+)_day-(?P<day>\d+)_task-(?P<task>[a-z-]+)_")
REPO = "HABSteam/multimodal-eeg-emotion"


def sessions_on_hub(paths: Iterable[str]) -> pd.DataFrame:
    """Sessions with both an emotion-video and a resting-state file on the same day."""
    tasks: dict[tuple[str, int], set[str]] = {}
    for path in paths:
        m = _PATTERN.match(path)
        if m:
            tasks.setdefault((m["pid"], int(m["day"])), set()).add(m["task"])
    keep = sorted(k for k, t in tasks.items() if {"emotion-video", "resting-state"} <= t)
    return pd.DataFrame(keep, columns=["participant_id", "day"])


def make_split(labels: pd.DataFrame, sessions: pd.DataFrame, frac: float = 0.2,
               seed: int = 0, force_exploration: Sequence[str] = PILOT) -> dict:
    """Split eligible participants per cohort.

    Eligible: at least one non-empty `rating_arousal` and at least one session.
    Forced participants enter exploration first, then a seeded draw over the
    sorted remainder completes the quota of `round(frac * n)` per cohort.
    """
    rated = labels.dropna(subset=["rating_arousal"])
    cohort_of = rated.groupby("participant_id")["cohort"].first()
    eligible = cohort_of[cohort_of.index.isin(sessions["participant_id"])]
    rng = np.random.default_rng(seed)
    exploration: list[str] = []
    for _, members in eligible.groupby(eligible):
        ids = sorted(members.index)
        forced = [p for p in ids if p in set(force_exploration)]
        rest = [p for p in ids if p not in forced]
        extra = max(round(frac * len(ids)) - len(forced), 0)
        drawn = rng.choice(len(rest), size=extra, replace=False) if extra else []
        exploration += forced + [rest[i] for i in drawn]
    exploration = sorted(exploration)
    confirmation = sorted(set(eligible.index) - set(exploration))
    kept = sessions[sessions["participant_id"].isin(eligible.index)]
    days = {p: sorted(int(d) for d in g["day"]) for p, g in kept.groupby("participant_id")}
    return {"exploration": exploration, "confirmation": confirmation, "sessions": days}


def main_split(argv: list[str] | None = None) -> None:
    """List the Hub files, build the split and write it as JSON."""
    parser = argparse.ArgumentParser(description=DOC_SPLIT)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    from huggingface_hub import HfApi  # not a pinned dependency: imported only here

    paths = HfApi().list_repo_files(REPO, repo_type="dataset")
    labels = pd.read_csv(args.labels, na_values=["TESTSUBJECT"])
    split = make_split(labels, sessions_on_hub(paths))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(split, indent=1))


# ====================================================================================================
# batch
# ====================================================================================================
DOC_BATCH = """Extract many sessions in batches: download each batch from the gated dataset, extract it
(extraction/extract.py, then the optional passes) and delete its raw files.

    python -m extraction.extract batch --split analysis/config/split_v1.json --subset confirmation
        --settings analysis/config/settings_v1.json --clean-subset analysis/config/clean_subset_v1.json
        --batch 6 --out out/confirmation --data data --workers 3
"""


LABELS = "labels_train.csv"
BACKOFF_S = (10, 30, 90)    # waits before each download retry


def snapshot_download(**kwargs):
    """Lazy wrapper: huggingface_hub is not a pinned dependency."""
    from huggingface_hub import snapshot_download as download
    return download(**kwargs)


def session_files(pid: str, day: int, source: str = "PREPROCESSED") -> list[str]:
    """Hub paths of one session: emotion-video BDF + record_map, then the metadata.

    The resting-state files are not downloaded: the extraction does not read them.
    """
    base = f"{source}/{pid}/{pid}_day-{day}"
    return [f"{base}_task-emotion-video_multimodal.{ext}" for ext in ("bdf", "record_map")] +         [f"{base}_metadata.json"]


def _download(**kwargs) -> None:
    """snapshot_download, retried after each wait of BACKOFF_S; the last error is raised."""
    for wait in BACKOFF_S:
        try:
            return snapshot_download(**kwargs)
        except Exception as err:   # network errors come in many types
            print(f"download failed ({type(err).__name__}: {err}); retry in {wait} s", flush=True)
            time.sleep(wait)
    return snapshot_download(**kwargs)


def _done(out: Path, pid: str, days: list[int], folder: str = "sessions") -> bool:
    return all((out / folder / f"{pid}_day-{d}.csv.gz").exists() for d in days)


def _periph_days(out: Path, pid: str, days: list[int], kind: str = "periph") -> list[int]:
    """Days whose main csv exists but whose side file (`periph`, `extra` or `series`) is missing."""
    return [d for d in days if (out / "sessions" / f"{pid}_day-{d}.csv.gz").exists()
            and not (out / "sessions" / f"{pid}_day-{d}.{kind}.csv.gz").exists()]


def _extra_job(args: tuple) -> tuple[str, bool]:
    """Top-level (picklable) wrapper of write_extra for one session."""
    data, out, pid, day, labels, setting = args
    return f"{pid}_day-{day}", write_extra(data, out, pid, day, labels, setting)


def _series_job(args: tuple) -> tuple[str, bool]:
    """Top-level (picklable) wrapper of write_series for one session."""
    data, out, pid, day = args
    return f"{pid}_day-{day}", write_series(data, out, pid, day)


def _clean(data: Path, out: Path, pid: str, days: list[int]) -> None:
    """Clean each session of `pid` to out/clean/ (skipping existing files); failures are logged."""
    (out / "clean").mkdir(parents=True, exist_ok=True)
    for d in days:
        stem, npz = f"{pid}_day-{d}", out / "clean" / f"{pid}_day-{d}.npz"
        bdf = data / "PREPROCESSED" / pid / f"{stem}_task-emotion-video_multimodal.bdf"
        if npz.exists() or _done(out, pid, [d], "sessions_clean"):
            continue
        try:
            clean_session(bdf, npz)
        except Exception as err:   # one bad session must not stop the batch
            log_failure(out / "sessions_clean", stem, f"clean {type(err).__name__}: {err}")


def main_batch(argv: list[str] | None = None) -> None:
    """Process the participants of one subset batch by batch."""
    p = argparse.ArgumentParser(description=DOC_BATCH)
    p.add_argument("--split", required=True)
    p.add_argument("--subset", choices=["exploration", "confirmation"], default="exploration")
    p.add_argument("--batch", type=int, default=8, help="participants per batch")
    p.add_argument("--out", required=True)
    p.add_argument("--data", default="data")
    p.add_argument("--settings", help="JSON file with a `settings` list (mandatory for confirmation)")
    p.add_argument("--clean-subset", help="JSON file with `participants`: also run the cardiac-cleaned arm for them")
    p.add_argument("--peripheral-only", action="store_true",
                   help="only write the missing .periph.csv.gz of sessions whose main csv exists")
    p.add_argument("--extras-only", action="store_true",
                   help="only write the missing .extra.csv.gz (oscillations, eye movements) of sessions "
                        "whose main csv exists")
    p.add_argument("--series-only", action="store_true",
                   help="only write the missing .series.csv.gz and .body.csv.gz (continuous brain and body "
                        "series for the alignment model) of sessions whose main csv exists")
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args(argv)
    if a.subset == "confirmation" and not a.settings:
        raise SystemExit("confirmation requires --settings: a frozen settings file")
    if a.clean_subset and not a.settings:
        raise SystemExit("--clean-subset requires --settings: the cleaned arm computes the frozen setting only")
    side = "periph" if a.peripheral_only else "extra" if a.extras_only else "series" if a.series_only else None
    if a.peripheral_only + a.extras_only + a.series_only > 1:
        raise SystemExit("--peripheral-only, --extras-only and --series-only are separate passes")
    if side and not a.settings:
        raise SystemExit("--peripheral-only and --extras-only require --settings, like confirmation")
    if side and a.clean_subset:
        raise SystemExit("--peripheral-only and --extras-only never touch the cleaned arm: drop --clean-subset")
    settings = json.loads(Path(a.settings).read_text())["settings"] if a.settings else CANDIDATES

    split = json.loads(Path(a.split).read_text())
    out, data = Path(a.out), Path(a.data)
    cleaned = set(json.loads(Path(a.clean_subset).read_text())["participants"]) if a.clean_subset else set()
    if side:
        days = {pid: _periph_days(out, pid, split["sessions"][pid], side) for pid in split[a.subset]}
        todo = [pid for pid in split[a.subset] if days[pid]]
    else:
        days = split["sessions"]
        todo = [pid for pid in split[a.subset] if not _done(out, pid, split["sessions"][pid])
                or (pid in cleaned and not _done(out, pid, split["sessions"][pid], "sessions_clean"))]
    print(f"{len(todo)} participant(s) to process out of {len(split[a.subset])}")
    for i in range(0, len(todo), a.batch):
        batch = todo[i:i + a.batch]
        wanted = [f for pid in batch for d in days[pid] for f in session_files(pid, d)]
        if not (data / LABELS).exists():
            wanted.append(LABELS)                     # kept after the batch
        fresh = [f for f in wanted if not (data / f).exists()]
        t0 = time.time()
        try:
            try:
                _download(repo_id=REPO, repo_type="dataset", local_dir=data,
                          allow_patterns=fresh, max_workers=4)
            except Exception as err:
                error = f"{type(err).__name__}: {err}"
                print(f"batch {i // a.batch + 1} skipped, download failed: {error}", flush=True)
                log_failure(out / "sessions", "batch:" + ",".join(batch), "download " + error)
                continue
            t1 = time.time()
            if a.peripheral_only:                     # never touches main csvs, clean arm or beats
                labels = read_labels(data)
                for pid in batch:
                    for d in days[pid]:
                        ok = write_peripheral(data, out / "sessions", pid, d, labels[labels.participant_id == pid])
                        print(f"{pid}_day-{d}: periph {'ok' if ok else 'FAILED'}", flush=True)
                t2 = time.time()
                print(f"batch {i // a.batch + 1}: download {t1 - t0:.0f} s, peripheral {t2 - t1:.0f} s", flush=True)
                continue
            if a.series_only:                         # never touches main csvs, clean arm or beats
                job, what = _series_job, "series"
                jobs = [(data, out / "sessions", pid, d) for pid in batch for d in days[pid]]
                if a.workers > 1:
                    with ProcessPoolExecutor(a.workers) as pool:
                        done = list(pool.map(job, jobs))
                else:
                    done = [job(j) for j in jobs]
                for stem, ok in done:
                    print(f"{stem}: {what} {'ok' if ok else 'FAILED'}", flush=True)
                t2 = time.time()
                print(f"batch {i // a.batch + 1}: download {t1 - t0:.0f} s, {what} {t2 - t1:.0f} s", flush=True)
                continue
            if a.extras_only:                         # never touches main csvs, clean arm or beats
                labels = read_labels(data)
                jobs = [(data, out / "sessions", pid, d, labels[labels.participant_id == pid], settings[0])
                        for pid in batch for d in days[pid]]
                if a.workers > 1:
                    with ProcessPoolExecutor(a.workers) as pool:
                        done = list(pool.map(_extra_job, jobs))
                else:
                    done = [_extra_job(j) for j in jobs]
                for stem, ok in done:
                    print(f"{stem}: extra {'ok' if ok else 'FAILED'}", flush=True)
                t2 = time.time()
                print(f"batch {i // a.batch + 1}: download {t1 - t0:.0f} s, extras {t2 - t1:.0f} s", flush=True)
                continue
            run(data, out, pids=batch, settings=settings, workers=a.workers)
            sub = [pid for pid in batch if pid in cleaned]
            for pid in sub:                           # raw files are still on disk here
                _clean(data, out, pid, split["sessions"][pid])
            if sub:
                run(data, out, pids=sub, settings=settings, workers=a.workers, source="clean")
            t2 = time.time()
        finally:
            for f in fresh:                           # only what this batch downloaded
                if f != LABELS:
                    (data / f).unlink(missing_ok=True)
            for pid in batch:
                folder = data / "PREPROCESSED" / pid
                if folder.is_dir() and not any(folder.iterdir()):
                    folder.rmdir()
        free = shutil.disk_usage(data).free / 1e9
        print(f"batch {i // a.batch + 1}: download {t1 - t0:.0f} s, extraction {t2 - t1:.0f} s, "
              f"free {free:.1f} GB", flush=True)


COMMANDS = {"split": main_split, "batch": main_batch}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        sys.exit(f"usage: python {sys.argv[0]} {{{'|'.join(COMMANDS)}}} [options]")
    command = sys.argv.pop(1)
    sys.argv[0] = f"{sys.argv[0]} {command}"
    COMMANDS[command]()
