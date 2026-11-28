"""Exploratory: does H1 hold in an independent dataset? Replication on FACED.

FACED: Chen J, Wang X, Huang C, Hu X, Shen X, Zhang D (2023). A large finer-grained affective
computing EEG dataset. Scientific Data 10, 740. doi:10.1038/s41597-023-02650-w. Data: Synapse
syn50614194 (doi:10.7303/syn50614194), read from its BIDS copy on NEMAR (nm000112,
doi:10.82901/nemar.nm000112, CC-BY-4.0). FACED must be cited wherever these results appear. Its
files are never committed and never mixed with the HABS recordings.

H1 (confirmed once on the HABS confirmation set): within a participant, a video rated as more
arousing goes with a steeper EEG aperiodic exponent. FACED has 123 participants who each watched
the same 28 film clips (34 to 129 s) and rated arousal and valence from 0 to 7 after each clip.
This replication is exploratory. The rules below were written before any FACED recording was
opened; only the description of the dataset and one events file (no EEG) had been read.

Measurement, unchanged from the frozen HABS settings (analysis/config/settings_v1.json): exponent of the
censored log-log fit between 3 and 30 Hz without 7-14 Hz, Welch windows of 2 s at 250 Hz, mean
over electrodes; muscle covariate = mean log power between 30 and 45 Hz.
What FACED forces, decided here:
  - recordings at 1000 Hz are decimated to 250 Hz; volts are converted to microvolts;
  - the raw reference is CPz: the scalp electrodes are re-referenced to their common average
    (flat channels left out), as the authors do; the mastoids A1 and A2 are dropped;
  - T3, T4, T5, T6 are renamed T7, T8, P7, P8 so that the regions are those of the HABS analysis;
  - a video is its index; the long version of clip 22 (shown to 25 participants) is another video;
  - order is the rank of the clip in the session; cohort is 1 for sub-000 to sub-060, else 2;
  - a trial is kept when the clip lasts 30 s and the 5 s before it and its end are in the file.
Windows:
  last30   the last 30 s of the clip. PRIMARY: the convention of the authors, and a single rating
           given afterwards reflects mostly the end of the clip.
  first10  the first 10 s, the window of the HABS analysis. Secondary.
  pre      the 5 s before the clip. Stored, not tested.
Model, as H1: exponent ~ arousal_w + arousal_b + valence_w + valence_b + C(video) + muscle +
order + C(cohort), participants as groups, random slope of arousal_w with the same fallback.
One launch. Primary test: arousal_w on the mean over all electrodes in last30, two-sided 5 %.
Secondary, labelled as such: first10, and the three regions in last30.
Reported: estimate, interval and p; the same in standardised units (exponent change for one
within-participant standard deviation of the arousal rating), since the two rating scales differ;
whether the FACED interval holds the HABS estimate; the inverse-variance combination of the two
standardised estimates and the test of their difference.
Decision on the primary test, in standardised units:
  replicated    the interval is above zero
  contradicted  the interval is below zero
  consistent    the interval holds zero and the HABS estimate (expected if power is low: about
                3,400 trials against 15,300)
  inconsistent  the interval holds zero but not the HABS estimate
A result that is not significant says nothing against H1 by itself.

    python analysis/hypotheses/faced.py extract --data D:/FACED --out out/faced
    python analysis/hypotheses/faced.py fit --out out/faced --habs out/confirmation --split analysis/config/split_v1.json
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import pyedflib
from scipy.signal import decimate
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
import confirm  # noqa: E402
from confirm import Z, add_centred, fit_h1  # noqa: E402
from extraction.aperiodic import aperiodic, emg_proxy, region_means  # noqa: E402
from extraction.extract import _atomic, log_failure  # noqa: E402

CITATION = ("Chen J, Wang X, Huang C, Hu X, Shen X, Zhang D (2023). A large finer-grained affective computing "
            "EEG dataset. Scientific Data 10, 740. doi:10.1038/s41597-023-02650-w. Data: Synapse syn50614194, "
            "doi:10.7303/syn50614194; BIDS copy on NEMAR nm000112, doi:10.82901/nemar.nm000112 (CC-BY-4.0).")
FS = 250
WINDOWS = ("last30", "first10", "pre")
PRIMARY = "exp_0_all_last30"
SECONDARY = ("exp_0_all_first10", "exp_0_frontal_last30", "exp_0_central_last30", "exp_0_posterior_last30")
OLD_NAMES = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
MASTOIDS = ("A1", "A2", "M1", "M2")
MIN_CLIP_S = 30.0
PRE_S = 5.0
LONG_CLIP_22_S = 80.0           # clip 22 lasts 75.8 s, or 83.9 s for sub-036 to sub-060
FIRST_COHORT_2 = 61
TO_MICROVOLT = {"V": 1e6, "mV": 1e3, "uV": 1.0, "µV": 1.0, "μV": 1.0}
TASK = "task-watchingVideoClips"


def modern(names: Sequence[str]) -> list[str]:
    """Electrode names in the 10-10 nomenclature used by the regions of extraction.aperiodic."""
    return [OLD_NAMES.get(n.strip(), n.strip()) for n in names]


def cohort(participant: str) -> int:
    return 1 if int(participant.split("-")[1]) < FIRST_COHORT_2 else 2


def bounds(window: str, onset: float, offset: float) -> tuple[float, float]:
    """Start and stop (s) of a window, given the start and the end of the clip."""
    return {"last30": (offset - 30.0, offset), "first10": (onset, onset + 10.0),
            "pre": (onset - PRE_S, onset)}[window]


def trial_rows(events: Path, participant: str, length_s: float) -> pd.DataFrame:
    """One row per clip, in the order shown, with the ratings and whether the EEG windows fit."""
    e = pd.read_csv(events, sep="\t", encoding="utf-8-sig", na_values="n/a")
    e = e[e.video_index.notna()].sort_values("onset").reset_index(drop=True)
    index = e.video_index.astype(int)
    long22 = (index == 22) & (e.duration > LONG_CLIP_22_S)
    t = pd.DataFrame({"participant_id": participant, "cohort": cohort(participant),
                      "video": ["v%02d%s" % (i, "b" if b else "") for i, b in zip(index, long22)],
                      "order": np.arange(1, len(e) + 1), "onset": e.onset.astype(float),
                      "offset": e.onset.astype(float) + e.duration.astype(float),
                      "arousal": e.Arousal.astype(float), "valence": e.Valence.astype(float)})
    reason = np.select([t.onset - PRE_S < 0, t.offset - t.onset < MIN_CLIP_S, t.offset > length_s],
                       ["before_start", "short_video", "after_end"], "")
    t["keep_eeg"], t["reason"] = reason == "", reason
    return t


def reference(eeg: np.ndarray, names: Sequence[str]) -> tuple[np.ndarray, list[str]]:
    """Scalp electrodes re-referenced to their common average; mastoids dropped, flat channels left out of the mean."""
    scalp = [i for i, n in enumerate(names) if n not in MASTOIDS]
    x = np.asarray(eeg[scalp], dtype=np.float32)
    live = np.ptp(x, axis=1) > 0
    return x - x[live].mean(axis=0, keepdims=True), [names[i] for i in scalp]


def read_eeg(bdf: Path) -> tuple[np.ndarray, list[str]]:
    """Every channel of the file in microvolts at FS Hz (float32), and their modern names."""
    rows = []
    with pyedflib.EdfReader(str(bdf)) as r:
        names = modern(r.getSignalLabels())
        for i in range(r.signals_in_file):
            fs, unit = r.getSampleFrequency(i), r.getPhysicalDimension(i).strip()
            if unit not in TO_MICROVOLT or fs % FS:
                raise ValueError(f"{names[i]}: unit {unit!r} or rate {fs} Hz not handled")
            x = r.readSignal(i) * TO_MICROVOLT[unit]
            q = int(fs // FS)
            rows.append((decimate(x, q, zero_phase=True) if q > 1 else x).astype(np.float32))
    n = min(len(x) for x in rows)
    return np.stack([x[:n] for x in rows]), names


def measure(eeg: np.ndarray, names: Sequence[str], trials: pd.DataFrame, settings: Sequence[dict]) -> pd.DataFrame:
    """`trials` with the exponent, offset and muscle proxy of every window, as region means."""
    records = []
    for tr in trials.itertuples(index=False):
        rec = tr._asdict()
        if tr.keep_eeg:
            for w in WINDOWS:
                a, b = bounds(w, tr.onset, tr.offset)
                x = eeg[:, round(a * FS):round(b * FS)].astype(float)
                for r, (m, _) in region_means(emg_proxy(x, FS), names).items():
                    rec[f"emg_{r}_{w}"] = m
                for i, setting in enumerate(settings):
                    exp, off = aperiodic(x, FS, setting)
                    for kind, vals in (("exp", exp), ("off", off)):
                        for r, (m, n) in region_means(vals, names).items():
                            rec[f"{kind}_{i}_{r}_{w}"] = m
                            if kind == "exp" and i == 0 and w == "last30":
                                rec[f"n_el_{r}"] = n
        records.append(rec)
    return pd.DataFrame(records)


def extract_subject(data: Path, participant: str, settings: Sequence[dict]) -> pd.DataFrame:
    stem = Path(data) / participant / "eeg" / f"{participant}_{TASK}"
    eeg, names = reference(*read_eeg(Path(f"{stem}_eeg.bdf")))
    trials = trial_rows(Path(f"{stem}_events.tsv"), participant, eeg.shape[1] / FS)
    return measure(eeg, names, trials, settings)


def standardised(beta: float, se: float, sd_w: float) -> dict:
    """Effect of one within-participant standard deviation of the rating."""
    b, s = beta * sd_w, se * sd_w
    return {"beta": float(b), "se": float(s), "ci": (float(b - Z * s), float(b + Z * s))}


def combine(a: dict, b: dict) -> dict:
    """Inverse-variance mean of two independent estimates, and the test of their difference."""
    wa, wb = 1 / a["se"] ** 2, 1 / b["se"] ** 2
    beta, se = (wa * a["beta"] + wb * b["beta"]) / (wa + wb), (wa + wb) ** -0.5
    z = (a["beta"] - b["beta"]) / np.hypot(a["se"], b["se"])
    return {"beta": float(beta), "se": float(se), "ci": (float(beta - Z * se), float(beta + Z * se)),
            "p": float(2 * norm.sf(abs(beta / se))), "difference": {"z": float(z), "p": float(2 * norm.sf(abs(z)))}}


def decide(ci: Sequence[float], habs: float | None) -> str:
    """Decision on the primary test, from the standardised FACED interval and the HABS estimate."""
    if ci[0] > 0:
        return "replicated"
    if ci[1] < 0:
        return "contradicted"
    if habs is None:
        return "inconclusive"
    return "consistent" if ci[0] <= habs <= ci[1] else "inconsistent"


def _one(trials: pd.DataFrame, outcome: str) -> dict:
    window = outcome.rsplit("_", 1)[1]
    covariates = (f"emg_all_{window}", "order", "C(cohort)")
    r = fit_h1(trials, outcome, covariates)
    cols = [outcome, "arousal", "valence", "video", covariates[0], "order", "cohort"]
    data = add_centred(trials[trials.keep_eeg.astype(bool)].dropna(subset=cols))
    sd_w = float(data.arousal_w.std())
    lo, hi = r["ci"]["arousal_w"]
    se = (hi - lo) / (2 * Z)
    return {"outcome": outcome, "n_trials": r["n_trials"], "n_participants": r["n_participants"],
            "beta": r["beta"]["arousal_w"], "se": float(se), "ci": (lo, hi), "p": r["p"]["arousal_w"],
            "valence": {"beta": r["beta"]["valence_w"], "ci": r["ci"]["valence_w"], "p": r["p"]["valence_w"]},
            "model": r["model"], "converged": r["converged"], "formula": r["formula"], "warnings": r["warnings"],
            "dropped": r["dropped"], "sd_w": sd_w, "standardised": standardised(r["beta"]["arousal_w"], se, sd_w)}


def fit(trials: pd.DataFrame, habs: dict | None) -> dict:
    """The primary and secondary models, the comparison with HABS (`beta`, `se`, `sd_w`) and the decision."""
    primary = _one(trials, PRIMARY)
    out = {"exploratory": True, "citation": CITATION, "primary": primary,
           "secondary": {o: _one(trials, o) for o in SECONDARY}, "habs": None, "combined": None}
    if habs is not None:
        out["habs"] = {**habs, "standardised": standardised(habs["beta"], habs["se"], habs["sd_w"])}
        out["combined"] = combine(primary["standardised"], out["habs"]["standardised"])
        lo, hi = primary["standardised"]["ci"]
        out["faced_interval_holds_habs"] = bool(lo <= out["habs"]["standardised"]["beta"] <= hi)
    out["decision"] = decide(primary["standardised"]["ci"], out["habs"] and out["habs"]["standardised"]["beta"])
    return out


def habs_h1(folder: Path, split_file: Path, participants: Path, results: Path | None = None) -> dict:
    """The confirmatory H1 estimate of HABS and the within-participant SD of its arousal ratings.

    `results` is the output of analysis/hypotheses/confirm.py, by default `folder`/results.json."""
    h1 = json.loads(Path(results or Path(folder) / "results.json").read_text(encoding="utf-8"))["h1"]
    split = json.loads(Path(split_file).read_text(encoding="utf-8"))
    trials = confirm.load_trials(Path(folder) / "sessions", split, "confirmation", participants)
    cols = ["exp_0_all_video", "arousal", "valence", "video", "emg_all_video", "order", "cohort"]
    data = add_centred(trials[trials.keep_eeg.astype(bool)].dropna(subset=cols))
    lo, hi = h1["ci"]["arousal_w"]
    return {"beta": h1["beta"]["arousal_w"], "se": (hi - lo) / (2 * Z), "sd_w": float(data.arousal_w.std()),
            "n_trials": h1["n_trials"], "n_participants": h1["n_participants"]}


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    e = sub.add_parser("extract", help="one table per participant in <out>/sessions")
    e.add_argument("--data", required=True, help="folder of the BIDS copy of FACED")
    e.add_argument("--out", required=True)
    e.add_argument("--settings", default=str(ROOT / "analysis" / "config" / "settings_v1.json"))
    e.add_argument("--only", nargs="*", help="participants to extract (default: all, skipping those done)")
    f = sub.add_parser("fit", help="the models, once every participant is extracted")
    f.add_argument("--out", required=True)
    f.add_argument("--habs", required=True, help="folder of the HABS confirmatory run")
    f.add_argument("--split", required=True)
    f.add_argument("--participants", default=str(ROOT / "data" / "participants_train.csv"))
    f.add_argument("--n-expected", type=int, default=123)
    a = p.parse_args(argv)
    folder = Path(a.out) / "sessions"
    folder.mkdir(parents=True, exist_ok=True)
    if a.command == "extract":
        settings = json.loads(Path(a.settings).read_text(encoding="utf-8"))["settings"]
        for pid in a.only or sorted(d.name for d in Path(a.data).glob("sub-*") if d.is_dir()):
            target = folder / f"{pid}.csv.gz"
            if target.exists() and not a.only:
                continue
            try:
                rows = extract_subject(Path(a.data), pid, settings)
                _atomic(target, lambda tmp: rows.to_csv(tmp, index=False, compression="gzip"))
                print(f"{pid}: {int(rows.keep_eeg.sum())} of {len(rows)} trials", flush=True)
            except Exception as err:                      # one unreadable recording must not stop the others
                log_failure(folder, pid, f"{type(err).__name__}: {err}")
                print(f"{pid}: FAILED {type(err).__name__}: {err}", flush=True)
        return
    tables = sorted(folder.glob("sub-*.csv.gz"))
    if len(tables) != a.n_expected:
        raise SystemExit(f"{len(tables)} participants extracted, {a.n_expected} expected: the model is run once, on all")
    trials = pd.concat([pd.read_csv(t) for t in tables], ignore_index=True)
    results = fit(trials, habs_h1(Path(a.habs), Path(a.split), Path(a.participants)))
    results = {"status": "complete", "code_version": confirm.code_version(), "n_tables": len(tables), **results}
    out = Path(a.out) / "faced.json"
    out.write_text(json.dumps(confirm._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
