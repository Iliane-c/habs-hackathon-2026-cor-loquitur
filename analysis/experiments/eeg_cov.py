"""Per-trial EEG covariances for test 57 (rule in analysis/experiments/riemann_member.py). EXPLORATORY.

    python analysis/experiments/eeg_cov.py      # writes out/eeg_cov/<stem>.cov.npz, resumable

The raw EEG was not kept after the first extraction, and the disk cannot hold every recording at once, so
each emotion-video session of the scored confirmation participants is handled in turn: its BDF, record map
and metadata are downloaded from the gated dataset (HABSteam/multimodal-eeg-emotion), the covariances are
written, and the files this script downloaded are deleted (files already on disk are left alone).

Per session: EEG read and decimated as by the extraction (extraction.signals.load_session, 250 Hz),
band-passed 0.5-48 Hz and average-referenced (extraction.clean.filter_reference), heartbeat-locked
template subtracted when the heart is usable (extraction.clean.subtract_beats), as the band powers of the
delivered model. For each trial of the session table (out/confirmation/sessions/<stem>.csv.gz) with
keep_eeg, on the video window (onset to onset + 10 s): band-passed in two bands, 4-13 Hz and 13-30 Hz, and
the 19 x 19 covariance of the electrodes of CHANNELS (10-20 positions; FCz for Cz, the reference), shrunk
towards a scaled identity by 1 %. A trial with a dead channel or without keep_eeg is NaN.
"""
import sys
import time
from pathlib import Path

import mne
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from extraction.clean import filter_reference, subtract_beats  # noqa: E402
from extraction.signals import FS, load_session  # noqa: E402

REPO = "HABSteam/multimodal-eeg-emotion"
DATA = ROOT / "data"
SESS = ROOT / "out" / "confirmation" / "sessions"
OUT = ROOT / "out" / "eeg_cov"
CHANNELS = "Fp1 Fp2 F7 F3 Fz F4 F8 T7 C3 FCz C4 T8 P7 P3 Pz P4 P8 O1 O2".split()
BANDS = ((4.0, 13.0), (13.0, 30.0))
SHRINK = 0.01
WINDOW_S = 10.0


def covariances(stem: str, bdf: Path) -> dict:
    s = load_session(bdf)
    eeg = filter_reference(s.eeg)
    if s.ecg_ok:
        eeg, _ = subtract_beats(eeg, s.t_peaks)
    idx = [s.electrodes.index(c) if c in s.electrodes else -1 for c in CHANNELS]
    trials = pd.read_csv(SESS / f"{stem}.csv.gz")
    cov = np.full((len(trials), len(BANDS), len(CHANNELS), len(CHANNELS)), np.nan, "float32")
    if min(idx) < 0:
        return {"marker": trials.marker.to_numpy(), "cov": cov}
    x = eeg[idx]
    banded = [mne.filter.filter_data(x, FS, lo, hi, verbose="ERROR") for lo, hi in BANDS]
    n = int(WINDOW_S * FS)
    for i, tr in enumerate(trials.itertuples(index=False)):
        a = int(round(tr.onset * FS))
        if not bool(tr.keep_eeg) or a < 0 or a + n > x.shape[1]:
            continue
        for b, xb in enumerate(banded):
            w = xb[:, a:a + n]
            if not np.isfinite(w).all() or (w.std(axis=1) == 0).any():
                break
            c = np.cov(w)
            cov[i, b] = (1 - SHRINK) * c + SHRINK * np.trace(c) / len(c) * np.eye(len(c))
    return {"marker": trials.marker.to_numpy(), "cov": cov}


def main() -> None:
    from huggingface_hub import hf_hub_download
    OUT.mkdir(parents=True, exist_ok=True)
    with np.load(ROOT / "out" / "confirmation" / "pretrain_seeds_gpu" / "seed1.npz") as d:
        pids = set(d["who"])
    stems = sorted(p.stem for p in SESS.glob("*.json") if p.stem.split("_")[0] in pids)
    print(f"{len(stems)} sessions of {len(pids)} participants", flush=True)
    t0 = time.time()
    for i, stem in enumerate(stems):
        out = OUT / f"{stem}.cov.npz"
        if out.exists():
            continue
        pid = stem.split("_")[0]
        names = [f"{stem}_metadata.json", f"{stem}_task-emotion-video_multimodal.bdf",
                 f"{stem}_task-emotion-video_multimodal.record_map"]
        local = [DATA / "PREPROCESSED" / pid / n for n in names]
        fetched = []
        try:
            for n, path in zip(names, local):
                if not path.exists():
                    hf_hub_download(REPO, f"PREPROCESSED/{pid}/{n}", repo_type="dataset", local_dir=str(DATA))
                    fetched.append(path)
            np.savez_compressed(out, **covariances(stem, local[1]))
            print(f"[{i + 1}/{len(stems)}] {stem} ok ({time.time() - t0:.0f} s)", flush=True)
        except Exception as err:            # noqa: BLE001  a session that fails is logged and skipped
            print(f"[{i + 1}/{len(stems)}] {stem} FAILED {type(err).__name__}: {err}", flush=True)
        finally:
            for path in fetched:
                path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
