"""Heartbeat-locked template subtraction: remove the heart's field leaking into the EEG."""
import os
from pathlib import Path

import mne
import numpy as np

from extraction.signals import FS, r_peaks, read_bdf, to_fs

EPOCH = (-25, 76)   # samples around a beat at FS Hz: -100 to +300 ms, 101 samples


def filter_reference(eeg: np.ndarray) -> np.ndarray:
    """Band-pass 0.5-48 Hz and average-reference EEG at FS Hz (float64).

    Shared with analysis/archive/analysis/clean_check.py (git tag archive-2026-11-28)."""
    eeg = mne.filter.filter_data(np.asarray(eeg, dtype=np.float64), FS, 0.5, 48.0, verbose="ERROR")
    return eeg - eeg.mean(axis=0)


def subtract_beats(eeg: np.ndarray, t_peaks: np.ndarray, n_neighbours: int = 30) -> tuple[np.ndarray, int]:
    """Subtract the beat-locked template from EEG at FS Hz (see clean_session); the EEG and the beats corrected."""
    centres = np.round(np.asarray(t_peaks, float) * FS).astype(int)
    centres = centres[(centres + EPOCH[0] >= 0) & (centres + EPOCH[1] <= eeg.shape[1])]
    out = eeg.copy()
    if len(centres) > 1:
        epochs = np.stack([eeg[:, c + EPOCH[0]:c + EPOCH[1]] for c in centres])   # beats x ch x 101
        for i, c in enumerate(centres):
            others = np.delete(np.arange(len(centres)), i)
            near = others[np.argsort(np.abs(centres[others] - c), kind="stable")[:n_neighbours]]
            out[:, c + EPOCH[0]:c + EPOCH[1]] -= epochs[near].mean(axis=0)
    return out, (len(centres) if len(centres) > 1 else 0)


def clean_session(bdf: Path, out_npz: Path, n_neighbours: int = 30) -> dict:
    """Filter 0.5-48 Hz, average-reference, then subtract a beat-locked template per beat.

    For each beat the template is, per channel, the mean EEG epoch of the `n_neighbours`
    beats nearest in time, leaving the beat itself out so that an odd beat is not cancelled
    by its own template. Beats whose epoch leaves the recording are skipped. Epochs closer
    than 400 ms overlap: every template comes from the original (uncorrected) signal and is
    subtracted in turn, so a sample shared by two epochs receives both subtractions.
    The rectangular epoch edges leave a small step; on synthetic 1/f noise they were checked
    and do not shift the exponent (within +-0.005). A check on real sessions is planned.

    Limitation: brain activity that is locked to the heartbeat (the heartbeat-evoked potential,
    partly inside the 200-300 ms window) looks like the leak and is removed with it, so this
    cleaning slightly understates any genuine beat-locked brain signal.

    Writes an .npz (eeg in uV at FS Hz, electrodes, fs, ecg, ecg_fs) read by `load_session`,
    atomically, and returns the number of beats found and corrected.
    """
    if n_neighbours < 1:
        raise ValueError(f"n_neighbours must be at least 1, got {n_neighbours}.")
    eeg, electrodes, ecg, ecg_fs = read_bdf(bdf)
    eeg = filter_reference(to_fs(eeg, ecg_fs))        # its anti-alias filter lies above 48 Hz

    t = r_peaks(ecg, ecg_fs)
    out, n_corrected = subtract_beats(eeg, t, n_neighbours)

    Path(out_npz).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(out_npz).with_name(Path(out_npz).name + ".tmp")
    try:
        with open(tmp, "wb") as f:                    # a file object: savez adds no suffix
            np.savez(f, eeg=out.astype(np.float32), electrodes=np.array(electrodes), fs=FS,
                     ecg=ecg, ecg_fs=ecg_fs)
        os.replace(tmp, out_npz)
    finally:
        tmp.unlink(missing_ok=True)                   # nothing left behind if savez failed
    return {"n_beats": int(len(t)), "n_corrected": int(n_corrected), "method": "template",
            "n_neighbours": n_neighbours}
