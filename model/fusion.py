"""The numpy side of the encoders of the combined model (model/combined.py): `fusion`, `body` and `jepa`.

The encoders of analysis/representation/align.py (EEG, heart, respiration, skin) are written out here, so
that prediction needs numpy and scipy only (no torch); tests/test_model_combined.py checks them against
torch. A trial is read from the window that runs from 5 s before the onset of its video to its end; each
modality is encoded, the embeddings are centred within the participant (no rating used) and go into a
logistic regression. A member's arrays are `<modality>.<layer>.weight|bias` and the regression's
`scaler_mean`, `scaler_scale`, `coef`, `intercept`; a model with `members` gives the mean of theirs.
`measures_proba` is the regression on the per-trial measures (`logistic` of the combined model).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import erf, expit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
from extraction.peripheral import read_peripheral  # noqa: E402
from extraction.series import body_table, series_table  # noqa: E402
from extraction.signals import read_bdf, to_fs  # noqa: E402
from decode import centre  # noqa: E402
from inputs import MODALITIES, lagged_windows, session_inputs, trial_windows  # noqa: E402,F401

STRIDE = {"brain": 1, "heart": 2, "resp": 2, "eda": 2}      # of the first two convolutions (analysis/representation/align.py)
LAYERS = ("conv.0", "conv.2", "conv.4")
PEAK_END_SHIFTS = (2, 4)    # s; the windows moved by these are read with the trial's own (model/combined.py)


def _conv(x: np.ndarray, w: np.ndarray, b: np.ndarray, stride: int) -> np.ndarray:
    """1-D convolution of windows x channels x time, zero padding of half the kernel, as torch.nn.Conv1d."""
    k = w.shape[2]
    x = np.pad(x, ((0, 0), (0, 0), (k // 2, k // 2)))
    views = np.lib.stride_tricks.sliding_window_view(x, k, axis=2)[:, :, ::stride]
    return np.einsum("nclk,ock->nol", views, w, optimize=True) + b[None, :, None]


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1 + erf(x / np.sqrt(2)))


def encode(weights: dict, modality: str, x: np.ndarray) -> np.ndarray:
    """Unit-norm embeddings (windows x DIM) of one modality, the forward pass of analysis/align.Encoder."""
    z = np.asarray(x, float)
    for layer, stride in zip(LAYERS, (STRIDE[modality], STRIDE[modality], 1)):
        z = _gelu(_conv(z, weights[f"{modality}.{layer}.weight"], weights[f"{modality}.{layer}.bias"], stride))
    pooled = np.concatenate([z.mean(2), z.max(2)], 1)
    out = pooled @ weights[f"{modality}.out.weight"].T + weights[f"{modality}.out.bias"]
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def embed(weights: dict, win: dict, chunk: int = 256) -> np.ndarray:
    """The four embeddings of every window, side by side (windows x 4 DIM), `chunk` windows at a time."""
    n = len(win[MODALITIES[0]])
    return np.vstack([np.hstack([encode(weights, m, win[m][i:i + chunk]) for m in MODALITIES])
                      for i in range(0, max(n, 1), chunk)])


def peak_end(weights: dict, views: list[dict]) -> np.ndarray:
    """The peak-end summary of the embeddings of several windows of the same trials (the trial's own first,
    then the moved ones, the last being the end): the mean of their maximum, dimension by dimension, and
    of the last one (analysis/representation/pretrain.py, thirty-fifth test of analysis/representation/stack.py)."""
    embs = [embed(weights, v) for v in views]
    return (np.max(embs, axis=0) + embs[-1]) / 2


def predict_windows(model: dict, win: dict, usable: np.ndarray, participants: np.ndarray,
                    moved: list[dict] | None = None) -> np.ndarray:
    """Probability of the high class for every trial; NaN where the window is unusable. No rating used.

    With `members` in the model, the mean of the probabilities of the members. With `moved` (the windows
    of the same trials moved by PEAK_END_SHIFTS, an unusable one replaced by the trial's own), the input is
    the peak-end summary of the trial's window and of these.
    """
    if "members" in model:
        return np.mean([predict_windows(m, win, usable, participants, moved) for m in model["members"]], axis=0)
    usable = np.asarray(usable, bool)
    p = np.full(len(usable), np.nan)
    if usable.any():
        own = {m: win[m][usable] for m in MODALITIES}
        e = pd.DataFrame(embed(model, own) if moved is None else
                         peak_end(model, [own, *[{m: v[m][usable] for m in MODALITIES} for v in moved]]))
        e["participant_id"] = np.asarray(participants)[usable]
        x = centre(e, [c for c in e if c != "participant_id"]).drop(columns="participant_id").to_numpy(float)
        z = (x - model["scaler_mean"]) / model["scaler_scale"]
        p[usable] = expit(z @ model["coef"] + model["intercept"])
    return p


def measures_proba(blend: dict, table: pd.DataFrame) -> np.ndarray:
    """Probability of the regression on the per-trial measures; NaN for a trial without every measure.

    The measures are z-scored within the participant over its trials that have them all, as the
    regression was fitted (model/train_combined.py). No rating used.
    """
    f = list(blend["features"])
    p = np.full(len(table), np.nan)
    ok = table[f].notna().all(axis=1).to_numpy()
    if ok.any():
        x = centre(table.loc[ok, ["participant_id", *f]].astype({c: float for c in f}), f)[f].to_numpy(float)
        z = (x - np.asarray(blend["scaler_mean"])) / np.asarray(blend["scaler_scale"])
        p[ok] = expit(z @ np.asarray(blend["coef"]) + blend["intercept"])
    return p


def recording(data_dir: Path, pid: str, day: int) -> Path:
    from extraction.locate import session_folder
    return session_folder(Path(data_dir), pid, day) / f"{pid}_day-{day}_task-emotion-video_multimodal.bdf"


def session_of(data_dir: Path, pid: str, day: int, t_peaks: np.ndarray, onsets: np.ndarray) -> dict:
    """The inputs of one session (inputs.session_inputs), read from its recording as the training tables were."""
    bdf = recording(data_dir, pid, day)
    eeg, electrodes, _, fs = read_bdf(bdf)
    series = series_table(np.ascontiguousarray(to_fs(eeg, fs)), electrodes, t_peaks)
    del eeg
    s = session_inputs(series, body_table(read_peripheral(bdf)), t_peaks, f"{pid}_day-{day}", onsets,
                       np.full(len(onsets), None))
    if s is None:
        raise ValueError("the heart or the EEG of the session cannot be used")
    return s


def _arrays(weights: dict, logistic: dict) -> dict:
    arrays = {k: np.asarray(v, "float32") for k, v in weights.items()}
    arrays.update({k: np.asarray(logistic[k], float) for k in ("scaler_mean", "scaler_scale", "coef", "intercept")})
    return arrays
