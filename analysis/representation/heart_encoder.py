"""The frozen pre-trained encoder of the electrocardiogram in the body member: HuBERT-ECG.

    python analysis/representation/heart_raw.py --split analysis/config/split_v1.json --out out/ecg
    python analysis/representation/heart_encoder.py --ecg out/ecg --weights out/hubert_ecg --out out/ecg_emb

The encoder is HuBERT-ECG base (Coppola et al. 2024, medRxiv, doi:10.1101/2024.11.14.24317328;
weights `Edoardo-BS/hubert-ecg-base` on Hugging Face, CC BY-NC 4.0: non-commercial, never
committed, cited at every use). Its weights are read into the HuBERT model of `transformers`:
no code of the authors is run.

What it reads. It was trained on clinical recordings of 12 leads, 5 s at 100 Hz, the leads one
after the other in one sequence. We have one lead: a segment of 5 s of our lead is given alone, as a
sequence of 500 samples. The band-pass (BAND) and the scaling of each segment to [-1, 1] are those we
read in the paper; the public code does not show them, so they are an assumption.

For every session and every second t, the mean over time of the last layer for the segment
t .. t + 5 s (768 values) is written to `<out>/<session>.npy`. In the model, the heart window of a trial
(-5 s to +10 s) becomes the three segments that cover it, 768 channels x 3 steps, each channel z-scored
within the session; a small trainable encoder maps it to the shared space, and the pre-trained encoder
is never trained.
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from scipy.signal import butter, resample_poly, sosfiltfilt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
sys.path.insert(0, str(ROOT))
from inputs import POST, PRE  # noqa: E402

FS = 100                        # Hz, what the encoder reads
SEGMENT = 5                     # s, what the encoder reads
BAND = (0.05, 47.0)             # Hz
SIZE = 768                      # values per segment
OFFSETS = tuple(range(-PRE, POST, SEGMENT))     # s from the onset: the segments that cover the window
BATCH = 512
STEP = 5                        # s between two windows of the dense alignment (analysis/representation/pretrain.py)


def prepare(ecg: np.ndarray, fs: int) -> np.ndarray:
    """The trace band-passed (BAND, zero-phase) and brought to FS Hz."""
    x = sosfiltfilt(butter(2, BAND, "bandpass", fs=fs, output="sos"), np.nan_to_num(np.asarray(ecg, float)))
    return resample_poly(x, FS, fs).astype(np.float32)


def segments(x: np.ndarray) -> np.ndarray:
    """One row per second t: the samples of t .. t + SEGMENT s, scaled to [-1, 1] (a flat segment: zeros)."""
    n = len(x) // FS - SEGMENT + 1
    if n < 1:
        return np.zeros((0, SEGMENT * FS), np.float32)
    seg = np.lib.stride_tricks.sliding_window_view(x, SEGMENT * FS)[::FS][:n]
    lo, hi = seg.min(1, keepdims=True), seg.max(1, keepdims=True)
    return np.where(hi > lo, 2 * (seg - lo) / np.where(hi > lo, hi - lo, 1) - 1, 0).astype(np.float32)


def load_model(folder: Path):
    """HuBERT-ECG read into the HuBERT model of transformers (its pre-training heads are left out), in eval mode."""
    from safetensors.torch import load_file
    from transformers import HubertConfig, HubertModel
    folder = Path(folder)
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    for key in ("auto_map", "architectures", "model_type", "transformers_version", "torch_dtype", "ensemble_length",
                "vocab_sizes"):
        config.pop(key, None)
    model = HubertModel(HubertConfig(**config))
    found = model.load_state_dict(load_file(str(folder / "model.safetensors")), strict=False)
    assert not found.missing_keys, found.missing_keys
    assert all(k.startswith(("final_proj", "label_embedding")) for k in found.unexpected_keys), found.unexpected_keys
    return model.eval()


@torch.no_grad()
def embed_trace(model, x: np.ndarray, device: str | torch.device = "cpu") -> np.ndarray:
    """seconds x SIZE: for each second, the mean over time of the last layer for the segment that starts there."""
    seg = segments(x)
    out = [model(torch.from_numpy(seg[i:i + BATCH]).to(device)).last_hidden_state.mean(1).float().cpu().numpy()
           for i in range(0, len(seg), BATCH)]
    return np.concatenate(out).astype(np.float16) if out else np.zeros((0, SIZE), np.float16)


def session_embeddings(folder: Path, stem: str) -> np.ndarray | None:
    """The embeddings of a session, each of the SIZE values z-scored within the session; None without a file."""
    f = Path(folder) / f"{stem}.npy"
    if not f.exists():
        return None
    e = np.load(f).astype(np.float32)
    sd = e.std(0)
    return ((e - e.mean(0)) / np.where(sd > 0, sd, 1)).astype(np.float32)


def attach(sessions: list[dict], folder: Path) -> int:
    """Gives each session its embeddings under `hub` (None without a file); returns how many have them."""
    for s in sessions:
        s["hub"] = session_embeddings(folder, s["session"])
    return sum(s["hub"] is not None for s in sessions)


def heart_windows(s: dict, starts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """windows x SIZE x 3 for windows whose video starts at `starts` (s), zeros where the trace does not cover them."""
    starts = np.round(np.asarray(starts, float)).astype(int)
    out, ok = np.zeros((len(starts), SIZE, len(OFFSETS)), np.float32), np.zeros(len(starts), bool)
    hub = s.get("hub")
    if hub is not None and len(starts):
        rows = starts[:, None] + np.array(OFFSETS)[None, :]
        ok = (rows[:, 0] >= 0) & (rows[:, -1] < len(hub))
        out[ok] = hub[rows[ok]].transpose(0, 2, 1)
    return out, ok


def trial_heart(trials: pd.DataFrame, sessions: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """The heart windows of the trials (the table of fusion.all_windows) and the trials that have one."""
    win, has = np.zeros((len(trials), SIZE, len(OFFSETS)), np.float32), np.zeros(len(trials), bool)
    by_session = {s["session"]: s for s in sessions}
    for name, tr in trials.groupby("session", sort=False):
        idx = tr.index.to_numpy()
        win[idx], has[idx] = heart_windows(by_session[name], tr.onset.to_numpy(float))
    return win, has


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--ecg", required=True, help="folder of analysis/representation/heart_raw.py")
    p.add_argument("--weights", required=True, help="folder with config.json and model.safetensors")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    from align import DEVICE
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    todo = [f for f in sorted(Path(a.ecg).glob("*.npz")) if not (out / f"{f.stem}.npy").exists()]
    print(f"{len(todo)} session(s) to embed", flush=True)
    model = load_model(a.weights).to(DEVICE) if todo else None
    for f in todo:
        with np.load(f) as z:
            emb = embed_trace(model, prepare(z["ecg"], int(z["fs"])), DEVICE)
        tmp = out / f"{f.stem}.npy.tmp"
        with open(tmp, "wb") as h:
            np.save(h, emb)
        tmp.replace(out / f"{f.stem}.npy")
    print(f"embeddings in {out}")


if __name__ == "__main__":
    main()
