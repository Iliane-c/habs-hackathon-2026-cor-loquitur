"""The frozen pre-trained encoders of the body member: heart, respiration and skin.

    python analysis/representation/pretrain_seeds.py ... --heart-encoder out/ecg_emb --body-encoder out/mantis
        --cross-session --embeddings --out out/confirmation/pretrain_seeds_combined_emb.json

The heart is read by HuBERT-ECG (Coppola et al. 2024, medRxiv, doi:10.1101/2024.11.14.24317328; weights
`Edoardo-BS/hubert-ecg-base`, CC BY-NC 4.0; analysis/representation/heart_encoder.py), the respiration and
the skin conductance by Mantis (Feofanov et al. 2025, arXiv:2502.15637; weights `paris-noah/Mantis-8M`,
Apache-2.0), a general encoder of time series. The weights are never committed and cited at every use.

What Mantis reads: the window of a trial (-5 s to +10 s, 60 samples at 4 Hz, z-scored within the session)
stretched to 512 samples, one channel. Its output (256 values) is z-scored within the session with the
windows taken every 5 s through it, and a small trainable encoder maps it to the shared space; Mantis and
HuBERT-ECG are never trained. A trial whose session has no heart trace keeps a heart window of zeros.
"""
import sys
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
sys.path.insert(0, str(ROOT))
import heart_encoder  # noqa: E402
from inputs import MODALITIES, POST, PRE, trial_windows  # noqa: E402

GENERAL = ("resp", "eda")       # the modalities read by the general encoder
LENGTH = 512                    # samples the general encoder reads
SIZE = 256                      # values it gives per window
BATCH = 1024
STEP = heart_encoder.STEP


def load_model(folder: Path, device: str | torch.device = "cpu"):
    """Mantis with the weights of `folder`, in eval mode."""
    from mantis.architecture import MantisV1
    return MantisV1(device=str(device)).from_pretrained(str(folder)).to(device).eval()


def embedder(model, device: str | torch.device = "cpu") -> Callable[[np.ndarray], np.ndarray]:
    """windows x 1 x samples -> windows x SIZE: each window stretched to LENGTH and read by the frozen model."""
    @torch.no_grad()
    def embed(x: np.ndarray) -> np.ndarray:
        out = [model(F.interpolate(torch.from_numpy(np.ascontiguousarray(x[i:i + BATCH], np.float32)).to(device),
                                   size=LENGTH, mode="linear", align_corners=True)).float().cpu().numpy()
               for i in range(0, len(x), BATCH)]
        return np.nan_to_num(np.concatenate(out)) if out else np.zeros((0, SIZE), np.float32)
    return embed


def _dense(s: dict, step: int = STEP) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    starts = np.arange(PRE, len(s["clean"]) - POST + 2, step)
    win, ok = trial_windows(s, starts)
    return starts, win, ok


def attach(sessions: list[dict], embed: Callable[[np.ndarray], np.ndarray]) -> None:
    """Gives each session, under `general`, the encoder, the embeddings of its windows taken every STEP s and
    their mean and deviation, per modality."""
    for s in sessions:
        _, win, ok = _dense(s)
        raw = {m: embed(win[m][ok]) for m in GENERAL}
        stats = {m: (e.mean(0), np.where(e.std(0) > 0, e.std(0), 1)) if len(e) else (np.zeros(SIZE), np.ones(SIZE))
                 for m, e in raw.items()}
        s["general"] = {"embed": embed, "stats": stats,
                        "dense": {m: ((raw[m] - stats[m][0]) / stats[m][1]).astype(np.float32) for m in GENERAL}}


def trial_body(trials: pd.DataFrame, sessions: list[dict], win: dict[str, np.ndarray]) -> tuple[dict, np.ndarray]:
    """The body windows of the trials (the table and the windows of fusion.all_windows) from the pre-trained
    encoders, and the trials that have a heart trace."""
    heart, has = heart_encoder.trial_heart(trials, sessions)
    out = {m: np.zeros((len(trials), SIZE, 1), np.float32) for m in GENERAL}
    by_session = {s["session"]: s for s in sessions}
    for name, tr in trials.groupby("session", sort=False):
        idx, g = tr.index.to_numpy(), by_session[name]["general"]
        for m in GENERAL:
            out[m][idx, :, 0] = (g["embed"](win[m][idx]) - g["stats"][m][0]) / g["stats"][m][1]
    return {"heart": heart, **out}, has


def dense_with(s: dict, step: int = STEP, videos: bool = False) -> dict[str, torch.Tensor]:
    """pretrain.dense_windows with the body of the pre-trained encoders; a window without a heart trace is left out.
    With `videos`, also `v`, the video of each window (pretrain.window_videos), for the cross-session negatives."""
    assert step == STEP, "the embeddings of the session are those of the windows taken every STEP s"
    starts, win, ok = _dense(s)
    heart, has = heart_encoder.heart_windows(s, starts)
    out = {"brain": win["brain"][ok & has], "heart": heart[ok & has],
           **{m: s["general"]["dense"][m][has[ok]][:, :, None] for m in GENERAL}}
    res = {m: torch.from_numpy(out[m]) for m in MODALITIES}
    if videos:
        from pretrain import window_videos
        res["v"] = torch.from_numpy(window_videos(s, starts)[ok & has])
    return res
