"""The body read by the pre-trained encoders, for the combined model (model/combined.py). Needs torch.

The heart is read by HuBERT-ECG (Coppola et al. 2024, medRxiv, doi:10.1101/2024.11.14.24317328; weights
`Edoardo-BS/hubert-ecg-base`, CC BY-NC 4.0), the respiration and the skin by Mantis (Feofanov et al.
2025, arXiv:2502.15637; weights `paris-noah/Mantis-8M`, Apache-2.0; architecture copied in
model/third_party/mantis). Both are frozen. Their weights are downloaded from Hugging Face the first
time they are needed (never committed); when the download fails, the caller falls back to the delivered
model.

The windows are those of analysis/representation.py, as in the training of the combined model:
  heart   for each second t of the recording, the mean over time of the last layer of HuBERT-ECG for
          the trace of t .. t + 5 s (analysis/representation.py heart_encoder), each value z-scored within the
          session; the window of a trial is the three segments that cover -5 s .. +10 s;
  resp, eda  the window of the trial (60 samples at 4 Hz) stretched to 512 samples and read by
          Mantis, z-scored with the mean and deviation of the windows taken every 5 s through the session.
No rating is used.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "model" / "third_party"))

HEART_REPO = "Edoardo-BS/hubert-ecg-base"
MANTIS_REPO = "paris-noah/Mantis-8M"


def device() -> str:
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_encoders(heart: str | Path | None = None, general: str | Path | None = None) -> dict:
    """The two frozen encoders, from local folders when given, else downloaded from Hugging Face."""
    import representation
    from huggingface_hub import snapshot_download
    from mantis.architecture import MantisV1
    dev = device()
    heart = heart or snapshot_download(HEART_REPO, allow_patterns=["config.json", "model.safetensors"])
    hub = representation.load_model(Path(heart)).to(dev)
    mantis = MantisV1(device=dev).from_pretrained(str(general or MANTIS_REPO)).to(dev).eval()
    return {"heart": hub, "general": mantis, "device": dev}


def heart_embeddings(encoders: dict, ecg: np.ndarray, fs: int) -> np.ndarray:
    """seconds x 768, z-scored within the session, from the raw ECG trace (as out/ecg_emb was built)."""
    import representation
    from representation import ECG_FS, to_rate
    trace = to_rate(ecg, fs, ECG_FS)
    e = representation.embed_trace(encoders["heart"], representation.prepare(trace, ECG_FS),
                                  encoders["device"]).astype(np.float32)
    sd = e.std(0)
    return ((e - e.mean(0)) / np.where(sd > 0, sd, 1)).astype(np.float32)


def read_ecg(bdf: Path) -> tuple[np.ndarray, int]:
    """The ECG channel of a recording and its rate."""
    from extraction.signals import RAW_FS
    from representation import read_ecg as read
    return read(Path(bdf)), RAW_FS


def trial_windows(encoders: dict, s: dict, win: dict, onsets: np.ndarray, hub: np.ndarray | None
                  ) -> tuple[dict, np.ndarray]:
    """The body windows of the trials of one session (`win`: their windows of inputs.trial_windows) and
    the trials that have a heart trace; the brain window is kept as it is."""
    import representation
    import representation
    s = {**s, "hub": hub}
    representation.attach_body_encoders([s], representation.embedder(encoders["general"], encoders["device"]))
    heart, has = representation.heart_windows(s, np.asarray(onsets, float))
    g = s["general"]
    out = {m: ((g["embed"](win[m]) - g["stats"][m][0]) / g["stats"][m][1])[:, :, None].astype(np.float32)
           for m in representation.GENERAL}
    return {"brain": win["brain"], "heart": heart, **out}, has
