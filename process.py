"""Cor Loquitur entry point, called once by the HABS runner as process(data_dir, out_dir).

Two modes, chosen by the environment variable COR_MODE (else the key `mode` of analysis/config/run.json,
else "predict"):

- "predict" (default): the delivered model of rated arousal (model/predict.py). For every
  session of the participants without any label in labels_train.csv (the organisers' held-out
  participants), or of those given in COR_PREDICT_PIDS / `predict_pids`, it measures the signals
  of the model and writes out_dir/predictions.csv: the probability that each video is rated
  above the participant's own median arousal. The multimodal model (EEG, heart, respiration,
  skin; model/fusion.py) answers where its window can be used, the two-signal model (heart
  and skin; model/model.py) elsewhere. Since 19 November 2026 the combined model
  (model/combined.py, with the pre-trained encoders of model/body.py, downloaded at run time)
  answers first when it can. Physiology only; the video is not used.

- "extract": per-trial EEG 1/f measures and heart rate, the tables of the analyses (extraction/extract.py).
  For every emotion-video session it computes, per trial and per region, the aperiodic exponent
  and offset of the settings and the EMG proxy in the video, pre-video and half-video windows,
  and heart rate before, during and after the video. Results go to out_dir/sessions/: per
  session a csv.gz (written last, it marks the session as done), a json summary and the beat
  times (.beats.npy); failures go to failed.tsv. Configuration: analysis/config/settings_v1.json (key
  `settings`), analysis/config/run.json (keys `pids`, `slice` "i/n"), or COR_PIDS and COR_SLICE.
"""
import json
import os
import sys
from pathlib import Path

# Parallelism is by process, so keep each process single-threaded in BLAS.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "docs" / "starter_kit" / "starting_notebooks"))

from extraction.extract import process as extract_process  # noqa: E402
from model.predict import process as predict_process  # noqa: E402

MODES = ("predict", "extract")


def _mode() -> str:
    if env := os.environ.get("COR_MODE"):
        return env
    run = ROOT / "analysis" / "config" / "run.json"
    return json.loads(run.read_text(encoding="utf-8")).get("mode", "predict") if run.exists() else "predict"


def process(data_dir: Path, out_dir: Path) -> None:
    mode = _mode()
    if mode not in MODES:
        raise ValueError(f"COR_MODE must be one of {MODES}, got {mode!r}")
    (predict_process if mode == "predict" else extract_process)(data_dir, out_dir)
