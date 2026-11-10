"""Cor Loquitur entry point: per-trial EEG 1/f measures and heart rate.

For every emotion-video session this computes, per trial and per region, the
aperiodic exponent and offset of several candidate settings and the EMG proxy in
the video, pre-video and half-video windows, and heart rate before, during and
after the video. Results go to out_dir/sessions/: per session a csv.gz (written
last, it marks the session as done), a json summary (with the settings used and
the code version) and the beat times (.beats.npy); failures go to failed.tsv.
The work lives in cor/extract.py.

Configuration (all optional):
- config/settings_v1.json, key `settings`: the frozen list of settings; without
  it the four candidates of cor/aperiodic.py are computed.
- config/run.json, keys `pids` (list of participant ids) and/or `slice` ("i/n":
  every n-th participant from the i-th, in sorted order).
- Environment variables COR_PIDS ("P001,P002") and COR_SLICE ("i/n") override
  the matching run.json keys.
"""
import os
import sys
from pathlib import Path

# Parallelism is by process, so keep each process single-threaded in BLAS.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "starting_notebooks"))

from cor.extract import process  # noqa: E402,F401
