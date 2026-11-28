"""Pre-trained encoders for the whole body: heart, respiration and skin. EXPLORATORY.

    python analysis/representation/pretrain_seeds.py ... --heart-encoder out/ecg_emb --body-encoder out/mantis
        --out out/confirmation/pretrain_seeds_body.json
    python analysis/representation/body_encoders.py --base out/confirmation/pretrain_seeds
        --with out/confirmation/pretrain_seeds_body --out out/confirmation/variant_body.json
    python analysis/representation/pretrain_seeds.py ... --body-encoder out/mantis
        --out out/confirmation/pretrain_seeds_general.json
    python analysis/representation/body_encoders.py --general --base out/confirmation/pretrain_seeds
        --with out/confirmation/pretrain_seeds_general --out out/confirmation/variant_general.json

Run after the one-shot confirmatory analysis: every number here is exploratory.
analysis/representation/heart_encoder.py gave the heart to a frozen pre-trained encoder. Here the three body
modalities are: the heart as there (HuBERT-ECG, Coppola et al. 2024, medRxiv,
doi:10.1101/2024.11.14.24317328; weights `Edoardo-BS/hubert-ecg-base`, CC BY-NC 4.0), the
respiration and the skin conductance by Mantis (Feofanov et al. 2025, arXiv:2502.15637; weights
`paris-noah/Mantis-8M`, Apache-2.0; package `mantis-tsfm`), a general encoder of time series: no
encoder made for respiration has public weights, and the weights of the one made for the skin
(UME, arXiv:2603.16878) were not found. The weights are never committed and cited at every use.

What Mantis reads. The window of a trial (-5 s to +10 s, 60 samples at 4 Hz, z-scored within the
session as before) is stretched to 512 samples by linear interpolation, the length the authors
recommend, and given as one channel. Its output (256 values, the default output of the model) is
z-scored within the session, with the mean and the deviation of the windows taken every 5 s
through the session. A small trainable encoder (the one of the brain: three convolutions) maps it
to the shared space; Mantis and HuBERT-ECG are never trained. Only `fusion_pre` is run: same seeds
(1 to 5), same groups of participants, same brain, same epochs, same regression, same scored trials.
A trial whose session has no heart trace keeps a heart window of zeros.

Only this setting is tried, written here before any run.
Rule, written before the runs, the same as analysis/representation/variants.py: the change is delivered only if
the ensemble with it minus the ensemble without it is positive and its interval excludes zero
(participants resampled). It is the sixth change of the alignment tested this way.

Second run, written after the first and before it is run (`--general`): the heart alone did not
help, so the same Mantis setting is run for the respiration and the skin with our own heart
encoder, to see whether the two signals carry what the first run showed. Same rule. It is the
seventh change tested on the same trials: its result is read with that in mind.

Verification on new seeds, written on 16 November after the first run and before this one. The
first run was compared with reference seeds trained on the processor, and the run itself on the
graphics card. Against reference seeds retrained on the graphics card, the first run passed the
rule; the reference was changed after the result was seen, so the gain is checked as the gain of
the alignment on more recordings was (analysis/representation/pretrain_seeds.py): the reference (`--embeddings`)
and the first run are both trained again with seeds 6 to 10, on the graphics card, and nothing else
changes. Same rule on these seeds alone: the change is kept only if the ensemble with it minus the
ensemble without it is positive and its interval excludes zero. If it is, delivering it is still a
decision of the team: the prediction would need torch and both encoders, and the weights of
HuBERT-ECG are for non-commercial use only.
The output holds no value of a single participant or session.
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
sys.path.insert(0, str(ROOT))
import confirm  # noqa: E402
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


def trial_general(trials: pd.DataFrame, sessions: list[dict], win: dict[str, np.ndarray]) -> tuple[dict, np.ndarray]:
    """trial_body without the heart, which stays ours: every trial keeps its windows."""
    out = {m: np.zeros((len(trials), SIZE, 1), np.float32) for m in GENERAL}
    by_session = {s["session"]: s for s in sessions}
    for name, tr in trials.groupby("session", sort=False):
        idx, g = tr.index.to_numpy(), by_session[name]["general"]
        for m in GENERAL:
            out[m][idx, :, 0] = (g["embed"](win[m][idx]) - g["stats"][m][0]) / g["stats"][m][1]
    return out, np.ones(len(trials), bool)


def dense_general(s: dict, step: int = STEP) -> dict[str, torch.Tensor]:
    """pretrain.dense_windows with the respiration and the skin of the general encoder; the heart stays ours."""
    assert step == STEP, "the embeddings of the session are those of the windows taken every STEP s"
    _, win, ok = _dense(s)
    out = {**{m: win[m][ok] for m in MODALITIES}, **{m: s["general"]["dense"][m][:, :, None] for m in GENERAL}}
    return {m: torch.from_numpy(out[m]) for m in MODALITIES}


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


def compare(base: dict[int, dict], changed: dict[int, dict], n_boot: int = 2000, seed: int = 0,
            name: str = "body_encoders") -> dict:
    from variants import compare as rule
    return rule(base, changed, name, n_boot, seed)


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--base", required=True, help="folder of the seed files of the delivered alignment")
    p.add_argument("--with", dest="changed", required=True, help="folder of the seed files with the change")
    p.add_argument("--out", required=True)
    p.add_argument("--general", action="store_true", help="the run with our own heart encoder")
    a = p.parse_args(argv)
    from longer import load
    results = {"code_version": confirm.code_version(), "status": "complete", "exploratory": True,
               "settings": {"heart": "ours, trained by the alignment" if a.general else
                                     "HuBERT-ECG base (Edoardo-BS/hubert-ecg-base, CC BY-NC 4.0), frozen",
                            "respiration_and_skin": "Mantis-8M (paris-noah/Mantis-8M, Apache-2.0), frozen",
                            "length": LENGTH, "output": "default"},
               **compare(load(a.base), load(a.changed), name="general_encoders" if a.general else "body_encoders")}
    Path(a.out).write_text(json.dumps(confirm._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
