import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
import coupling_personal as cp  # noqa: E402


def _toy(effect: float, n_people=80, n_clips=40, seed=0) -> pd.DataFrame:
    """Each person sees each clip; the person's part rises by `effect` per unit of e*h."""
    rng = np.random.default_rng(seed)
    n = n_people * n_clips
    e, h, m = rng.standard_normal((3, n))
    clip = np.tile(rng.standard_normal(n_clips), n_people)
    personal = effect * e * h + rng.standard_normal(n)
    return pd.DataFrame({"participant_id": np.repeat(np.arange(n_people).astype(str), n_clips),
                         "video": np.tile(np.arange(n_clips).astype(str), n_people),
                         cp.EXPONENT: e, "dhr": h, cp.MUSCLE: m,
                         "personal_part": personal, "clip_part": clip})


def test_design_centres_every_term_within_the_person():
    d = cp.design(_toy(0.0))
    means = d.groupby("participant_id")[["e", "h", "m", "eh", "mh"]].mean().abs().to_numpy()
    assert means.max() < 1e-9
    assert np.allclose(d.groupby("participant_id").e.std(), 1)


def test_a_coupling_effect_on_the_person_is_found_in_both_models():
    d = cp.design(_toy(0.5))
    res = {k: cp.fit(d, ["personal_part", "clip_part"], t, n_boot=100) for k, t in cp.TERMS.items()}
    assert res["A"]["personal_part"]["eh"]["ci"][0] > 0.3
    assert res["B"]["eh_personal_minus_clip"]["ci"][0] > 0
    assert cp.verdict(res) == "carries the person's part (positive)"


def test_no_effect_gives_not_shown():
    d = cp.design(_toy(0.0))
    res = {k: cp.fit(d, ["personal_part", "clip_part"], t, n_boot=100) for k, t in cp.TERMS.items()}
    assert cp.verdict(res) == "not shown"
