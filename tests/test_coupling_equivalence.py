import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
sys.path.insert(0, str(Path(__file__).resolve().parent))
import coupling_equivalence as ce  # noqa: E402
import coupling_personal as cp  # noqa: E402
from test_coupling_personal import _toy  # noqa: E402


def test_standardise_gives_unit_spread():
    d = ce.standardise(cp.design(_toy(0.3)))
    assert np.isclose(d.personal_part.std(), 1) and np.isclose(d.eh.std(), 1)


def test_no_effect_on_many_trials_is_within_the_bound():
    d = ce.standardise(cp.design(_toy(0.0, n_people=300, n_clips=60)))
    r = ce.equivalence(d, cp.TERMS["A"], n_boot=100)
    assert r["within_bound"] and r["smallest_bound_accepted"] < ce.BOUND


def test_a_real_effect_is_not_within_the_bound():
    d = ce.standardise(cp.design(_toy(0.3)))
    r = ce.equivalence(d, cp.TERMS["B"], n_boot=100)
    assert not r["within_bound"] and r["coef_std"] > ce.BOUND
