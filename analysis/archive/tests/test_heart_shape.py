"""Tests of analysis/archive/analysis/heart_shape.py on simulated beat times."""
import sys

import numpy as np
import pandas as pd
import pytest

from conftest import ROOT

sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "analysis" / "archive" / "analysis"))
from heart_shape import SHAPE, add_shape, cardiac_shape  # noqa: E402


def beats(rate_of, start=0.0, stop=200.0):
    """Beat times whose instantaneous rate (bpm) at time t is rate_of(t)."""
    t, out = start, []
    while t < stop:
        out.append(t)
        t += 60.0 / rate_of(t)
    return np.asarray(out)


def test_cardiac_shape_finds_a_deceleration_and_its_time():
    def rate(t):
        return 60.0 - 10.0 * np.exp(-0.5 * ((t - 104.0) / 1.0) ** 2)       # dip of 10 bpm, 4 s after onset 100
    s = cardiac_shape(beats(rate), np.array([100.0, 1.0, 50.0]))
    assert list(s.columns) == list(SHAPE)
    assert s.hrs_min[0] == pytest.approx(-8.5, abs=1.5) and 3.0 <= s.hrs_min_time[0] <= 5.0
    assert s.hrs_early[0] < -2 and s.hrs_late[0] > s.hrs_early[0] and s.hrs_max[0] < 1.0
    assert s.iloc[1].isna().all()                                          # no 5 s baseline before onset 1 s
    assert abs(s.hrs_min[2]) < 0.5 and np.isfinite(s.hrs_log_rmssd[0])          # flat rate: nothing happens
    assert np.isnan(s.hrs_log_rmssd[2])                                        # a perfectly regular rhythm has no log RMSSD
    assert cardiac_shape(np.empty(0), np.array([100.0])).isna().all().all()



def test_add_shape_reads_the_beats_of_each_session_and_keeps_the_existing_columns(tmp_path):
    np.save(tmp_path / "P001_day-1.beats.npy", beats(lambda t: 60.0 + 0.5 * np.sin(t)).astype(np.float32))
    trials = pd.DataFrame({"session": ["P001_day-1", "P001_day-1", "P002_day-1"], "onset": [20.0, 60.0, 20.0],
                           "dhr": [1.0, np.nan, 1.0], "hr_late": [70.0, 71.0, 72.0]})
    t, counts = add_shape(trials, tmp_path)
    assert t.hr_late.tolist() == [70.0, 71.0, 72.0]                         # the 10-20 s heart rate is untouched
    assert t.loc[0, list(SHAPE)].notna().all() and t.loc[1, list(SHAPE)].isna().all()   # no dhr: no shape
    assert t.loc[2, list(SHAPE)].isna().all()                               # no beat file
    assert counts == {"trials_with_dhr": 2, "trials_with_shape": 1}
    with pytest.raises(ValueError):
        add_shape(trials.assign(hrs_min=0.0), tmp_path)
