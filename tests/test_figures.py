"""Tests of analysis/figures.py on made-up result files; no data needed."""
import json
import sys

import pytest

from conftest import ROOT

sys.path.insert(0, str(ROOT / "analysis"))
from figures import _first, curve_rows, effect_rows, main, prediction_rows  # noqa: E402


def node(beta, lo, hi, p, n=10):
    return {"beta": beta, "ci": [lo, hi], "p": p, "n_trials": n}


def h1(beta, lo, hi, p):
    return {"beta": {"arousal_w": beta, "valence_w": -1}, "ci": {"arousal_w": [lo, hi], "valence_w": [-2, 0]},
            "p": {"arousal_w": p, "valence_w": 0.5}, "n_trials": 20}


def cell(ba):
    return {"logistic": {"balanced_accuracy": ba, "ci": [ba - 0.01, ba + 0.01], "auc": ba + 0.01, "n_trials": 5}}


RESULTS = {"status": "complete", "h1": h1(0.005, 0.001, 0.009, 0.01), "h3": node(0.004, 0.002, 0.006, 0.001)}
CHECKS = {"status": "complete", "placebo": {"own": h1(0.006, 0.002, 0.010, 0.01),
                                            "previous": h1(-0.002, -0.006, 0.002, 0.3),
                                            "next": h1(0.001, -0.003, 0.005, 0.6)}}
COUNTER = {"status": "complete", "h3_leak": {"low": node(0.006, 0.003, 0.009, 0.001), "high": node(0.006, 0.003, 0.009, 0.001),
                                             "interaction": {"at_zero_leak": node(0.0057, 0.0025, 0.0088, 0.001)}}}
DECODE = {"status": "complete", "own": {"aperiodic": {"participants_videos": cell(0.506)},
                                        "body": {"participants_videos": cell(0.524)}}}
LEARNING = {"status": "complete", "curve": {"body": {"n_train_participants": 173, "participants": {
    "logistic": {"25": {"balanced_accuracy": 0.52}, "all": {"balanced_accuracy": 0.521}}}}}}


def test_effect_rows_keep_one_confirmatory_row_per_hypothesis():
    r = effect_rows(RESULTS, CHECKS, COUNTER)
    assert list(r.panel) == ["H1"] * 4 + ["H3"] * 4 and list(r.kind).count("confirmatoire") == 2
    assert r.beta[0] == 0.005 and (r.lo[0], r.hi[0]) == (0.001, 0.009) and r.beta[2] == -0.002
    assert r.beta[7] == 0.0057 and r.n_trials[4] == 10


def test_prediction_rows_are_sorted_and_the_curve_ends_with_all_participants():
    s = prediction_rows(DECODE)
    assert list(s.set) == ["body", "aperiodic"] and s.label[0] == "Signaux du corps" and s.lo[0] == pytest.approx(0.514)
    c = curve_rows(LEARNING)
    assert list(c.n_train) == [25, 173] and set(c.set) == {"body"}


def test_main_writes_both_figures_and_prefers_the_complete_file(tmp_path):
    files = {"results": RESULTS, "checks": CHECKS, "counter": COUNTER, "decode_first": DECODE,
             "decode": {"status": "partial"}, "learning": LEARNING}
    for name, content in files.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(content), encoding="utf-8")
    assert _first(tmp_path, "decode", "decode_first") == DECODE
    out = tmp_path / "figures"
    main(["--folder", str(tmp_path), "--out", str(out)])
    for name in ("figure1_effects", "figure2_prediction"):
        assert (out / f"{name}.png").stat().st_size > 5000 and (out / f"{name}.pdf").exists()
    assert (out / "figure1_effects.csv").exists() and (out / "figure2_prediction_curve.csv").exists()
    with pytest.raises(FileNotFoundError):
        _first(tmp_path, "missing")
