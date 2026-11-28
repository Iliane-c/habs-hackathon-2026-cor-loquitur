"""Tests of analysis/experiments/article_figures.py on made-up result files; no data needed."""
import json
import sys

import pytest

from conftest import ROOT

sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
from article_figures import MODEL_FILES, _first, effect_rows, main, model_rows, prediction_rows  # noqa: E402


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


def test_effect_rows_keep_one_confirmatory_row_per_hypothesis():
    r = effect_rows(RESULTS, CHECKS, COUNTER)
    assert list(r.panel) == ["H1"] * 4 + ["H3"] * 4 and list(r.kind).count("confirmatoire") == 2
    assert r.beta[0] == 0.005 and (r.lo[0], r.hi[0]) == (0.001, 0.009) and r.beta[2] == -0.002
    assert r.beta[7] == 0.0057 and r.n_trials[4] == 10


def test_prediction_rows_are_sorted():
    s = prediction_rows(DECODE)
    assert list(s.set) == ["body", "aperiodic"] and s.label[0] == "Signaux du corps" and s.lo[0] == pytest.approx(0.514)


def test_main_writes_both_figures_and_prefers_the_complete_file(tmp_path):
    files = {"results": RESULTS, "checks": CHECKS, "counter": COUNTER, "decode_first": DECODE,
             "decode": {"status": "partial"}}
    for name, content in files.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(content), encoding="utf-8")
    assert _first(tmp_path, "decode", "decode_first") == DECODE
    out = tmp_path / "figures"
    main(["--folder", str(tmp_path), "--out", str(out)])
    for name in ("figure1_effects", "figure2_prediction"):
        assert (out / f"{name}.png").stat().st_size > 5000 and (out / f"{name}.pdf").exists()
    assert (out / "figure1_effects.csv").exists() and (out / "figure2_prediction_sets.csv").exists()
    with pytest.raises(FileNotFoundError):
        _first(tmp_path, "missing")


def model_files():
    d = lambda v, lo, hi: {"difference": v, "ci": [lo, hi]}   # noqa: E731
    return {
        "fusion": {"status": "complete", "models": {"heart_eda": {"balanced_accuracy": 0.52, "ci": [0.51, 0.53]}}},
        "finetune": {"status": "complete", "differences": {"finetune_minus_fusion": d(0.0, -0.01, 0.01)}},
        "scalp": {"status": "complete", "differences": {"fusion_scalp_minus_fusion": d(0.001, -0.01, 0.012)}},
        "pretrain": {"status": "complete", "differences": {"fusion_dense_minus_fusion": d(0.005, -0.007, 0.016),
                                                           "fusion_bbbd_minus_fusion": d(0.003, -0.008, 0.014)}},
        "pretrain_seeds": {"status": "complete", "mean": {"fusion": 0.536, "fusion_pre": 0.545},
                           "mean_ci": {"fusion": [0.529, 0.543], "fusion_pre": [0.537, 0.552]},
                           "mean_difference": 0.009, "ci": [0.004, 0.014]},
        "ensemble": {"status": "complete", "models": {"fusion_pre": {"ensemble": 0.554, "ensemble_ci": [0.545, 0.564],
                                                                     "difference": 0.009, "ci": [0.004, 0.014]}}},
    }


def test_model_rows_give_the_kept_steps_in_order_and_flag_the_changes_that_exclude_zero():
    steps, changes = model_rows(model_files())
    assert list(steps.step) == ["heart_eda", "fusion", "fusion_pre", "ensemble"]
    assert steps.balanced_accuracy.is_monotonic_increasing and (steps.lo < steps.balanced_accuracy).all()
    assert list(changes.change) == ["finetune", "scalp", "dense", "exploration", "bbbd", "ensemble"]
    assert list(changes.excludes_zero) == [False, False, False, True, False, True]
    assert list(changes.kept) == list(changes.excludes_zero) and "BBBD" in changes.label[4]


def test_main_draws_the_model_figure_only_when_its_files_are_there(tmp_path):
    files = {"results": RESULTS, "checks": CHECKS, "counter": COUNTER, "decode": DECODE, **model_files()}
    for name, content in files.items():
        if name != "ensemble":
            (tmp_path / f"{name}.json").write_text(json.dumps(content), encoding="utf-8")
    out = tmp_path / "figures"
    main(["--folder", str(tmp_path), "--out", str(out)])
    assert (out / "figure2_prediction.png").exists() and not (out / "figure3_model.png").exists()
    (tmp_path / "ensemble.json").write_text(json.dumps(files["ensemble"]), encoding="utf-8")
    main(["--folder", str(tmp_path), "--out", str(out)])
    assert (out / "figure3_model.png").stat().st_size > 10_000 and (out / "figure3_model.pdf").exists()
    assert (out / "figure3_model_steps.csv").exists() and (out / "figure3_model_changes.csv").exists()
    assert set(MODEL_FILES) <= set(files)
