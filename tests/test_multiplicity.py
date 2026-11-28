"""Tests of analysis/hypotheses/multiplicity.py (inventory of tests, Holm, type S and M errors); no data needed."""
import sys

import numpy as np
import pytest

from conftest import ROOT

sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
from multiplicity import FILES, collect, design, holm, load, table, type_sm  # noqa: E402


def test_holm_matches_a_worked_example_and_keeps_the_order():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.5]) == pytest.approx([0.5]) and holm([0.9, 0.8]) == pytest.approx([1.0, 1.0])
    assert holm([]) == []


def test_type_sm_matches_the_published_example():
    r = type_sm(se=3.28, true_effect=0.1)           # Gelman & Carlin 2014: power .05, S .46, M 77
    assert r["power"] == pytest.approx(0.05, abs=0.005) and r["type_s"] == pytest.approx(0.46, abs=0.02)
    assert r["exaggeration"] == pytest.approx(77, rel=0.1)


def test_type_sm_agrees_with_a_simulation():
    se, true = 1.0, 1.5
    est = np.random.default_rng(0).normal(true, se, 400_000)
    sig = est[np.abs(est) > 1.959964 * se]
    r = type_sm(se, true)
    assert r["power"] == pytest.approx(len(sig) / len(est), abs=0.005)
    assert r["type_s"] == pytest.approx(np.mean(sig < 0), abs=0.002)
    assert r["exaggeration"] == pytest.approx(np.mean(np.abs(sig)) / true, rel=0.01)


def test_type_sm_has_nothing_to_report_for_a_well_powered_test():
    r = type_sm(se=1.0, true_effect=10.0)
    assert r["power"] > 0.999 and r["type_s"] < 1e-9 and r["exaggeration"] == pytest.approx(1.0, abs=1e-3)


def test_design_uses_the_interval_and_the_planned_effects():
    r = design(beta=0.2, ci=(0.004, 0.396), external={"other study": 0.6})
    assert r["se"] == pytest.approx(0.1, rel=1e-3)
    assert set(r["scenarios"]) == {"estimate", "half the estimate", "a quarter of the estimate", "other study"}
    assert r["scenarios"]["a quarter of the estimate"]["exaggeration"] > r["scenarios"]["estimate"]["exaggeration"] > 1
    assert r["scenarios"]["other study"]["true_effect"] == 0.6


NESTED = {"status": "complete",
          "h1": {"n_trials": 10, "beta": {"arousal_w": 0.1, "valence_w": -0.2}, "p": {"arousal_w": 0.01, "valence_w": 0.2},
                 "ci": {"arousal_w": [0.0, 0.2], "valence_w": [-0.5, 0.1]}},
          "part": {"a": {"beta": 1.0, "ci": [0.5, 1.5], "p": 0.001, "n_trials": 7},
                   "b": {"beta": 0.3, "p": 0.04}}}


def test_collect_lists_every_stored_test():
    rows = collect(NESTED, "demo")
    assert [(r["path"], r["effect"]) for r in rows] == [("demo/h1", "arousal_w"), ("demo/h1", "valence_w"),
                                                         ("demo/part/a", ""), ("demo/part/b", "")]
    assert rows[0]["beta"] == 0.1 and rows[0]["ci"] == (0.0, 0.2) and rows[0]["p"] == 0.01 and rows[0]["n_trials"] == 10
    assert rows[3]["ci"] is None and rows[3]["n_trials"] is None


def test_table_corrects_exploratory_tests_only():
    t = table({"results": NESTED, "checks": NESTED})
    conf, expl = t[t.kind == "confirmatory"], t[t.kind == "exploratory"]
    assert len(conf) == len(expl) == 4 and conf.p_holm_family.isna().all() and conf.p_holm_all.isna().all()
    assert set(expl.family) == {"checks/h1", "checks/part"}
    part = expl[expl.family == "checks/part"].set_index("path")
    assert part.p_holm_family["checks/part/a"] == pytest.approx(0.002)
    assert part.p_holm_family["checks/part/b"] == pytest.approx(0.04)
    assert part.p_holm_all["checks/part/a"] == pytest.approx(0.004)      # four exploratory tests in all
    assert (expl.p_holm_all >= expl.p_holm_family - 1e-12).all()


def test_table_uses_three_levels_for_the_multimodal_families():
    nested = {"multimodal": {"arousal": {"single": {"x": {"beta": 1.0, "p": 0.01}}},
                             "valence": {"single": {"x": {"beta": 1.0, "p": 0.01}}}}}
    assert set(table(nested).family) == {"multimodal/arousal/single", "multimodal/valence/single"}


def test_collect_counts_a_permutation_p_value_as_a_test():
    rows = collect({"own": {"body": {"participants": {"logistic": {"auc": 0.53, "p_perm": 0.02, "n_trials": 9}}}}},
                   "decode")
    assert rows == [{"path": "decode/own/body/participants/logistic", "effect": "auc", "beta": 0.53, "ci": None,
                     "p": 0.02, "n_trials": 9}]


def test_load_requires_the_planned_files_and_adds_the_later_ones_when_they_exist(tmp_path):
    import json
    for f in FILES:
        (tmp_path / f"{f}.json").write_text(json.dumps({"status": "complete"}), encoding="utf-8")
    files, missing = load(tmp_path)
    assert set(files) == set(FILES) and missing == ["extras", "decode", "learning", "coupling", "hep", "sdg", "exponents"]
    (tmp_path / "decode.json").write_text(json.dumps({"status": "complete"}), encoding="utf-8")
    faced = tmp_path / "elsewhere.json"
    files, missing = load(tmp_path, faced)
    assert "decode" in files and missing == ["extras", "learning", "coupling", "hep", "sdg", "exponents", "faced"]
    faced.write_text(json.dumps({"status": "complete", "citation": "Chen et al. 2023"}), encoding="utf-8")
    assert "faced" in load(tmp_path, faced)[0]
    (tmp_path / "extras.json").write_text(json.dumps({"status": "partial"}), encoding="utf-8")
    with pytest.raises(RuntimeError):
        load(tmp_path)
    (tmp_path / "counter.json").unlink()
    with pytest.raises(FileNotFoundError):
        load(tmp_path)
