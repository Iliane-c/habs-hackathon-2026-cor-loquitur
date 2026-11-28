"""Tests of analysis/representation/negatives.py and of the overlap option of the alignment: simulated data only."""
import sys

import numpy as np
import pytest

from conftest import ROOT

torch = pytest.importorskip("torch")
sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
import negatives  # noqa: E402
import pretrain  # noqa: E402
from fusion import MODALITIES, all_windows, loo_loss, train_encoders  # noqa: E402
from inputs import POST, PRE  # noqa: E402
from test_fusion import session, table  # noqa: E402
from test_longer import runs  # noqa: E402


def test_overlapping_windows_of_a_session_are_not_negatives():
    torch.manual_seed(0)
    z = [torch.nn.functional.normalize(torch.randn(6, 4), dim=1) for _ in MODALITIES]
    for zm in z:
        zm[1] = zm[0]                                                      # two windows alike by construction
    group, log_t = torch.tensor([0, 0, 0, 1, 1, 1]), torch.tensor(np.log(10.0))
    far = torch.tensor([0.0, 100, 200, 0, 100, 200])
    assert torch.allclose(loo_loss(z, group, log_t, far), loo_loss(z, group, log_t))
    near = torch.tensor([0.0, 5, 200, 0, 100, 200])                       # windows 0 and 1 share 10 s
    assert loo_loss(z, group, log_t, near) < loo_loss(z, group, log_t)
    assert PRE + POST == 15
    edge = torch.tensor([0.0, 15, 200, 0, 100, 200])                      # 15 s apart: no longer overlapping
    assert torch.allclose(loo_loss(z, group, log_t, edge), loo_loss(z, group, log_t))


def test_timed_dense_windows_carry_their_start():
    s = session()
    plain, timed = pretrain.dense_windows(s), pretrain.dense_windows(s, timed=True)
    assert set(timed) == {*MODALITIES, "t"} and set(plain) == set(MODALITIES)
    assert all(torch.equal(plain[m], timed[m]) for m in MODALITIES) and len(timed["t"]) == len(plain["brain"])
    t = timed["t"].numpy()
    assert t[0] >= PRE and (np.diff(t) % 5 == 0).all() and (np.diff(t) > 0).all()


def test_the_encoders_train_with_the_overlap_left_out():
    _, sessions = table(4, True)
    data = [pretrain.dense_windows(s, timed=True) for s in sessions]
    enc = train_encoders(data, 1, np.random.default_rng(0), exclude_overlap=True)
    assert set(enc) == set(MODALITIES)


def test_folds_of_gives_the_groups_of_run():
    trials, sessions = table(10, True)
    trials["arousal"] = trials.arousal_c + 5
    keep = {}
    pretrain.run(trials, sessions, [], summaries=("dhr", "eda", "s3"), epochs=1, n_boot=10, names=("fusion_pre",),
                 seed=4, keep=keep, keep_embeddings=True)
    fold_of = pretrain.folds_of(all_windows(trials, sessions)[0].participant_id, 4)
    assert np.array_equal(keep["fold"], [fold_of[p] for p in keep["who"]])


def test_run_with_the_overlap_left_out_scores_the_same_trials():
    trials, sessions = table(10, True)
    trials["arousal"] = trials.arousal_c + 5
    args = dict(summaries=("dhr", "eda", "s3"), epochs=2, n_boot=10, names=("fusion_pre",), seed=3)
    plain, changed = {}, {}
    pretrain.run(trials, sessions, [], keep=plain, **args)
    pretrain.run(trials, sessions, [], keep=changed, exclude_overlap=True, **args)
    assert np.array_equal(plain["y"], changed["y"]) and not np.allclose(plain["fusion_pre"], changed["fusion_pre"])
    with pytest.raises(AssertionError, match="apart"):
        pretrain.run(trials, sessions, [], exclude_overlap=True, lag=2, **args)


def test_choose_never_lets_the_test_group_in(monkeypatch):
    trials, sessions = table(10, True)
    seen = []

    def fake(trials_, sessions_, extra, keep_pids, seed, flag, epochs, change):
        assert change == "overlap"
        seen.append((frozenset(keep_pids), flag))
        return 0.6 if flag and len(seen) % 4 == 2 else 0.55
    monkeypatch.setattr(negatives, "inner_score", fake)
    res = negatives.choose(trials, sessions, [], seed=2)
    fold_of = res["fold_of"]
    assert len(res["groups"]) == 5 and len(seen) == 10
    for k in range(5):
        kept, _ = seen[2 * k]
        assert kept == {p for p, f in fold_of.items() if f != k} and seen[2 * k + 1][0] == kept
    assert [g["use_change"] for g in res["groups"]] == [True, False, True, False, True]


def test_nested_takes_each_group_from_its_choice():
    base, changed = runs(4.0, seeds=(1, 2)), runs(1.5, seeds=(1, 2))
    who = base[1]["who"]
    pids = sorted(set(who))
    choice = {str(s): {"fold_of": {p: i % 2 for i, p in enumerate(pids)},
                       "groups": [{"use_change": True}, {"use_change": False}]} for s in (1, 2)}
    out = negatives.nested(base, changed, choice)
    first = np.isin(who, pids[0::2])
    for s in (1, 2):
        assert np.array_equal(out[s]["fusion_pre"][first], changed[s]["fusion_pre"][first])
        assert np.array_equal(out[s]["fusion_pre"][~first], base[s]["fusion_pre"][~first])


def test_compare_writes_the_nested_and_the_plain_comparison(tmp_path):
    base, changed = runs(4.0), runs(1.5)
    for name, r in (("base", base), ("with", changed)):
        (tmp_path / name).mkdir()
        for s, d in r.items():
            np.savez(tmp_path / name / f"seed{s}.npz", **d)
    pids = sorted(set(base[1]["who"]))
    choice = {str(s): {"fold_of": {p: 0 for p in pids}, "groups": [{"use_change": True}] * 5} for s in base}
    (tmp_path / "choice.json").write_text(__import__("json").dumps(choice))
    negatives.main(["compare", "--base", str(tmp_path / "base"), "--with", str(tmp_path / "with"),
                    "--choice", str(tmp_path / "choice.json"), "--out", str(tmp_path / "out.json")])
    res = __import__("json").loads((tmp_path / "out.json").read_text())
    assert res["n_groups_with_change"] == 15 and res["n_groups"] == 15
    assert res["nested"]["with_minus_without"] == res["plain_for_reference"]["with_minus_without"]
    assert res["nested"]["variant"] == "overlap_nested" and res["nested"]["rule"]["deliver_the_change"] is True
    assert "P000" not in (tmp_path / "out.json").read_text()
