"""Tests of analysis/representation/variants.py: three more changes of the alignment, simulated data only."""
import sys

import numpy as np
import pytest

from conftest import ROOT

torch = pytest.importorskip("torch")
sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
import pretrain  # noqa: E402
from fusion import MODALITIES, all_windows  # noqa: E402
from inputs import BODY_FS  # noqa: E402
from pretrain import dense_windows  # noqa: E402
from test_fusion import session, table  # noqa: E402
from test_longer import runs  # noqa: E402
from variants import DROP_CHANNELS, LAG, MASK, augment, compare, lagged, own_loss, train_variant  # noqa: E402


def test_augment_hides_one_stretch_of_time_and_some_channels_of_a_copy():
    rng = np.random.default_rng(0)
    heart = torch.ones(50, 1, 60)
    out = augment(heart, rng)
    assert heart.min() == 1 and out.shape == heart.shape                  # the input is not touched
    hidden = (out[:, 0] == 0).numpy()
    assert (hidden.sum(1) == round(MASK * 60)).all()
    assert all(np.ptp(np.flatnonzero(h)) == round(MASK * 60) - 1 for h in hidden)      # one stretch
    assert len({int(np.flatnonzero(h)[0]) for h in hidden}) > 5           # not always at the same place
    brain = augment(torch.ones(400, 20, 14), rng)
    dead = (brain == 0).all(2).float().mean().item()
    assert abs(dead - DROP_CHANNELS) < 0.03 and ((brain == 0).sum(2) >= round(MASK * 14)).all()


def test_own_loss_is_lower_when_a_window_and_its_hidden_version_agree_and_compares_within_a_session():
    g = torch.Generator().manual_seed(0)
    z = torch.nn.functional.normalize(torch.randn(16, 32, generator=g), dim=1)
    t, one = torch.tensor(np.log(10.0)), torch.zeros(16, dtype=torch.long)
    assert own_loss(z, z, one, t) < 0.2 * own_loss(z, z.flip(0), one, t)
    alone = torch.arange(16)                                              # every window in its own session
    assert own_loss(z, z.flip(0), alone, t) < 1e-6                        # nothing to compare with


@pytest.mark.parametrize("variant", ["own", "robust"])
def test_train_variant_gives_encoders_that_still_find_the_signal(variant):
    trials, sessions = table(12, True, seed=1)
    trials, win, usable = all_windows(trials, sessions)
    torch.manual_seed(0)
    enc = train_variant([dense_windows(s) for s in sessions], 6, np.random.default_rng(0), variant)
    assert set(enc) == set(MODALITIES) and not enc["brain"].training
    with torch.no_grad():
        z = np.hstack([enc[m](torch.from_numpy(win[m])).numpy() for m in MODALITIES])
    assert z.shape == (360, 128) and np.isfinite(z).all()
    x = z - np.vstack([z[trials.participant_id == p].mean(0) for p in trials.participant_id])
    y = trials.y.to_numpy()
    w = np.linalg.lstsq(x[:300], y[:300] - 0.5, rcond=None)[0]
    hit = ((x[300:] @ w) > 0) == (y[300:] == 1)
    assert hit.mean() > 0.6
    with pytest.raises(ValueError):
        train_variant([dense_windows(s) for s in sessions], 1, np.random.default_rng(0), "other")


def test_lagged_reads_the_body_later_and_leaves_the_brain():
    s = session("P000", seed=3)
    out = lagged(s)
    k = LAG * BODY_FS
    assert np.array_equal(out["clean"], s["clean"]) and out["h"].dtype == s["h"].dtype and len(out["h"]) == len(s["h"])
    for key in ("h", "resp", "eda"):
        assert np.array_equal(out[key][:-k], s[key][k:])
    assert out["bad"][-k:].all() and out["eda_bad"][-k:].all() and np.array_equal(out["bad"][:-k], s["bad"][k:])
    assert np.array_equal(s["h"], session("P000", seed=3)["h"])           # the session given is not changed


def test_run_with_a_lag_or_a_trainer_scores_the_trials_of_the_plain_run():
    trials, sessions = table(10, True)
    trials["arousal"] = trials.arousal_c + 5
    sessions[0]["bad"][-(LAG * BODY_FS):] = False                         # the lag pushes a last trial out, if any
    args = dict(summaries=("dhr", "eda", "s3"), epochs=2, n_boot=20, names=("fusion_pre",), seed=3)
    plain, late, own = {}, {}, {}
    pretrain.run(trials, sessions, [], keep=plain, **args)
    pretrain.run(trials, sessions, [], keep=late, lag=LAG, **args)
    pretrain.run(trials, sessions, [], keep=own, trainer=lambda d, e, r: train_variant(d, e, r, "own"), **args)
    for other in (late, own):
        assert np.array_equal(other["y"], plain["y"]) and np.array_equal(other["who"], plain["who"])
        assert not np.allclose(other["fusion_pre"], plain["fusion_pre"])
    assert late["n_without_lag"] >= 0 and "n_without_lag" not in plain
    with pytest.raises(AssertionError, match="alone"):
        pretrain.run(trials, sessions, [], lag=LAG, summaries=("dhr", "eda", "s3"), epochs=1, n_boot=20)


def test_compare_applies_the_rule_to_the_two_ensembles():
    base, better = runs(4.0), runs(1.5)
    res = compare(base, better, "own", n_boot=300)
    assert res["variant"] == "own" and res["with"]["ensemble"] > res["without"]["ensemble"]
    assert res["with_minus_without"]["ci"][0] > 0 and res["rule"]["deliver_the_change"] is True
    assert compare(base, base, "lag", n_boot=100)["rule"]["deliver_the_change"] is False
