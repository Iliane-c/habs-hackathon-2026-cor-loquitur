"""Tests of the inter-subject term of analysis/pretrain.py and of analysis/archive/analysis/intersubject.py."""
import sys

import numpy as np
import pytest

from conftest import ROOT

torch = pytest.importorskip("torch")
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "analysis" / "archive" / "analysis"))
import pretrain  # noqa: E402
from fusion import MODALITIES, all_windows  # noqa: E402
from inputs import BODY_FS, POST  # noqa: E402
from intersubject import compare  # noqa: E402
from pretrain import dense_windows, isc_loss, train_isc, video_pairs  # noqa: E402
from test_fusion import session, table  # noqa: E402
from test_longer import runs  # noqa: E402


def test_video_pairs_keep_the_videos_seen_by_two_participants_of_the_rows():
    video = np.array(["a", "a", "b", "b", "c", "a", "b"])
    who = np.array(["p", "q", "p", "p", "q", "r", "r"])
    pairs = video_pairs(video, who, np.array([0, 1, 2, 3, 4, 6]))        # row 5 is not a training row
    assert set(pairs) == {"a", "b"}                                       # c: one participant only
    assert sorted(map(list, pairs["a"])) == [[0], [1]] and sorted(map(list, pairs["b"])) == [[2, 3], [6]]


def test_isc_loss_is_lower_when_the_two_participants_agree():
    g = torch.Generator().manual_seed(0)
    z = torch.nn.functional.normalize(torch.randn(16, 32, generator=g), dim=1)
    t = torch.tensor(np.log(10.0))
    assert isc_loss(z, z, t) < 0.2 * isc_loss(z, z.flip(0), t)


def shared_videos(n_people=12, seed=0):
    """Each video adds its own pattern over time to the brain of every viewer; nothing is shared with the body."""
    trials, sessions = table(n_people, False, seed=seed)
    rng = np.random.default_rng(seed)
    pattern = {f"v{k}": rng.standard_normal((POST, 20)) * 1.5 for k in range(30)}
    for s in sessions:
        tr = trials[trials.session == s["session"]]
        for a, v in zip(s["onset"].astype(int), tr.video):
            s["clean"][a:a + POST] += pattern[v]
    return trials, sessions


def test_train_isc_makes_the_brain_of_a_new_participant_point_to_the_video():
    trials, sessions = shared_videos()
    trials, win, usable = all_windows(trials, sessions)
    who = trials.participant_id.to_numpy()
    train = np.flatnonzero(usable & (who != "P011"))
    data = [dense_windows(s) for s in sessions if s["pid"] != "P011"]
    torch.manual_seed(0)
    enc = train_isc(data, win, video_pairs(trials.video.to_numpy(), who, train), 12, np.random.default_rng(0))
    with torch.no_grad():
        z = enc["brain"](torch.from_numpy(win["brain"])).numpy()
    new, ref = np.flatnonzero(who == "P011"), np.flatnonzero(who == "P000")
    order = {v: i for i, v in enumerate(trials.video[ref])}
    sim = z[new] @ z[ref].T
    hit = sim.argmax(1) == np.array([order[v] for v in trials.video[new]])
    assert hit.mean() > 0.5                                               # chance is 1 in 30
    assert set(enc) == set(MODALITIES) and win["heart"].shape[2] == 15 * BODY_FS


def test_run_with_the_term_never_shows_it_the_videos_of_the_test_participants(monkeypatch):
    trials, sessions = table(10, True)
    seen = []
    real = pretrain.train_isc
    monkeypatch.setattr(pretrain, "train_isc", lambda data, win, pairs, epochs, rng: (
        seen.append({i for people in pairs.values() for r in people for i in r}), real(data, win, pairs, epochs, rng))[1])
    keep = {}
    res = pretrain.run(trials, sessions, [], summaries=("dhr", "eda", "s3"), epochs=2, n_boot=50,
                       names=("fusion_pre",), keep=keep, isc=True)
    assert set(res["models"]) == {"fusion_pre"} and set(keep) == {"y", "who", "fusion_pre"} and len(seen) == 5
    who = trials.participant_id.to_numpy()
    for rows in seen:
        assert len({who[i] for i in rows}) == 8                           # two of the ten are the test group
    assert set().union(*({who[i] for i in rows} for rows in seen)) == set(who)


def test_compare_names_the_two_sets_and_applies_the_rule():
    res = compare(runs(4.0), runs(1.5), n_boot=300)
    assert res["with"]["ensemble"] > res["without"]["ensemble"] and res["with_minus_without"]["ci"][0] > 0
    assert res["rule"]["deliver_the_term"] is True
    same = runs(2.0)
    assert compare(same, same, n_boot=100)["rule"]["deliver_the_term"] is False
