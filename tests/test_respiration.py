"""Tests of analysis/measures/respiration.py (respiration as a confound of H1 and H3) on simulated trials only."""
import sys

import numpy as np
import pandas as pd
import pytest

from conftest import ROOT

sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
from respiration import RESP, add_respiration, load_peripheral, resp_arousal, with_without  # noqa: E402
from test_confirm import simulate_trials, write_session  # noqa: E402


def periph_table(n, rate_pre=15.0, rate_video=16.0, amp_pre=100.0, amp_video=110.0, insp=0.45):
    return pd.DataFrame({"marker": np.arange(n) + 100, "resp_rate_pre": rate_pre, "resp_rate_video": rate_video,
                         "resp_amp_pre": amp_pre, "resp_amp_video": amp_video, "resp_insp_video": insp})


def write_periph(folder, p, stem):
    p.to_csv(folder / f"{stem}.periph.csv.gz", index=False, compression="gzip")


def session_trials(n=4, pid="P000"):
    t = simulate_trials(1, n, seed=3)
    return t.assign(participant_id=pid, session=f"{pid}_day-1", marker=np.arange(n) + 100)


def test_load_peripheral_reads_only_peripheral_tables(tmp_path):
    t = session_trials()
    write_session(tmp_path, t, "P000")
    write_periph(tmp_path, periph_table(4), "P000_day-1")
    p = load_peripheral(tmp_path)
    assert len(p) == 4 and set(p.session) == {"P000_day-1"} and list(p.trial_ix) == [0, 1, 2, 3]


def test_add_respiration_derives_measures_and_counts_exclusions():
    t = session_trials()
    p = periph_table(4).assign(session="P000_day-1", trial_ix=range(4))
    p.loc[1, "resp_rate_video"] = 55.0          # implausible
    p.loc[2, "resp_amp_pre"] = np.nan           # not measurable
    out, counts = add_respiration(t, p)
    assert out.d_resp_rate[0] == pytest.approx(1.0) and out.d_resp_amp[0] == pytest.approx(np.log(1.1))
    assert out.resp_insp_video[0] == pytest.approx(0.45)
    assert out.loc[1, list(RESP)].isna().all() and out.loc[2, list(RESP)].isna().all()
    assert counts == {"trials": 4, "no_peripheral_table": 0, "not_measurable": 1, "implausible_rate": 1,
                      "usable": 2}


def test_add_respiration_marks_sessions_without_peripheral_table():
    t = pd.concat([session_trials(), session_trials(pid="P001")], ignore_index=True)
    p = periph_table(4).assign(session="P000_day-1", trial_ix=range(4))
    out, counts = add_respiration(t, p)
    assert counts["no_peripheral_table"] == 4 and counts["usable"] == 4
    assert out[out.session == "P001_day-1"][list(RESP)].isna().all().all()


def test_add_respiration_refuses_misaligned_tables():
    t = session_trials()
    p = periph_table(4).assign(session="P000_day-1", trial_ix=range(4))
    p.loc[2, "marker"] = 999
    with pytest.raises(ValueError, match="marker"):
        add_respiration(t, p)
    with pytest.raises(ValueError, match="rows"):
        add_respiration(t, p.iloc[:3])


def confounded(seed=0, n_participants=40, trials=30, direct=0.0):
    """Breathing drives both the exponent and the heart-rate change; `direct` is a true EEG-heart slope."""
    t = simulate_trials(n_participants, trials, beta_arousal_w=0.0, seed=seed)
    rng = np.random.default_rng(seed + 7)
    breath = rng.normal(0, 1, len(t))
    t["d_resp_rate"], t["d_resp_amp"] = breath, rng.normal(0, 0.1, len(t))
    t["resp_insp_video"] = rng.normal(0.45, 0.03, len(t))
    dhr = 1.5 * breath + rng.normal(0, 2, len(t))
    t["hr_pre"] = t.hr_video - dhr
    t["exp_0_all_video"] = t.exp_0_all_video + 0.1 * breath + direct * dhr
    return t.assign(ecg_ok=True)


def test_with_without_shows_a_link_explained_by_breathing():
    r = with_without(confounded(seed=1), n_perm=20)
    h3 = r["h3"]
    assert h3["without"]["n_trials"] == h3["with"]["n_trials"] == 1200
    assert h3["without"]["p"] < 0.001                       # spurious link without respiration
    assert abs(h3["with"]["beta"]) < 0.01 and h3["change_pct"] > 60     # gone with respiration in the model
    assert r["cross_pair_null"]["change_pct"] > 60
    assert r["cross_pair_null"]["with"]["n_perm"] == 20
    assert set(r["h1"]) == {"without", "with", "change_pct"}


def test_with_without_keeps_a_direct_link():
    h3 = with_without(confounded(seed=1, direct=0.03), n_perm=20)["h3"]
    assert abs(h3["with"]["beta"] - 0.03) < 0.01 and h3["with"]["p"] < 0.001


def test_resp_arousal_recovers_planted_slope():
    t = simulate_trials(40, 30, seed=2)
    rng = np.random.default_rng(5)
    t["d_resp_rate"] = 0.2 * t.arousal_w + rng.normal(0, 1, len(t))
    t["d_resp_amp"], t["resp_insp_video"] = rng.normal(0, 0.1, len(t)), rng.normal(0.45, 0.03, len(t))
    r = resp_arousal(t)
    assert set(r) == set(RESP)
    lo, hi = r["d_resp_rate"]["ci"]["arousal_w"]
    assert lo < 0.2 < hi and r["d_resp_rate"]["p"]["arousal_w"] < 0.001
    assert r["d_resp_amp"]["p"]["arousal_w"] > 0.01
