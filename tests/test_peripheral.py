"""Peripheral signals: respiration, skin conductance and pupil per trial."""
import contextlib
import io
import json
import tracemalloc
import warnings

import numpy as np
import pandas as pd
import pyedflib
import pytest

from extraction.peripheral import peripheral_session, peripheral_trials, pupil_valid, read_peripheral
from conftest import ROOT

DATA = ROOT / "data"
P319 = DATA / "PREPROCESSED" / "P319" / "P319_day-1_task-emotion-video_multimodal.bdf"
needs_pilot = pytest.mark.skipif(not P319.exists(), reason="pilot P319 not in data/")
FS = 1000.0
GAZE_FS = 200.0


def synthetic_sig(seconds=60.0, breaths_per_min=15.0, step_at=None, seed=0):
    """1 kHz respiration sine, GSR at 5 uS (optional +1 uS step), pupil at 4 mm on 200 Hz rows."""
    rng = np.random.default_rng(seed)
    n = int(seconds * FS)
    t = np.arange(n) / FS
    resp = np.sin(2 * np.pi * breaths_per_min / 60 * t)
    gsr = np.full(n, 5.0)
    if step_at is not None:
        gsr[t >= step_at] += 1.0
    rows = np.arange(0, n, int(FS / GAZE_FS))
    pupil = np.full(n, np.nan)
    pupil[rows] = 4.0 + 0.01 * rng.standard_normal(rows.size)
    return {"fs": FS, "resp": resp, "gsr_uS": gsr, "pupil": pupil, "gaze_rows": rows, "gaze_fs": GAZE_FS,
            "n": n, "missing": []}


def one_trial(onset):
    return pd.DataFrame({"marker": [10100], "onset": [onset]})


def test_respiration_rate_amplitude_and_inspiration():
    out = peripheral_trials(synthetic_sig(), one_trial(20.0)).iloc[0]
    for w in ("pre", "video", "late"):
        assert out[f"resp_rate_{w}"] == pytest.approx(15, abs=0.5)    # 5 s pre too: interval midpoints
        assert out[f"resp_amp_{w}"] == pytest.approx(2, rel=0.1)
    # pre [15,20) starts at a trough and spans 1.25 cycles: rising 2 + 1 s of 5 s
    assert [out[f"resp_insp_{w}"] for w in ("pre", "video", "late")] == pytest.approx([0.6, 0.5, 0.5], abs=0.02)
    assert out["marker"] == 10100


def test_rate_from_interval_midpoints_in_window():
    for bpm in (8.0, 15.0, 36.0):           # 8/min: 7.5 s intervals, at least one midpoint in 10 s
        out = peripheral_trials(synthetic_sig(breaths_per_min=bpm), one_trial(30.0)).iloc[0]
        assert out["resp_rate_video"] == pytest.approx(bpm, rel=0.03)
    out = peripheral_trials(synthetic_sig(breaths_per_min=15.0), one_trial(30.0)).iloc[0]
    assert out["resp_rate_pre"] == pytest.approx(15, rel=0.03)


def test_apnea_noise_gives_no_breaths():
    sig = synthetic_sig()
    t = np.arange(sig["n"]) / FS
    apnea = (t >= 19.0) & (t < 31.0)
    sig["resp"][apnea] = 0.05 * np.random.default_rng(3).standard_normal(apnea.sum())
    out = peripheral_trials(sig, one_trial(20.0)).iloc[0]
    assert out["resp_rate_video"] < 8 and np.isnan(out["resp_amp_video"])    # one long interval spans the apnea
    assert out["resp_rate_late"] == pytest.approx(15, abs=1)


def test_gsr_step_gives_scr_and_tonic():
    out = peripheral_trials(synthetic_sig(step_at=22.0), one_trial(20.0)).iloc[0]
    assert out["eda_scr"] == pytest.approx(1.0, abs=0.05)
    assert out["eda_tonic_pre"] == pytest.approx(5.0, abs=0.01)
    assert out["eda_tonic_late"] == pytest.approx(6.0, abs=0.01)
    assert out["eda_ok"]


def test_flat_or_missing_gsr_is_not_ok():
    sig = synthetic_sig()
    assert not peripheral_trials(sig, one_trial(20.0)).iloc[0]["eda_ok"]   # constant 5 uS
    sig["gsr_uS"] = np.full(sig["n"], np.nan)
    assert not peripheral_trials(sig, one_trial(20.0)).iloc[0]["eda_ok"]


def test_blink_is_masked_and_widened():
    sig = synthetic_sig()
    rows = sig["gaze_rows"]
    t = rows / FS
    p = sig["pupil"][rows]
    blink = (t >= 23.0) & (t < 23.15)        # in range: caught by the speed criterion on its ramps
    p[blink] = np.interp(t[blink], [23.0, 23.025, 23.12, 23.145], [3.6, 2.0, 2.0, 3.6])
    p[(t >= 33.0) & (t < 33.1)] = np.nan     # lost samples, in the late window
    ok = pupil_valid(t, p)
    assert not ok[blink].any()
    assert not ok[(t > 22.91) & (t < 23.24)].any()          # a run of 4+ speed flags is widened
    assert ok[(t > 22.5) & (t < 22.85)].all() and ok[(t > 23.3) & (t < 32.8)].all()
    assert not ok[(t > 32.91) & (t < 33.19)].any()
    sig["pupil"][rows] = p
    out = peripheral_trials(sig, one_trial(20.0)).iloc[0]
    assert out["pupil_video"] == pytest.approx(4.0, abs=0.01)        # the dip does not pull the mean
    assert out["pupil_valid_video"] == pytest.approx(1 - 0.35 / 10, abs=0.01)
    assert out["pupil_valid_pre"] == pytest.approx(1.0)
    assert out["pupil_valid_late"] == pytest.approx(1 - 0.3 / 10, abs=0.01)
    assert out["pupil_dil"] == pytest.approx(0.0, abs=0.01)


def test_isolated_spike_is_masked_not_widened():
    t = np.arange(0, 10, 1 / GAZE_FS)
    p = 4.0 + 0.01 * np.random.default_rng(2).standard_normal(t.size)
    i = 1000
    p[i] = 4.6                               # one sample: flags itself and its two neighbours
    ok = pupil_valid(t, p)
    assert not ok[i - 1:i + 2].any()
    assert ok[i - 20:i - 1].all() and ok[i + 2:i + 21].all()


def test_constant_pupil_skips_speed_test():
    t = np.arange(0, 10, 1 / GAZE_FS)
    p = np.full(t.size, 4.0)
    p[500] = 4.01                            # MAD is 0: without a floor this tiny step would be flagged
    assert pupil_valid(t, p).all()


def test_valid_fraction_uses_expected_gaze_count():
    sig = synthetic_sig()
    rows = sig["gaze_rows"]
    sig["pupil"][rows[rows < 25000]] = np.nan                   # gaze starts at 25 s
    sig["gaze_rows"] = rows[rows >= 25000]
    out = peripheral_trials(sig, one_trial(20.0)).iloc[0]
    assert out["pupil_valid_pre"] == 0.0
    assert out["pupil_valid_video"] == pytest.approx(0.5, abs=0.01)           # 5 of 10 s covered


def test_out_of_range_pupil_is_masked():
    t = np.arange(0, 10, 1 / GAZE_FS)
    p = np.full(t.size, 4.0)
    p[(t >= 5) & (t < 5.5)] = 12.0
    assert not pupil_valid(t, p)[(t >= 5) & (t < 5.5)].any()


def test_windows_outside_recording_are_nan():
    sig = synthetic_sig(seconds=60.0, step_at=5.0)
    out = peripheral_trials(sig, pd.DataFrame({"marker": [1, 2], "onset": [3.0, 45.0]}))
    assert np.isnan(out.loc[0, "resp_rate_pre"]) and np.isnan(out.loc[0, "pupil_pre"])
    assert np.isnan(out.loc[0, "pupil_dil"])
    assert np.isfinite(out.loc[0, "resp_rate_video"]) and np.isfinite(out.loc[0, "eda_scr"])
    assert np.isnan(out.loc[1, "eda_tonic_late"]) and np.isnan(out.loc[1, "pupil_valid_late"])
    assert np.isfinite(out.loc[1, "eda_tonic_video"])
    assert list(out.marker) == [1, 2]


def write_bdf(path, with_gsr=True, seconds=30):
    """Small BDF+ (EEG, Resp, optional GSR at 1 kHz; two pupils at 200 Hz) and its record map."""
    rng = np.random.default_rng(1)
    chans = [("Fz", 1000, "uV"), ("Resp", 1000, "AU")] + ([("GSR", 1000, "uV")] if with_gsr else [])
    chans += [("pupildiameter_left", 200, "mm"), ("pupildiameter_right", 200, "mm")]
    headers, data = [], []
    for name, rate, unit in chans:
        x = rng.uniform(3, 5, seconds * rate) if unit == "mm" else rng.standard_normal(seconds * rate) * 100
        if name == "GSR":
            x = x * 10 + 1e5
        headers.append({"label": name, "dimension": unit, "sample_frequency": rate,
                        "physical_min": float(np.floor(x.min())) - 1, "physical_max": float(np.ceil(x.max())) + 1,
                        "digital_min": -8388608, "digital_max": 8388607, "transducer": "", "prefilter": ""})
        data.append(x)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Label of channel")      # truncated to 16 chars, as in real files
        with contextlib.closing(pyedflib.EdfWriter(str(path), len(chans), pyedflib.FILETYPE_BDFPLUS)) as w:
            w.setSignalHeaders(headers)
            w.writeSamples(data)

    def group(rtype, idx, names, rate, **extra):
        return {"channel_indices": idx, "correction": {"RecordType": rtype, "SamplingFrequency": rate,
                "Channels": [{"name": n} for n in names], **extra}}
    smap = {"eeg": group("EEG", [0], ["Fz"], 1000), "RESP": group("Respiration", [1], ["Resp"], 1000)}
    if with_gsr:
        smap["GSR"] = group("GSR", [2], ["GSR"], 1000)
    g = len(chans) - 2
    smap["Gaze"] = group("Oculometry", [g, g + 1], ["pupildiameter_left", "pupildiameter_right"], 200,
                         EffectiveSamplingFrequency=197.3, OnsetSeconds=0.25)
    rec = {"TotalSamples": seconds * 1000 - 500, "stream_map": {"0": smap}}
    path.with_suffix(".record_map").write_text(json.dumps(rec), encoding="utf-8")
    return path


def load_reference(bdf):
    """load_bdf's GSR and both-eye pupil mean, on its master timeline."""
    from extraction.signals import load_bdf
    with contextlib.redirect_stdout(io.StringIO()):
        _, df, ch = load_bdf(bdf)
    names = ch.set_index("map_name").bdf_label
    pupil = df[[names["pupildiameter_left"], names["pupildiameter_right"]]].mean(axis=1).to_numpy()  # skips NaN
    return df, names, pupil


def test_read_peripheral_matches_load_bdf_on_synthetic_file(tmp_path):
    bdf = write_bdf(tmp_path / "s.bdf")
    sig = read_peripheral(bdf)
    df, names, pupil = load_reference(bdf)
    assert sig["n"] == len(df) == 29500 and sig["fs"] == 1000.0 and sig["missing"] == []
    np.testing.assert_allclose(sig["resp"], df["Resp"], rtol=1e-6)
    np.testing.assert_allclose(sig["gsr_uS"], df["GSR"], rtol=1e-6)
    np.testing.assert_allclose(sig["pupil"], pupil, rtol=1e-6, equal_nan=True)
    assert np.isfinite(sig["pupil"][sig["gaze_rows"]]).all()


def test_missing_gsr_is_nan_and_listed(tmp_path):
    sig = read_peripheral(write_bdf(tmp_path / "s.bdf", with_gsr=False))
    assert sig["missing"] == ["gsr_uS"] and np.isnan(sig["gsr_uS"]).all() and len(sig["gsr_uS"]) == sig["n"]
    assert np.isfinite(sig["resp"]).all()


@needs_pilot
def test_pupil_alignment_matches_load_bdf_on_pilot():
    sig = read_peripheral(P319)
    df, names, pupil = load_reference(P319)
    assert sig["n"] == len(df) and sig["missing"] == []
    np.testing.assert_allclose(sig["pupil"], pupil, rtol=1e-6, equal_nan=True)
    np.testing.assert_allclose(sig["gsr_uS"], df[names["GSR"]], rtol=1e-6, equal_nan=True)
    np.testing.assert_allclose(sig["resp"], df[names["Resp"]], rtol=1e-6, equal_nan=True)


@needs_pilot
def test_peripheral_session_on_pilot():
    labels = pd.read_csv(DATA / "labels_train.csv", na_values=["TESTSUBJECT"])
    out = peripheral_session(DATA, "P319", 1, labels)
    assert len(out) == 35
    assert list(out.columns[:4]) == ["participant_id", "day", "marker", "onset"]
    print("\n" + out.describe().T[["count", "min", "50%", "max"]].to_string())
    assert out.resp_rate_video.dropna().between(6, 30).mean() > 0.9
    assert (out.eda_tonic_video.dropna() > 0).all()
    assert out.pupil_video.dropna().between(2, 8).all() and out.pupil_video.notna().sum() > 25


@needs_pilot
def test_read_peripheral_memory_on_largest_pilot():
    largest = max(DATA.glob("PREPROCESSED/P*/P*_task-emotion-video_multimodal.bdf"), key=lambda p: p.stat().st_size)
    tracemalloc.start()
    sig = read_peripheral(largest)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    print(f"\nread_peripheral peak on {largest.name} ({largest.stat().st_size / 1e6:.0f} MB, "
          f"{sig['n']} samples): {peak / 1e6:.0f} MB")
    assert peak < 1e9
