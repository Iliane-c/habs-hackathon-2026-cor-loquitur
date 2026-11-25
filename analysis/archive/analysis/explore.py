"""Choose the EEG setting on the exploration sessions, blind to the emotion ratings.

Usage: python analysis/archive/analysis/explore.py --sessions out/exploration/sessions --out out/exploration/report.csv
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BLIND = {"arousal", "valence"}   # must never be loaded: settings are chosen without the ratings
# Whitelist of the columns read from the session tables, so no rating column can slip in.
PREFIXES = ("exp_", "off_", "emg_", "hr_", "n_rr_", "n_el_", "keep", "gap_")
NAMES = {"reason", "participant_id", "day", "cohort", "marker", "video", "onset", "order"}
MIN_TRIALS = 10                  # complete trials a session (or participant) needs to count
TIE = 0.02                       # reliabilities this close to the best go to setting 0


def wanted(column: str) -> bool:
    """True for a whitelisted column."""
    return column in NAMES or column.startswith(PREFIXES)


def load_sessions(folder: Path) -> tuple[pd.DataFrame, list[dict]]:
    """All session tables (whitelisted columns only) and their json summaries."""
    files = sorted(Path(folder).glob("*.csv.gz"))
    if not files:
        raise SystemExit(f"No session files in {folder}")
    frame = pd.concat([pd.read_csv(f, usecols=wanted, na_values=["TESTSUBJECT"]) for f in files],
                      ignore_index=True)
    assert not BLIND & set(frame.columns), "ratings must not be loaded"
    jsons = [json.loads(f.with_name(f.name.removesuffix(".csv.gz") + ".json").read_text(encoding="utf-8"))
             for f in files]
    return frame, jsons


def per_participant(kept: pd.DataFrame, a: str, b: str, method: str) -> tuple[float, int]:
    """Median over participants (>= MIN_TRIALS kept trials) of the correlation of columns a and b."""
    vals = []
    for _, g in kept.groupby("participant_id"):
        g = g[[a, b]].dropna()
        if len(g) >= MIN_TRIALS:
            vals.append(g[a].corr(g[b], method=method))
    vals = [v for v in vals if np.isfinite(v)]
    return (float(np.median(vals)) if vals else float("nan")), len(vals)


def _residual(y: np.ndarray, covariates: np.ndarray) -> np.ndarray:
    """Residual of y after least squares on an intercept and the covariate columns."""
    design = np.column_stack([np.ones(len(y)), covariates])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    return y - design @ beta


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    """Pearson correlation; NaN when either input is constant."""
    return float(np.corrcoef(x, y)[0, 1]) if np.std(x) > 0 and np.std(y) > 0 else float("nan")


def split_half(kept: pd.DataFrame, kind: str, i: int, region: str) -> dict[str, tuple[float, int]]:
    """Split-half reliability of one measure, "raw" and "residualised": (median, n participants).

    Per session (participant and day, >= MIN_TRIALS complete trials): Pearson correlation of
    the first-half and second-half values. For "residualised", each half is first regressed
    on the same half's emg_all (emg_all_video when that column is absent) and on the trial
    order. Session correlations are averaged per participant; the median over participants
    is returned.
    """
    a, b = f"{kind}_{i}_{region}_first_half", f"{kind}_{i}_{region}_second_half"
    emg = [c if c in kept.columns else "emg_all_video" for c in ("emg_all_first_half", "emg_all_second_half")]
    per: dict[str, dict[str, list[float]]] = {"raw": {}, "residualised": {}}
    for (pid, _), g in kept.groupby(["participant_id", "day"]):
        g = g[[a, b, *dict.fromkeys(emg), "order"]].dropna()
        if len(g) < MIN_TRIALS:
            continue
        x, y = g[a].to_numpy(float), g[b].to_numpy(float)
        rx = _residual(x, g[[emg[0], "order"]].to_numpy(float))
        ry = _residual(y, g[[emg[1], "order"]].to_numpy(float))
        for variant, r in (("raw", _pearson(x, y)), ("residualised", _pearson(rx, ry))):
            if np.isfinite(r):
                per[variant].setdefault(pid, []).append(r)
    out = {}
    for variant, by_pid in per.items():
        means = [np.mean(v) for v in by_pid.values()]
        out[variant] = (float(np.median(means)) if means else float("nan"), len(means))
    return out


def select(reliabilities: list[float]) -> int:
    """Index of the highest reliability; setting 0 if it lies within TIE of the best."""
    best = np.nanmax(reliabilities)
    return 0 if reliabilities[0] >= best - TIE else int(np.nanargmax(reliabilities))


def analyse(folder: Path) -> dict:
    """Compute every metric; returns the long table, the reliability table and the proposed setting.

    EEG metrics use the trials with keep_eeg. The selection uses the residualised exponent
    reliability of region "all".
    """
    frame, jsons = load_sessions(folder)
    keep_eeg = frame.keep_eeg.astype(bool)
    kept = frame[keep_eeg]
    settings = sorted({int(m.group(1)) for c in frame.columns if (m := re.match(r"exp_(\d+)_", c))})
    regions = sorted({m.group(1) for c in frame.columns if (m := re.match(r"exp_0_(\w+)_first_half", c))})
    rows = []
    for kind in ("exp", "off"):
        for i in settings:
            for r in regions:
                rel = split_half(kept, kind, i, r)
                rows.append((f"reliability_{kind}", i, r, *rel["residualised"]))
                rows.append((f"reliability_{kind}_raw", i, r, *rel["raw"]))
    for i in settings:
        v, n = per_participant(kept, "emg_all_video", f"exp_{i}_all_video", "spearman")
        rows.append(("emg_spearman", i, "all", v, n))
        rows.append(("nan_fraction_exp_all_video", i, "all", float(kept[f"exp_{i}_all_video"].isna().mean()),
                     len(kept)))
    reasons = frame.reason.fillna("").astype(str)
    for reason, n in reasons[reasons != ""].value_counts().items():
        rows.append((f"excluded_{reason}", "", "", int(n), int(n)))
    rows.append(("excluded_eeg_total", "", "", int((~keep_eeg).sum()), len(frame)))
    rows.append(("excluded_hr_total", "", "", int((~frame.keep_hr.astype(bool)).sum()), len(frame)))
    rows.append(("ecg_not_ok_fraction", "", "", float(np.mean([not j["ecg_ok"] for j in jsons])), len(jsons)))
    leaks = pd.DataFrame([j["leak"] for j in jsons], dtype=float)
    med = leaks.median().sort_values()
    for e, v in med.items():
        rows.append(("leak_median_electrode", "", e, float(v), int(leaks[e].notna().sum())))
    table = pd.DataFrame(rows, columns=["metric", "setting", "region", "value", "n"])
    rel = table[table.metric == "reliability_exp"]
    rel_all = [rel[(rel.setting == i) & (rel.region == "all")].value.iloc[0] for i in settings]
    return {"frame": frame, "table": table, "reliability": rel, "proposed": settings[select(rel_all)],
            "lowest_leak": med.head(20)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sessions", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    res = analyse(args.sessions)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    res["table"].to_csv(args.out, index=False)
    t = res["table"]
    sys.stdout.reconfigure(encoding="utf-8")
    for metric, title in (("reliability_exp", "exponent, residualised on EMG and order (selection)"),
                          ("reliability_exp_raw", "exponent, raw"),
                          ("reliability_off", "offset, residualised"), ("reliability_off_raw", "offset, raw")):
        print(f"Split-half reliability (per session, mean per participant, median), {title}:")
        print(t[t.metric == metric].pivot(index="setting", columns="region", values="value").round(3), "\n")
    print("Fraction of NaN in exp_<i>_all_video (trials with keep_eeg):")
    print(t[t.metric == "nan_fraction_exp_all_video"][["setting", "value", "n"]].round(3).to_string(index=False))
    print("\nWithin-person Spearman, emg_all_video vs exp_i_all_video:")
    print(t[t.metric == "emg_spearman"][["setting", "value", "n"]].round(3).to_string(index=False))
    print("\nExclusions:")
    print(t[t.metric.str.startswith("excluded")][["metric", "value", "n"]].to_string(index=False))
    print("\nSessions with ecg_ok False:", t[t.metric == "ecg_not_ok_fraction"].iloc[0].value.round(3))
    print("\n20 electrodes with the lowest median leak:")
    print(res["lowest_leak"].round(3).to_string())
    print(f"\nProposed setting: {res['proposed']}")


if __name__ == "__main__":
    main()
