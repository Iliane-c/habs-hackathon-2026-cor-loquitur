"""Expected versus felt emotion, trial by trial.

Each participant's clips were chosen to elicit a given emotion (`expected_emotion_label`). After a
clip the participant reported up to three emotions (`self_reported_emotion_1..3`). A trial is
congruent when the first reported emotion is the expected one (`congruent_first`), or when any of
the reported emotions is (`congruent_any`).

Congruence is compared with what chance would give for the same person: the felt emotions are
shuffled within each participant, which keeps how often each person reports each emotion and how
often each emotion is expected for them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

KEYS = ["participant_id", "day", "start_marker", "video"]
REPORTS = ["self_reported_emotion_1", "self_reported_emotion_2", "self_reported_emotion_3"]


def _norm(s: pd.Series) -> pd.Series:
    return s.astype("string").str.strip().str.lower()


def congruence_table(labels: pd.DataFrame, source: str | None = None) -> pd.DataFrame:
    """One row per trial with an expected emotion and a first reported emotion."""
    d = labels[labels.expected_emotion_label.notna() & labels.self_reported_emotion_1.notna()].copy()
    if source is not None:
        d = d[d.expected_emotion_source == source]
    expected = _norm(d.expected_emotion_label)
    reports = [_norm(d[c]) if c in d else pd.Series(pd.NA, index=d.index, dtype="string") for c in REPORTS]
    out = d[[c for c in KEYS + ["video_theme", "expected_emotion_source", "rating_arousal", "rating_valence"]
             if c in d]].copy()
    out["expected"] = expected
    out["felt_first"] = reports[0]
    out["n_reported"] = sum(r.notna().astype(int) for r in reports)
    out["congruent_first"] = (reports[0] == expected).fillna(False).astype(bool)
    out["congruent_any"] = pd.concat([(r == expected).fillna(False) for r in reports], axis=1).any(axis=1)
    return out.reset_index(drop=True)


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """95 % Wilson interval of a proportion k/n."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(centre - half), float(centre + half)


def chance_rate(table: pd.DataFrame, n_perm: int = 200, seed: int = 0) -> dict:
    """Congruence expected by chance: felt_first shuffled within each participant."""
    rng = np.random.default_rng(seed)
    groups = list(table.groupby("participant_id").indices.values())      # positional indices
    felt, expected = table.felt_first.to_numpy(dtype=object), table.expected.to_numpy(dtype=object)
    rates = np.empty(n_perm)
    for i in range(n_perm):
        shuffled = felt.copy()
        for idx in groups:
            shuffled[idx] = felt[rng.permutation(idx)]
        rates[i] = np.mean(shuffled == expected)
    observed = float(table.congruent_first.mean())
    return {"observed": observed, "chance_mean": float(rates.mean()),
            "chance_95": [float(np.quantile(rates, 0.025)), float(np.quantile(rates, 0.975))],
            "p": float((1 + np.sum(rates >= observed)) / (n_perm + 1)), "n_perm": n_perm}


def summarise(table: pd.DataFrame, by: str) -> pd.DataFrame:
    """Congruence rate per group (theme, expected emotion...), with its Wilson interval."""
    rows = []
    for key, g in table.groupby(by):
        k, n = int(g.congruent_first.sum()), len(g)
        lo, hi = wilson(k, n)
        rows.append({by: key, "n_trials": n, "n_participants": g.participant_id.nunique(),
                     "congruent_first": k / n, "ci_low": lo, "ci_high": hi,
                     "congruent_any": float(g.congruent_any.mean())})
    return pd.DataFrame(rows).sort_values("congruent_first", ascending=False).reset_index(drop=True)
