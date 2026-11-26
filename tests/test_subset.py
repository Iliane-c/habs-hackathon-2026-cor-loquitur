"""Cleaning subset: reproducible, inside confirmation, proportional to cohort size."""
import json
from collections import Counter

import pytest

from extraction.subset import clean_subset, main


@pytest.fixture
def split():
    ids = [f"P{i:03d}" for i in range(1, 201)]
    return {"exploration": ids[:40], "confirmation": ids[40:], "sessions": {p: [1] for p in ids}}


@pytest.fixture
def cohort_of(split):
    # cohorts of 80, 50, 30 participants in confirmation (shuffled by id modulo)
    return {p: (1 if i < 80 else 2 if i < 130 else 3) for i, p in enumerate(split["confirmation"])}


def test_clean_subset_is_reproducible_and_inside_confirmation(split):
    a, b = clean_subset(split), clean_subset(split)
    assert a == b and len(a) == 30 and set(a) <= set(split["confirmation"])


def test_clean_subset_is_stratified_by_cohort(split, cohort_of):
    chosen = clean_subset(split, cohort_of=cohort_of)
    counts = Counter(cohort_of[p] for p in chosen)
    assert len(chosen) == 30 and counts == {1: 15, 2: 9, 3: 6}   # 30 * 80/160, 50/160, 30/160 rounded
    assert chosen == clean_subset(split, cohort_of=cohort_of) != clean_subset(split, seed=2, cohort_of=cohort_of)


def test_main_writes_the_subset_file(tmp_path, split):
    f, out = tmp_path / "split.json", tmp_path / "sub" / "clean_subset.json"
    f.write_text(json.dumps(split))
    lab = tmp_path / "labels.csv"
    lab.write_text("cohort,participant_id\n" + "\n".join(f"1,{p}" for p in split["confirmation"]))
    main(["--split", str(f), "--out", str(out), "--labels", str(lab)])
    data = json.loads(out.read_text())
    assert data["seed"] == 1 and data["n"] == 30 and data["stratified"] is True
    assert data["participants"] == clean_subset(split, cohort_of={p: 1 for p in split["confirmation"]})


def test_main_refuses_missing_labels(tmp_path, split):
    f = tmp_path / "split.json"
    f.write_text(json.dumps(split))
    with pytest.raises(SystemExit, match="labels"):
        main(["--split", str(f), "--out", str(tmp_path / "o.json"), "--labels", str(tmp_path / "none.csv")])
    assert not (tmp_path / "o.json").exists()


def test_nan_cohorts_form_one_unknown_stratum(split):
    nan = float("nan")
    cohort_of = {p: (1 if i < 100 else nan) for i, p in enumerate(split["confirmation"])}   # 100 vs 60 NaN
    chosen = clean_subset(split, cohort_of=cohort_of)
    assert sum(cohort_of[p] == 1 for p in chosen) == 19 and len(chosen) == 30   # 30*100/160 = 18.75 -> 19; 11 unknown
