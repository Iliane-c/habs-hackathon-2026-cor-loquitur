"""Guided tour of the dataset tables: what is in them, how many of what, and how ratings are spread.

Reads only the tables (labels_train.csv, participants_train.csv, markers.csv, videos/videos.csv),
never a recording. Prints aggregate counts and distributions only, no individual row.

    python analysis/archive/analysis/data_overview.py --data data
"""
import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]


def section(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def describe_columns(df: pd.DataFrame) -> None:
    """Type, share of missing values and number of distinct values of every column."""
    info = pd.DataFrame({"dtype": df.dtypes.astype(str),
                         "missing_%": (df.isna().mean() * 100).round(1),
                         "distinct": df.nunique()})
    print(info.to_string())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    a = ap.parse_args()
    pd.set_option("display.width", 200, "display.max_rows", 200, "display.max_columns", 50)

    labels = pd.read_csv(a.data / "labels_train.csv", na_values=["TESTSUBJECT"])
    parts = pd.read_csv(a.data / "participants_train.csv", na_values=["TESTSUBJECT"])
    markers = pd.read_csv(a.data / "markers.csv")
    videos_file = a.data / "videos" / "videos.csv"
    videos = pd.read_csv(videos_file) if videos_file.exists() else None

    section("1. labels_train.csv: one row per video trial")
    print(f"{len(labels)} rows")
    describe_columns(labels)

    section("2. Participants, days and cohorts")
    print(f"participants in the table: {labels.participant_id.nunique()}")
    held_out = labels.groupby("participant_id").rating_arousal.apply(lambda s: s.isna().all())
    print(f"held out (no rating at all, TESTSUBJECT): {int(held_out.sum())}")
    print(f"participants with ratings: {int((~held_out).sum())}")
    if "cohort" in labels:
        print("\nparticipants per cohort:")
        print(labels.groupby("cohort").participant_id.nunique().to_string())
    if "day" in labels:
        days = labels.groupby("participant_id").day.nunique()
        print("\nnumber of recording days per participant:")
        print(days.value_counts().sort_index().to_string())
    trials = labels.groupby(["participant_id", "day"]).size()
    print(f"\ntrials per session: median {trials.median():.0f}, min {trials.min()}, max {trials.max()}")

    section("3. Ratings (participants with ratings only)")
    rated = labels.dropna(subset=["rating_arousal"])
    for col in [c for c in rated.columns if c.startswith("rating_")]:
        s = pd.to_numeric(rated[col], errors="coerce")
        print(f"{col:22s} mean {s.mean():5.2f}  sd {s.std():4.2f}  "
              f"min {s.min():4.1f}  max {s.max():4.1f}  missing {s.isna().mean():.1%}")
    print("\narousal ratings, rounded, share of trials:")
    print((rated.rating_arousal.round().value_counts(normalize=True).sort_index() * 100).round(1).to_string())
    r = rated[["rating_arousal", "rating_valence"]].apply(pd.to_numeric, errors="coerce").corr().iloc[0, 1]
    print(f"\ncorrelation arousal-valence across all trials: {r:.2f}")
    if "final_emotion_label" in rated:
        print("\nfinal_emotion_label (derived from several sources, not the raw self-report):")
        print(rated.final_emotion_label.value_counts().to_string())

    section("4. Videos and themes")
    print(f"distinct videos in the trials: {labels.video.nunique()}")
    per_video = labels.groupby("video").participant_id.nunique()
    print(f"viewers per video: median {per_video.median():.0f}, min {per_video.min()}, max {per_video.max()}")
    if "video_theme" in labels:
        theme = (rated.assign(a=pd.to_numeric(rated.rating_arousal, errors="coerce"),
                              v=pd.to_numeric(rated.rating_valence, errors="coerce"))
                 .groupby("video_theme").agg(trials=("a", "size"), arousal=("a", "mean"), valence=("v", "mean")))
        print("\nmean ratings per theme:")
        print(theme.sort_values("arousal", ascending=False).round(2).to_string())
    if videos is not None:
        print(f"\nvideos/videos.csv: {len(videos)} clips")
        describe_columns(videos)
        for col in [c for c in videos.columns if "duration" in c.lower()]:
            print(f"\n{col}: {videos[col].describe().round(2).to_dict()}")

    section("5. Where does arousal vary? (share of variance, rated trials)")
    d = rated.assign(a=pd.to_numeric(rated.rating_arousal, errors="coerce")).dropna(subset=["a"])
    total = d.a.var()
    between_person = d.groupby("participant_id").a.transform("mean").var()
    between_video = d.groupby("video").a.transform("mean").var()
    print(f"variance explained by the person alone: {between_person / total:.1%}")
    print(f"variance explained by the video alone:  {between_video / total:.1%}")
    print("(simple one-way shares, not additive; the team's mixed model gives 8.7 % person, 31.6 % video)")

    section("6. participants_train.csv and markers.csv")
    print(f"participants_train.csv: {len(parts)} rows")
    describe_columns(parts)
    print(f"\nmarkers.csv: {len(markers)} rows")
    describe_columns(markers)


if __name__ == "__main__":
    main()
