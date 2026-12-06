"""Synthetic clips and tables shared by the stimulus tests."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))     # repository root

from tests.stimulus.synth import flat, moving_bar, write_clip  # noqa: E402


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    """A tiny dataset: 6 clips, labels for 2 groups of raters, a split file and one metadata file."""
    data = tmp_path / "data"
    clips = {"dark.avi": flat(30), "bright.avi": flat(220), "mid.avi": flat(120),
             "bar.avi": moving_bar, "grey.avi": flat(90), "light.avi": flat(180)}
    for name, fn in clips.items():
        write_clip(data / "videos" / "clips" / name, fn)
    pd.DataFrame({"video": list(clips), "path": [f"clips/{n}" for n in clips],
                  "video_theme": ["calm", "party", "calm", "sport", "calm", "party"],
                  "duration_s": 3.0}).to_csv(data / "videos" / "videos.csv", index=False)

    rng = np.random.default_rng(0)
    arousal_of = {"dark.avi": 2, "bright.avi": 8, "mid.avi": 5, "bar.avi": 7, "grey.avi": 4, "light.avi": 6}
    emotions = ["joy", "fear", "neutral"]
    rows = []
    for p in range(20):
        pid = f"P{p:03d}"
        bias = rng.normal(0, 1)
        for marker, clip in enumerate(clips):
            expected = emotions[marker % 3]
            felt = expected if rng.random() < 0.7 else emotions[(marker + 1) % 3]
            rows.append({"participant_id": pid, "day": 1, "start_marker": marker, "video": clip,
                         "video_theme": "calm", "rating_arousal": arousal_of[clip] + bias + rng.normal(0, 0.5),
                         "rating_valence": 5.0, "expected_emotion_label": expected.capitalize(),
                         "expected_emotion_source": "personalised", "self_reported_emotion_1": felt,
                         "self_reported_emotion_2": np.nan, "self_reported_emotion_3": np.nan})
    rows.append({**rows[0], "participant_id": "P999", "rating_arousal": "TESTSUBJECT"})   # held out
    pd.DataFrame(rows).to_csv(data / "labels_train.csv", index=False)

    split = {"exploration": [f"P{p:03d}" for p in range(10)], "confirmation": [f"P{p:03d}" for p in range(10, 20)]}
    (tmp_path / "split.json").write_text(json.dumps(split))

    meta_dir = data / "PREPROCESSED" / "P000"
    meta_dir.mkdir(parents=True)
    events = [{"trial_type": "emotion_video", "onset_s": 10.0 * i, "marker_id": i, "media_file": name}
              for i, name in enumerate(clips)] + [{"trial_type": "rating", "onset_s": 10.0 * i + 2.5}
                                                   for i in range(len(clips))]
    (meta_dir / "P000_day-1_metadata.json").write_text(json.dumps({"events": events}))
    return data
