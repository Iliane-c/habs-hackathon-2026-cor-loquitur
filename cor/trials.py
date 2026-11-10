"""Per-session trial table: one row per emotion video, timed relative to the video segment."""
import numpy as np
import pandas as pd

COLUMNS = ["participant_id", "day", "cohort", "marker", "video", "onset", "order", "gap_prev",
           "gap_next", "arousal", "valence", "keep_eeg", "keep_hr", "reason"]
MIN_ONSET_S = 5.0   # room for the -5..0 s baseline
EEG_TAIL_S = 10.0   # the EEG windows end with the video, 10 s after its onset
HR_TAIL_S = 20.0    # the late cardiac window ends 20 s after video onset


def trial_table(metadata: dict, labels: pd.DataFrame) -> pd.DataFrame:
    """Trials of one session, with ratings joined on (participant, day, start marker).

    `keep_eeg`: the baseline and the video (-5..10 s) fit in the segment, else reason "edge_eeg".
    `keep_hr`: the baseline and the late window (-5..20 s) fit, else reason "edge_hr".
    `reason` joins every failing condition with ";" ("" when both hold).
    `gap_prev`/`gap_next`: seconds to the previous/next video onset in the segment (NaN at the ends).
    Trials without a rating stay, with NaN ratings.
    """
    export = metadata["dataset_export"]
    pid, day = export["participant_id"], int(export["day"].removeprefix("day"))
    seg = export["segments"]["emotion-video"]
    origin, duration = seg["metadata_time_origin_s"], seg["duration_s"]

    events = [e for e in metadata["events"]
              if e["trial_type"] == "emotion_video" and 0 <= e["onset_s"] - origin < duration]
    events.sort(key=lambda e: e["onset_s"])

    own = labels[(labels.participant_id == pid) & (labels.day == day)].set_index("start_marker")
    session_cohort = own.cohort.iloc[0] if len(own) else np.nan
    onsets = [e["onset_s"] - origin for e in events]
    rows = []
    for order, (e, onset) in enumerate(zip(events, onsets)):
        lab = own.loc[e["marker_id"]] if e["marker_id"] in own.index else None
        keep_eeg = onset >= MIN_ONSET_S and onset + EEG_TAIL_S <= duration
        keep_hr = onset >= MIN_ONSET_S and onset + HR_TAIL_S <= duration
        reason = ";".join(r for r, ok in (("edge_eeg", keep_eeg), ("edge_hr", keep_hr)) if not ok)
        rows.append({"participant_id": pid, "day": day,
                     "cohort": session_cohort if lab is None else lab.cohort,
                     "marker": e["marker_id"], "video": e["media_file"], "onset": onset, "order": order,
                     "gap_prev": onset - onsets[order - 1] if order > 0 else np.nan,
                     "gap_next": onsets[order + 1] - onset if order + 1 < len(onsets) else np.nan,
                     "arousal": np.nan if lab is None else lab.rating_arousal,
                     "valence": np.nan if lab is None else lab.rating_valence,
                     "keep_eeg": keep_eeg, "keep_hr": keep_hr, "reason": reason})
    return pd.DataFrame(rows, columns=COLUMNS)
