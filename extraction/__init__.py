"""Reading the HABS recordings into per-trial tables, for the analyses and for the delivered model.

  signals.py     loads one BDF session (EEG at 250 Hz, in uV) and finds its heartbeats
  locate.py      finds where the recordings of a session are (PREPROCESSED, CURATED or elsewhere)
  trials.py      the trial table: one row per emotion video, timed within its segment
  aperiodic.py   the EEG 1/f exponent and offset, a muscle proxy, region means
  clean.py       removes the heart's electrical field from the EEG (heartbeat-locked template)
  peripheral.py  breathing, skin conductance and pupil per trial
  extract.py     one session: its trial rows, a session summary and the beat times
  batch.py       many sessions: downloads, extracts and deletes them in batches
  split.py       the frozen exploration / confirmation split (analysis/config/split_v1.json)
  subset.py      the reproducible subset for cardiac cleaning (analysis/config/clean_subset_v1.json)
  extra.py, series.py
                 measures added after the confirmatory run: per-trial oscillations, continuous series
The HEP (hep.py), the SDG series (sdg.py) and the per-electrode power (.chan.npz), which no kept analysis
reads, are at the git tag archive-2026-11-29-extraction.
"""
