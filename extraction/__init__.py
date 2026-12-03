"""Reading the HABS recordings into per-trial tables, for the analyses and for the delivered model.

  bdf_loader.py  the organisers' BDF loader (starter kit, unchanged)
  signals.py     loads one BDF session (EEG at 250 Hz, in uV), finds its heartbeats, where its recordings
                 are, and its trial table (one row per emotion video, timed within its segment)
  eeg.py         the EEG 1/f exponent and offset, a muscle proxy, region means; removes the heart's
                 electrical field from the EEG (heartbeat-locked template)
  peripheral.py  breathing, skin conductance and pupil per trial
  extract.py     one session: its trial rows, a session summary and the beat times; the measures added
                 after the confirmatory run (per-trial oscillations, continuous series); the commands
                 `batch` (many sessions, downloaded, extracted and deleted in batches) and `split` (the
                 frozen exploration / confirmation split, analysis/config/split_v1.json)
The HEP (hep.py), the SDG series (sdg.py) and the per-electrode power (.chan.npz), which no kept analysis
reads, are at the git tag archive-2026-11-29-extraction.
"""
