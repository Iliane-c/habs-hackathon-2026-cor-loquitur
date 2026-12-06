"""stimulus: what in a clip sets its arousal, and which signals follow the clip or the person.

A self-contained module of the Cor Loquitur project (track 8). It reads the dataset tables and the
stimulus clips, never a recording, and writes per-clip and per-trial tables keyed like the rest of
the repository (video; participant_id, day, start_marker), so they can be joined later with the
team's per-trial measures. See stimulus/README.md.
"""
__version__ = "0.1.0"
