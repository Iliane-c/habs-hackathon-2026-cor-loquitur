# `stimulus`: the clip's part and the person's part of a rating

Each arousal rating is split into the **clip's part**, what the clip makes everyone feel (its mean among
other raters, each centred on their own mean), and the **person's part**, the rating minus it
(`targets.clip_part`, used everywhere in the project). `personal.py` (Q3) then asks which signals follow
which part, with a rule written on 18 November 2026 before the run.

| Question | Answer |
|---|---|
| Q3 · Do signals follow the clip or the person? | skin and breathing follow the clip; no signal follows the person |

So a decoder of these signals mostly recognises what a clip does to everyone. Q3 is rerun with
`python analysis/reproduce/two_parts.py` (figure `two_parts.png`), settings in `analysis/config/stimulus_v1.json`.

The questions on what in a clip sets its arousal (its meaning, image and sound: Q1, Q1b, Q1c, Q3c) are at
the git tag `archive-2026-12-01-stimulus`.
