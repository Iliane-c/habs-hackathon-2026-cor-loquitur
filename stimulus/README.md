# `stimulus`: what in a clip sets its arousal

Each arousal rating is split into the **clip's part** (what the clip makes everyone feel) and the
**person's part** (their own deviation). This module asks what in a clip sets the first (Q1) and which
signals follow which part (Q3). It reads the dataset tables and the clips, never a recording. Every
analysis is exploratory, run once, with its rule written before the run; correlations are with the clip
means of the confirmation raters, who never served to fit anything.

## Results

| Question | Main number | Verdict |
|---|---|---|
| Q1 · Does content predict a clip's arousal, for themes never seen? | *r* = **0.66** [0.60 ; 0.71] | supported |
| Q1 · Meaning or physical image? | CLIP 0.64, low-level 0.28 | meaning |
| Q1b · Does sound add to image and meaning? | +0.015 [+0.006 ; +0.025] | supported, small |
| Q1c · Does a vision-language model know, with no training? | *r* = **0.78** [0.72 ; 0.82] | supported |
| Human ceiling · raters against raters | *r* = 0.945 | — |
| Q3 · Do signals follow the clip or the person? | skin and breathing follow the clip; no signal follows the person | the body reads the clip |
| Q3c · Is it the clip's light, motion or sound? | clip effects unchanged with 7 physical covariates (ratios 0.95–1.13) | the body follows what the clip means |

What arouses is what a scene **means**, far more than its light, motion or sound. So a decoder that
recognises the clip scores well without reading emotion: report a content-only baseline beside any
physiological decoder, and hold out whole themes, not only clips.

## Run

From the repository root; outputs go to `out/stimulus/` (git-ignored). `embed` needs `torch` and
`transformers`; `audio` needs `ffmpeg`.

```bash
python -m stimulus features                                       # light, colour, motion, cuts
python -m stimulus embed                                          # CLIP embedding of each clip
python -m stimulus predict && python -m stimulus plot             # Q1
python -m stimulus audio --config analysis/config/stimulus_v2.json
python -m stimulus probe --config analysis/config/stimulus_v2.json
python -m stimulus q1bc  --config analysis/config/stimulus_v2.json   # Q1b, Q1c
python -m stimulus personal --sessions out/confirmation             # Q3
python -m stimulus personal --sessions out/confirmation --lowlevel  # Q3c
```

`targets.clip_part` is the one function that splits ratings everywhere in the project (also
`python analysis/readout.py components` and figure `two_parts.png`).

## Limitations

- Clips are summarised by sampled frames and seven sound features; speech and music are not described.
- Q1c rests on one set of six descriptions fixed before the run.
- Viewers chose their clips through the personalisation; clip means describe these viewers.
- CLIP's biases carry into the semantic features.

The detailed rules, the step-by-step guide, the intended-emotion question (Q4a) and the clip audit are
at the git tag `archive-2026-12-01`.

## References

Radford et al. (2021), CLIP, ICML. Hasler & Süsstrunk (2003), colourfulness, *Proc. SPIE* 5007.
Armstrong & Cutting (2023), *Psychol. Aesthet. Creat. Arts* 17(5). Detenber et al. (1998),
*J. Broadcast. Electron. Media* 42(1).
