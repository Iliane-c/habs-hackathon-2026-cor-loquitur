# `stimulus` : what the clip carries, what the person expected, what they felt

*Track 8 of Cor Loquitur. Self-contained module: it reads the dataset tables and the stimulus clips,
never a recording, and writes tables keyed like the rest of the repository so they can be joined
later with the team's per-trial measures.*

## Why

The team's results point at the stimulus:

- the video explains **31.6 %** of the variance of arousal ratings, the person **8.7 %**
  (`docs/RESULTATS.md`, section 1);
- knowing **which** video was shown predicts a person's arousal far better than every brain and body
  signal together (balanced accuracy 0.70 against 0.53–0.56, `analysis/decode.py`), but only for
  videos already seen in training;
- at the level of videos, skin conductance and breathing rate follow arousal while the EEG exponent
  does not; within people it is the reverse (`analysis/levels.py`, `analysis/multimodal.py`).

Nobody yet knows **what in a clip** carries its emotional effect, nor what remains once the clip is
accounted for. The dataset also holds something rare: each participant's clips were **chosen from
their own theme–emotion associations**, and each trial records the emotion it was **expected** to
elicit (`expected_emotion_label`) next to the emotions the person **reported**.

## Questions and decision rules

Rules are written here before any run on the evaluation raters, and recorded in each output.
Every analysis on the confirmation participants comes after the team's single confirmatory run
(11/11) and is therefore **exploratory**; its tests go into `analysis/multiplicity.py`.

| | Question | Output | Decision rule |
|---|---|---|---|
| **A0** | How long was each clip on screen? The trial windows assume 10 s, the files last 7–490 s (median 15 s). | `audit.json`, `clip_presentation.csv` | Descriptive |
| **Q1** | Does the content of a clip predict how arousing it is, for **clips never seen in training** and **raters never used for training**? Physical features vs meaning (CLIP). | `stimulus_q1.json` | 95 % bootstrap interval of *r* above 0 **and** permutation *p* < 0.05; semantic vs low-level by paired bootstrap of Δ*r* |
| **Q4a** | How often does the felt emotion match the expected one, by emotion and theme, compared with chance for the same person? | `expectation.json` | Observed congruence above the 97.5th percentile of the within-person shuffle |

Questions that need the team's per-trial tables (Q2: clip content against brain and body on the
folds of `decode.py`; Q3: do signals read the personal part of the rating; Q4b–c: physiology of
incongruent trials; control of low-level confounds in `levels.py`) are the second phase, joined
through the keys below.

## Design choices, and why

- **Two leakages ruled out in Q1.** Clips: repeated K-fold over clips, so every prediction is for a
  clip absent from training. People: the model learns clip means from the exploration raters and is
  scored against clip means from the confirmation raters (`fit_subset`, `eval_subset`). The
  `mean_arousal` column of `videos.csv` is **not** used: it averages everybody.
- **A human benchmark.** The agreement between the two rater groups' clip means
  (`human_benchmark` in `stimulus_q1.json`) tells how far any model of the clip can go.
- **Person-centred clip means.** Viewers are pre-selected by their own associations, so each person's
  ratings are centred on their own mean before averaging, and a clip seen twice counts once.
- **Chance for congruence is personal.** Felt emotions are shuffled within each participant, which
  keeps how often each person reports each emotion; a raw 1/12 chance level would be wrong.
- **Simple, regularised models.** Ridge regression, regularisation chosen inside each training fold,
  standardisation inside the fold. With about 250 clips, more capacity would only add variance.

## Features

**Low-level** (`features.py`), the physical variables film research ties to viewers' tension and
physiological synchrony (Armstrong & Cutting 2023) and to the pupil's light reflex
(Pansara et al. 2025): mean luminance and its change over time, luminance in the first and last
seconds, RMS contrast, saturation, colourfulness (Hasler & Süsstrunk 2003), clutter (edge density),
motion energy, shot cuts per second.

**Semantic** (`semantic.py`): mean CLIP image embedding (Radford et al. 2021) of 8 frames spread
over the clip. Vision–language representations carry visual sentiment and affect information that
a linear read-out can use (study of CLIP for visual sentiment, arXiv 2310.12062; EMOIS, arXiv
2609.06870). Weights are downloaded by `transformers`, kept out of the repository, and cited.

## Data contract

All outputs go to `out/stimulus/` (git-ignored, deleted with the data at the end of the project).

| File | One row per | Join key |
|---|---|---|
| `clip_features.csv` | clip | `video` |
| `clip_embeddings.npz` | clip | `video` |
| `clip_presentation.csv` | clip | `video` |
| `clip_predictions.csv` | clip | `video` |
| `trial_expectation.csv` | trial | `participant_id`, `day`, `start_marker` (= `marker` in the session tables), `video` |

Each step also writes `<step>.manifest.json`: time, git version, full settings and their digest,
inputs.

## Run

All commands run from the repository root, in the project environment (`conda activate cor`).
Every step writes into `out/stimulus/` (git-ignored), with a `<step>.manifest.json` beside it.

Install the dependencies, once. `torch` and `transformers` are only needed by `embed`.

```bash
pip install opencv-python scikit-learn matplotlib
```

Measure how long each clip was on screen. Needs at least one `PREPROCESSED/*/*_metadata.json` under `data/`.

```bash
python -m stimulus audit
```

Measure light, colour, clutter, motion and shot cuts over the 10 seconds each clip showed.

```bash
python -m stimulus features
```

Describe what each clip shows with CLIP, a vision-language model. Uses the GPU if torch sees one.

```bash
python -m stimulus embed
```

Compare the emotion each clip was chosen to evoke with the emotion reported (Q4a).

```bash
python -m stimulus expect
```

Q1: predict each clip's arousal from its content, for themes never seen in training. Reads `config/split_v1.json`.

```bash
python -m stimulus predict
```

Draw the figure of Q1 from the outputs of `predict`.

```bash
python -m stimulus plot
```

Q3: does each signal follow the clip's part of arousal or the person's own part? Needs a per-trial table of the team.

```bash
python -m stimulus personal --trials <per-trial table>.csv --signals exponent,<heart rate column>
```

Run the tests: synthetic clips and tables only, a few seconds, no data needed.

```bash
python -m pytest tests/stimulus -q
```

Options: `--data`, `--out`, `--config` (default `config/stimulus_v1.json`), `--split`, `--model`.
Before the run on the evaluation raters: set `frozen_on` in `config/stimulus_v1.json` and commit.
Never edit a frozen config; write `stimulus_v2.json`.

## Layout

```
stimulus/
  config.py       frozen settings (one dataclass, loaded from JSON, unknown keys rejected)
  tables.py       reading the tables, atomic writes, manifests
  features.py     low-level features of a clip
  semantic.py     CLIP embeddings (optional dependency, any encoder can be injected)
  targets.py      clip means from a chosen group of raters; agreement between groups
  expectation.py  expected vs felt emotion, Wilson intervals, within-person chance
  audit.py        on-screen duration of the clips from the session metadata
  models.py       Q1: out-of-fold ridge, bootstrap, permutation, paired comparison
  cli.py          python -m stimulus <step>
tests/stimulus/   synthetic clips and tables with known answers
```

## Limitations

- Clip content is summarised by sampled frames: sound, which can drive arousal, is not used.
- A clip's viewers are self-selected through the personalisation; clip means describe these
  viewers, not the population.
- `self_reported_emotion_1` is missing in about a third of trials, and `expected_emotion_source`
  has two values; congruence is reported per source.
- CLIP was trained on web images and text; its biases carry into the semantic features.

## References

- Armstrong, K. L., & Cutting, J. E. (2023). On the physical variables filmmakers use to engage
  viewers. *Psychology of Aesthetics, Creativity, and the Arts*, 17(5), 541–552.
- Hasler, D., & Süsstrunk, S. (2003). Measuring colourfulness in natural images. *Proc. SPIE* 5007.
- Pansara, Z., et al. (2025). Quantifying emotional arousal through pupillary response: isolating
  the luminosity effect. arXiv:2504.13886.
- Preuschoff, K., 't Hart, B. M., & Einhäuser, W. (2011). Pupil dilation signals surprise: evidence
  for noradrenaline's role in decision making. *Frontiers in Neuroscience*, 5, 115. (Phase 2, Q4b.)
- Radford, A., et al. (2021). Learning transferable visual models from natural language supervision. ICML.
- On the use of vision-language models for visual sentiment analysis: a study on CLIP. arXiv:2310.12062.
- Organization of valence and arousal in vision-language representations of built environments
  (EMOIS). arXiv:2609.06870.
