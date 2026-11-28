# `stimulus` — what the clip carries, what the person expected, what they felt

*Track 8 of Cor Loquitur. Self-contained module: it reads the dataset tables and the stimulus clips,
never a recording, and writes tables keyed like the rest of the repository so they can be joined
later with the team's per-trial measures.*

> **Where this module sits in the project.** The project splits each arousal rating into two parts: the
> **clip's part**, what the clip makes everyone feel, and the **person's part**, their own deviation from
> it. This module asks what in a clip sets the first (Q1) and which signals follow which part (Q3). The
> same split, computed by the same function (`clip_part` in `targets.py`), shows that the team's model
> reads the clip's part too (`analysis/readout/components.py`), while brain-heart coupling (H3) is personal.
> Figure 4 of [`analysis/reproduce/`](../analysis/reproduce/README.md) puts every signal and the model on
> the two parts; the two definitions of the clip's part the project uses (the exploration raters here,
> the other confirmation participants in `components.py`) agree at r = 0.96.

## Why

The team's results point at the stimulus:

- the video explains **31.6 %** of the variance of the raw arousal ratings, the person **8.7 %**
  (`docs/RESULTS.md`, section 1); once each person's ratings are centred, the clip's mean among the
  other viewers explains 34 % (`analysis/readout/ceiling.py`): two measures of the same weight of the clip;
- knowing **which** video was shown predicts a person's arousal far better than every brain and body
  signal together (balanced accuracy 0.70 against 0.535 for all signals in a plain regression and 0.567
  for the team's delivered model, `analysis/measures/decode.py`, `model/MODEL_CARD.md`), but only for videos
  already seen in training;
- at the level of videos, skin conductance and breathing rate follow arousal while the EEG exponent
  does not; within people it is the reverse (`analysis/readout/levels.py`, `analysis/measures/multimodal.py`).

Nobody yet knows **what in a clip** carries its emotional effect, nor what remains once the clip is
accounted for. The dataset also holds something rare: each participant's clips were **chosen from
their own theme–emotion associations**, and each trial records the emotion it was **expected** to
elicit (`expected_emotion_label`) next to the emotions the person **reported**.

## The module at a glance

From the clips to the findings; each step is detailed below.

```mermaid
flowchart TB
    subgraph IN["1 · Inputs"]
        direction TB
        V["256 clips<br/>image + sound"]
        L["Ratings of 316 viewers<br/>63 train · 253 score"]
        T["Team's trial tables<br/>brain, heart, skin,<br/>breathing, pupil"]
    end

    subgraph DESC["2 · Describe each clip (the 10 s shown)"]
        direction TB
        F["Physical image<br/>light, motion, cuts"]
        S["Sound<br/>loudness, sudden sounds"]
        E["Meaning<br/>CLIP vision-language model"]
    end

    subgraph Q["3 · Questions · rule written before each run"]
        direction TB
        Q1["Q1 · Does content predict a clip's arousal?<br/>r = 0.66 on themes never seen<br/>(viewers agree at r = 0.945)"]
        Q1C["Q1b–c · Sound? CLIP with no training?<br/>sound +0.015 · zero-shot r = 0.78"]
        Q4["Q4a · Is the intended emotion felt?<br/>45 % of trials (chance 8 %)"]
        Q3["Q3–Q3c · Does each signal follow<br/>the clip's part or the person's part?<br/>controlled for light, motion, sound"]
    end

    subgraph OUT["4 · Findings"]
        direction TB
        R1["What arouses is what<br/>the clip MEANS"]
        R2["The body follows the clip"]
        R3["No signal follows<br/>the person's own part"]
    end

    IN --> DESC --> Q --> OUT
```

## Questions and decision rules

Rules are written here before any run on the evaluation raters, and recorded in each output.
Every analysis on the confirmation participants comes after the team's single confirmatory run
(11/11) and is therefore **exploratory**; its tests go into `analysis/hypotheses/multiplicity.py`.

| | Question | Output | Decision rule |
|---|---|---|---|
| **A0** | How long was each clip on screen? The trial windows assume 10 s, the files last 7–490 s (median 15 s). Answer: 10 s (see step 0). | `audit.json`, `clip_presentation.csv` | Descriptive |
| **Q1** | Does the content of a clip predict how arousing it is, for **themes never seen in training** and **raters never used for training**? Physical features vs meaning (CLIP). | `stimulus_q1.json` | Primary set (`both`), themes held out: 95 % bootstrap interval of *r* above 0 **and** Holm-corrected permutation *p* < 0.05. Secondary: semantic vs low-level, and content beyond the theme, by paired bootstrap of Δ*r* (interval above 0) |
| **Q1b** | The clips were shown **with sound**. Does the soundtrack add to image and meaning, for themes never seen? | `stimulus_q1b.json` | Written 19 Nov 2026, before any audio code (`analysis/config/stimulus_v2.json`): see below |
| **Q1c** | Does a vision-language model already know what arouses people, **with no training and no rating**? | `stimulus_q1b.json` | Written 19 Nov 2026, before any text code: see below |
| **Q3c** | Does the body still follow the clip once its light, motion, cuts and loudness are accounted for? Does the pupil follow arousal once luminance is accounted for? | `q3_personal_raters_lowlevel.json` | Written 20 Nov 2026, before any code: see below |
| **Q3** | Do brain and body follow the part of arousal the clip sets, or the person's own part? Needs a per-trial table of the team. | `q3_personal_<clip part>.json` | Written 18 Nov 2026, before any run: exponent primary; a signal follows a part when the interval of its slope excludes 0 and its Holm-corrected bootstrap *p* < 0.05 |
| **Q4a** | How often does the felt emotion match the expected one, by emotion and theme, compared with chance for the same person? | `expectation.json` | Observed congruence above the 97.5th percentile of the within-person shuffle |

### Q1b and Q1c, written on 19 November 2026 before any code or run

The dataset paper describes the stimuli as audiovisual, and every clip file carries a soundtrack,
but Q1 only looked at the image. Q1b adds the sound; Q1c asks a vision-language model directly.
Both are **secondary** to Q1 and **exploratory**; they use exactly the clips, the clip targets
(exploration raters fit, confirmation raters score), the folds by theme, the repeats and the seeds
of Q1, with the settings of `analysis/config/stimulus_v2.json`, and are run **once**.

**Q1b · Sound.** Over the 10 seconds shown, the soundtrack (mono, 16 kHz) is cut into 50-ms frames
of loudness (RMS, dBFS). Seven features per clip: mean loudness, its standard deviation, its 95th
percentile, the change between the first and last 2 s, the share of silent frames (below −50 dBFS),
the rate of sound onsets (frames 10 dB above the median of the previous 0.5 s, per second) and the
mean spectral centroid (brightness of the sound). A clip without a soundtrack counts as silent;
their number is reported.
- `audio`: these seven features alone, ridge as in Q1, whole themes held out.
- `both_audio`: low-level + CLIP + sound, against `both` of Q1 on the same folds.
- **Rule**: sound **adds to image and meaning** if the 95 % paired-bootstrap interval of
  *r*(`both_audio`) − *r*(`both`) is above 0. `audio` alone is reported with its interval and
  permutation *p*.

**Q1c · Zero-shot vision-language probe.** No model is trained and no rating is used. Each clip's
CLIP image embedding (from `embed`) is compared with CLIP text embeddings of three "high arousal"
descriptions (an intense and exciting scene, a shocking scene, a thrilling and alarming scene) and
three "low arousal" ones (a calm and peaceful scene, a boring scene, a relaxing and soothing scene),
each in the template "a frame from a video of …". The clip's score is its mean cosine similarity
to the high descriptions minus that to the low ones.
- **Rule**: the model "knows" what arouses people if the correlation of this score with the
  confirmation raters' clip means has a 95 % bootstrap interval above 0 **and** a permutation
  *p* < 0.05.

The permutation *p* of `audio` and of the zero-shot score are Holm-corrected together. The prompts
above were chosen before any text embedding was computed and will not be changed after the run.

### Q3c, written on 20 November 2026 before any code or run

**Why.** Q3 found that skin conductance, breathing rate and breathing amplitude follow the clip's
part of arousal. A clip can move the body through its physical properties as well as through what
it means: the pupil answers luminance far more than emotion (correcting for it raised the pupil's
prediction of arousal from *r* = 0.26 to 0.65 in Pansara et al. 2025; Raiturkar et al. 2016), and
picture motion raises both rated arousal and skin conductance (Detenber, Simons & Bennett 1998).

**Design.** Exactly Q3 (`--sessions`, clip part from the other raters, same trials, bootstrap,
seeds and Holm over the six signals), with seven physical properties of each clip added as
covariates, centred within person, all fixed now from the features already computed:
luminance mean (`lum_mean`), luminance change from the first to the last 2 s (`lum_change`),
contrast (`contrast`), motion (`motion`), shot cuts per second (`cuts_per_s`), loudness
(`loud_mean`) and the rate of sudden sounds (`onset_rate`). No other set will be tried.

**Rules.**
- Primary, for the three signals that followed the clip in Q3 (skin conductance, breathing rate,
  breathing amplitude): the clip's part **survives the physical control** if its slope keeps its
  sign with an interval excluding 0 and a Holm-corrected *p* < 0.05. The ratio of the slope with
  and without the covariates is reported as a description.
- Secondary, for the pupil: it **follows arousal once luminance is accounted for** if its clip or
  personal slope has an interval excluding 0 and a Holm-corrected *p* < 0.05.
- The other signals and the personal parts are reported, with the same rule.

**How it will be read.** Physical properties are partly how a film evokes emotion, not only a
nuisance: if the clip's part survives, the body follows what the clip means beyond its light,
motion and sound; if it does not, the body's response to the clip cannot be told apart from its
physical properties at this scale, which is a limit, not evidence that no emotion is involved.
This analysis is exploratory and run once.

Other questions that need the team's per-trial tables (Q2: clip content against brain and body on
the folds of `decode.py`; Q4b–c: physiology of incongruent trials; control of low-level confounds
in `levels.py`) are the second phase, joined through the keys below.

## Design choices, and why

- **Two leakages ruled out in Q1.** Clips: whole themes are held out (`group_by = video_theme`),
  so a clip is never predicted from a sibling clip of the same theme (`injustice_1` from
  `injustice_2`); with clip-level folds a model could score well by recognising the theme alone,
  which a test of the module reproduces on synthetic clips. People: the model learns clip means from the exploration raters and is
  scored against clip means from the confirmation raters (`fit_subset`, `eval_subset`). The
  `mean_arousal` column of `videos.csv` is **not** used: it averages everybody.
- **Content beyond the category.** Knowing a clip's theme already says much about its arousal. A
  second analysis holds clips out one by one and asks whether the content adds to a model that
  only knows the theme (`beyond_theme`).
- **One primary test, written before the run.** `primary_set = "both"` answers Q1; the other
  feature sets are secondary, and all are Holm-corrected together. The permutation null refits the
  same pipeline with the same folds and the same number of repeats as the observed model.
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
over the 10 seconds shown. Vision–language representations carry visual sentiment and affect information that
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

## How to run it, step by step

All commands run from the repository root, in the project environment (`conda activate cor`).
Every step writes into `out/stimulus/` (git-ignored) with a `<step>.manifest.json` beside it.

### Run

Install the dependencies, once. `torch` and `transformers` are only needed by `embed` (step 2).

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

Q1: predict each clip's arousal from its content, for themes never seen in training. Reads `analysis/config/split_v1.json`.

```bash
python -m stimulus predict
```

Draw the figure of Q1 from the outputs of `predict`.

```bash
python -m stimulus plot
```

Q1b input: measure the soundtrack of the 10 seconds shown (loudness, its peaks and changes, silences, sudden sounds, brightness). Needs `ffmpeg`.

```bash
python -m stimulus audio --config analysis/config/stimulus_v2.json
```

Q1c input: ask CLIP, with no training and no rating, whether each clip looks more like the "high arousal" or the "low arousal" descriptions of `analysis/config/stimulus_v2.json`. Needs torch, like `embed` (on an Intel Mac, in the same separate environment).

```bash
python -m stimulus probe --config analysis/config/stimulus_v2.json
```

Q1b and Q1c: test the sound and the zero-shot score on the clips, targets and folds of Q1, once, with the rules written on 19 Nov 2026.

```bash
python -m stimulus q1bc --config analysis/config/stimulus_v2.json
```

Q3: does each signal follow the clip's part of arousal or the person's own part? Needs the team's confirmation tables.

```bash
python -m stimulus personal --sessions out/confirmation
```

Q3c: the same as Q3, with the clip's light, motion, cuts and loudness as covariates (needs `features` and `audio`).

```bash
python -m stimulus personal --sessions out/confirmation --lowlevel
```

Run the tests: synthetic clips and tables only, a few seconds, no data needed.

```bash
python -m pytest tests/stimulus -q
```

Common options: `--data` (default `data/`), `--out` (default `out/stimulus/`),
`--config` (default `analysis/config/stimulus_v1.json`), `--split` (default `analysis/config/split_v1.json`),
`--model` (CLIP model, for `embed`).

Each step is detailed below, with what it writes and how to read it.

### Phase 1 — the clips alone (no recording needed)

**Step 0 · Check what was on screen**

Reads the session metadata and measures how long each clip was actually shown, to know which
part of the video files to analyse. Needs no recording.

```bash
python -m stimulus audit
```

Output: `audit.json`, `clip_presentation.csv`. Reads the session metadata found under `data/`
(at least one `PREPROCESSED/<participant>/*_metadata.json`). It compares each file's duration
with the duration recorded for its presentation. First result (3 sessions, 152 clips): every
presentation is recorded as 10.0 s, while files last 7–490 s (median 15 s), and the next event
always comes more than 13 s later (the rating screen). Clips were therefore cut to 10 s on screen,
which confirms the 0–10 s windows of `extraction/trials.py`, and is why `window_s` is 10.

**Step 1 · Describe the 10 seconds each clip showed**

Opens every video and measures, over the 10 seconds shown, the physical properties of the image:
light, contrast, colour, clutter, motion and shot cuts.

```bash
python -m stimulus features
```

Output: `clip_features.csv`, one row per clip: luminance and its change, contrast, saturation,
colourfulness, clutter, motion, shot cuts. A progress line every 25 clips; a few minutes for 256.

What it gives: a description of the stimuli. Are arousing clips darker, busier, more cut?
Descriptive on its own, it is the input of Q1 and of the confound control of phase 2.

**Step 2 · Describe what each clip means (CLIP)**

Passes 8 frames of each clip through CLIP, a vision-language model, and keeps their mean as a
512-number description of what the clip shows (a crowd, a baby, a weapon...).

```bash
python -m stimulus embed
```

Output: `clip_embeddings.npz`. Needs `torch` and `transformers` (in `requirements-dev.txt`). On an Intel Mac, torch
stops at 2.2.2, which needs NumPy 1: run this one step in its own environment
(`pip install "numpy<2" "pandas<2.3" torch==2.2.2 "transformers<4.46" opencv-python scikit-learn pillow`),
then come back to the main one. The
CLIP weights (about 600 MB) are downloaded once from Hugging Face and stay out of the repository.
About ten minutes on a laptop CPU for 256 clips; uses the GPU when torch sees one.

**Step 3 · Q1: does the content of a clip predict its arousal, for clips never seen?**

Trains a ridge regression on the exploration raters to predict each clip's arousal from its content,
with whole themes held out, and scores it on the confirmation raters. Decision rule above.

Before running it on the evaluation raters, set `"frozen_on"` in `analysis/config/stimulus_v1.json` to
the date and commit: the rule is written before the result is seen.

```bash
python -m stimulus predict
```

Output: `stimulus_q1.json`, `clip_predictions.csv`. Needs both `features` and `embed` (the
primary set is `both`). The model learns clip means from the exploration raters and is scored on
clip means from the confirmation raters, for themes absent from its training folds. About ten
minutes on a laptop (500 permutations per feature set).

How to read it:

| What you see | What it means |
|---|---|
| Semantic features predict well, low-level ones little | Arousal comes from what the scene means (a war, a baby), not from light or motion |
| Low-level features predict as well as semantic ones | Part of the measured "emotion" is an effect of the image itself, to control in body and pupil analyses |
| *r* close to `human_benchmark` | The clip's content explains nearly all that viewers share |
| Nothing predicts | What arouses depends mostly on the person, which strengthens the case for individual signals |
| `beyond_theme` supported | The content says more than the category of the clip: what is shown matters, not only what it is about |
| `beyond_theme` not supported, `r_theme` high | The category carries the information; the content adds nothing measurable to it |

Then draw the figure of Q1 from these outputs (nothing is recomputed); it writes `stimulus_q1.png`:

```bash
python -m stimulus plot
```

`q1_supported` is the answer to Q1 (the primary set). `supported` in each feature set applies the
rule with Holm-corrected *p* (`p_holm`); `semantic_minus_lowlevel` compares the two kinds of
content on the same clips; `beyond_theme` compares theme + content with theme alone.

**Step 4 · Q4a: does the personalisation work?**

Compares, trial by trial, the emotion each clip was chosen to evoke with the emotion the participant
reported, and compares the rate of matches with chance for the same person. Only reads the labels.

```bash
python -m stimulus expect
```

Output: `trial_expectation.csv`, `expectation.json`. How often the first reported emotion is the
expected one, against chance for the same person (felt emotions shuffled within each participant),
per expected emotion and per theme, with Wilson intervals. For example: "fear is felt as intended
in 70 % of trials, guilt in 20 %". A new description of the dataset, useful to HABS's protocol.

### Phase 2 — joining the team's measures

Needs the team's per-trial tables (`out/confirmation/`), shared within the team and never through
GitHub. Joins on `video`, and on `participant_id`, `day`, `start_marker` (= `marker`).

| Question | What is tested | What it can show |
|---|---|---|
| **Q2** | Clip content against brain and body, on the folds of `analysis/measures/decode.py` | Whether what is watched predicts emotion better than what the EEG measures, for new videos |
| **Q3** | Do signals predict the personal part of a rating (rating − what the clip predicts)? | The real value of a sensor: reading what the video does not already tell |
| **Q4b–c** | Do incongruent trials (felt ≠ expected) dilate the pupil or slow the heart more? Does H1 differ? | A physiological marker of emotional surprise |
| **Control** | Does the video-level link of skin conductance and breathing with arousal (`analysis/readout/levels.py`) survive luminance and motion? | Protects a team result against an effect of the image |


**Step 5 · Q3: do brain and body follow the clip's part of arousal, or the person's own part?**

Each confirmation rating is split into a **clip part** (the clip's mean among the exploration
raters, person-centred: the `EXPLORATION` definition of `targets.clip_part`, shared with the rest of
the project) and a **personal part** (the rating minus its clip part); both are centred
within each person. Each signal, z-scored within person, is regressed on the two parts; intervals
resample people and videos together (pigeonhole bootstrap), so neither is counted as 20 000
independent trials. The rule was written on 18 November 2026, before any run: the first signal
given is primary, all slopes are Holm-corrected over signals, and a signal "follows" a part when
the interval excludes 0 and the corrected *p* is below 0.05.

Run it on the team's confirmation tables (the folder that holds `sessions/`). They are read by the
team's own loaders (`analysis/hypotheses/confirm.py`, `multimodal.py`), so Q3 uses exactly the trials,
exclusions and signals of H1, H3 and `levels.py`: exponent (primary), heart-rate change, skin
conductance, breathing rate and amplitude, pupil.

```bash
python -m stimulus personal --sessions out/confirmation
```

The same, with the trial's order in the session as a covariate (session drift):

```bash
python -m stimulus personal --sessions out/confirmation --order order
```

The same, with the clip part predicted from content (Q1) instead of the other raters' mean:

```bash
python -m stimulus personal --sessions out/confirmation --clip-part content
```

Another per-trial table can be given with `--trials <csv> --signals <col1,col2,...>`: it needs
`participant_id` and the signal columns, plus either `video` and `rating_arousal` or the keys
`day`, `start_marker` (or `marker`). Output: `q3_personal_<clip part>[_order].json`.

How to read it:

| What you see | What it means |
|---|---|
| Exponent follows the person, not the clip | The brain reads what each viewer feels beyond what the video sets: the strongest form of H1 |
| Exponent follows the clip only | H1 is carried by what is shown; the brain tracks the stimulus, not the person |
| Skin and breathing follow the clip | Consistent with their video-level link in `levels.py`; check against luminance and motion (control below) |
| Nothing follows the person | Signals add nothing to the video for this viewer's own arousal: the decoding result, explained |

## Results

All analyses below come after the team's single confirmatory run (11/11) and are **exploratory**;
each was run once, with a decision rule written and committed before it. Correlations are with the
clip means of the confirmation raters, who never served to fit anything.

### At a glance

| Question | Main number | Verdict |
|---|---|---|
| A0 · What was on screen? | every clip shown for 10.0 s (files 7 – 490 s) | the 0–10 s windows of the team are right |
| Q1 · Does content predict a clip's arousal, for unseen themes? | *r* = **0.66** [0.60, 0.71] | supported |
| Q1 · Meaning or physical image? | CLIP 0.64, low-level 0.28 | meaning |
| Q1 · Does content add to the theme? | theme alone 0.905; with content 0.849 | not supported |
| Q1b · Does sound add to image and meaning? | +0.015 [+0.006, +0.025] | supported, small |
| Q1c · Does a vision-language model know, with no training? | *r* = **0.78** [0.72, 0.82] | supported |
| Q4a · Is the intended emotion felt? | 45 % of trials (chance 8 %) | half the time |
| Human ceiling · raters vs raters | *r* = 0.945 | — |
| Q3 · Do signals follow the clip or the person? | skin and breathing follow the clip; no signal follows the person | the body reads the clip, not the person |
| Q3c · Is it the clip's light, motion or sound? | clip effects unchanged with 7 physical properties as covariates (ratios 0.95 – 1.13) | the body follows what the clip means |

### Q1 · Clip content and clip arousal (run of 17 November 2026, config frozen the same day before the run)

245 clips from 82 themes, rated by at least 5 people in each group (63 exploration raters fit the
model, 253 confirmation raters score it). Correlations with the evaluation raters' clip means:

| Model | Folds | *r* | 95 % CI | Verdict |
|---|---|---|---|---|
| **Low-level + CLIP (primary)** | whole themes held out | **0.66** | 0.60 – 0.71 | **Q1 supported**, Holm *p* = 0.006 |
| CLIP only | whole themes held out | 0.64 | 0.57 – 0.70 | supported |
| Low-level only | whole themes held out | 0.28 | 0.18 – 0.47 | supported |
| Theme only | clips held out, theme seen | 0.905 | | reference |
| Theme + content | clips held out, theme seen | 0.849 | difference −0.056 (−0.087 – −0.029) | not supported |
| Raters vs raters (human benchmark) | | 0.945 | | ceiling |

*p* = 0.006 is the smallest value 500 permutations allow after Holm correction.

What it says:
1. **The content of a clip predicts how arousing it is, for kinds of clips never seen in training
   and for other viewers** (*r* = 0.66, against a human ceiling of 0.95: about half of the variance
   that viewers share, *r*² 0.44 against 0.89).
2. **Meaning, not the physical image.** CLIP alone reaches 0.64, luminance, colour, clutter and
   motion 0.28. The low-level part is small but real, so it is controlled in the pupil and body
   analyses of phase 2.
3. **The category carries almost everything.** Knowing a clip's theme reaches 0.905, 96 % of the
   human ceiling; adding the content does not help, and costs a little (525 features for 245
   clips). By the rule written beforehand, "content beyond the theme" is not supported; the drop is
   most likely a cost of dimensionality, not evidence that content misleads, and no variant was run
   afterwards to test it.
4. **For the project**: the average arousal of a trial is largely set by what is shown, down to its
   category. The question left for brain and body is whether they read the personal part of a
   response, the part the clip does not predict (Q3, phase 2). The authors of the dataset reached the
   same caution about stimulus recognition on FACED (Gerster et al. 2026).

### Q1b and Q1c · results (run of 19 November 2026, rules written and committed the same morning)

Same 245 clips, 82 themes, targets and folds as Q1; every clip has a soundtrack.

| Question | Result | Verdict |
|---|---|---|
| **Q1b** Sound alone, themes held out | *r* = 0.15 [0.03, 0.26], Holm *p* = 0.084 | Not supported: the soundtrack alone says little |
| **Q1b** Does sound add to image and meaning? | *r* 0.660 → 0.675, difference **+0.015** [+0.006, +0.025] | **Supported**, a small but reliable gain |
| **Q1c** Zero-shot CLIP, no training, no rating | ***r* = 0.78** [0.72, 0.82], Holm *p* = 0.004; Spearman 0.72 | **Supported** |

*p* = 0.004 is the smallest value 500 permutations allow after Holm correction.

What it says:
1. **A vision-language model already knows what arouses people.** Comparing each clip with six
   short descriptions written before the run, with no rating and no training at all, CLIP predicts
   the confirmation raters' clip means at *r* = 0.78 (about 67 % of the variance viewers agree on:
   0.78² against 0.945²). Descriptively, this is above the ridge model trained on the exploration
   raters (0.66, themes held out); the comparison was not part of the rules and is not tested.
   One plausible reason: 245 clips are few to learn 525 weights, while the language model brings
   what it learned elsewhere about which scenes are intense.
2. **Sound matters, but little, beyond what is seen.** Alone it is weak; added to the image and its
   meaning it gains 0.015 in *r*. What arouses viewers here is mostly what the scene shows.
3. **Limits.** One set of six descriptions, fixed before the run and not tuned; other wordings
   could give other values, and testing them now would be choosing after seeing the result.
   Loudness depends on how each file was mixed, not only on what was heard in the room.

**Where the zero-shot probe fails (descriptive, looked at after the run).** Clips ranked by the
zero-shot score against their rank by the confirmation raters, five largest gaps each way
(`out/stimulus/clip_predictions_q1b.csv`). These are illustrations chosen after the result, not a
test.
- *Most arousing for viewers*: concerts, animal suffering, extreme sports, pleasant and unpleasant
  alike, as expected of arousal as opposed to valence.
- *CLIP says intense, viewers do not*: diseases, crowds staring at the camera, costumes, and two
  clips of sad people. Sadness is the textbook negative, low-arousal emotion: the probe mistakes
  how emotionally charged or negative a scene looks for how intense it is, that is valence for
  arousal.
- *Viewers say intense, CLIP does not*: two of the three negative jump scares come first, then animal
  suffering, a concert and extreme sports. A jump scare is calm until a sudden image and sound;
  the probe averages eight still frames and misses the moment. The sound features catch it in one
  of the three jump-scare clips only (onset rate in the top 5 % of clips), the other two being
  typical. Concerts and extreme sports carry their energy in motion and music, which still frames
  convey poorly.

In short, the vision-language model reads what a scene **shows**, not how it **unfolds**: surprise,
rhythm and sound are what it misses, and models that read video and audio over time are the natural
next step.

### Q4a · Does the personalisation work? (run of 17 November 2026)

18 876 trials of 211 participants with an expected emotion and a report (exploration and
confirmation raters; ratings only). The felt emotion is the participant's own first report
(`self_reported_emotion_1`), not `final_emotion_label`, which the dataset card describes as derived
from several annotation sources.

- **The personalised clips work, but only half the time.** The first emotion reported is the
  expected one in **45.3 %** of trials, against **8.4 %** (8.0 – 8.9 %) for the same person with
  reports shuffled (p = 0.005, the smallest value 200 permutations allow).
- **Bodily and basic emotions are elicited, self-conscious ones are not.** Disgust 76 %
  (74 – 78 %), relaxation 70 %, neutral 61 %, joy 59 %; sadness, anger, fear, sensuality and
  curiosity 41 – 45 %; excitement 29 % (felt as joy in 32 % of trials), surprise 20 %, and
  **guilt 6 %** (felt as sadness 23 %, anger 21 %, neutral 15 %).
- **By theme**, from 88 % (toilets) and 86 % (vomiting) down to 15 % (bullying), 11 % (injustice)
  and 5 % (broken objects).

What it says: in more than half of the trials, the emotion a trial was designed for is not what the
person felt. Analyses that group trials by intended emotion mix different experiences; the ratings
and the first report are the closer measures of what was felt.

### Q3 · The clip's part and the person's part (run of 19–20 November 2026, rule written 18 November)

252 confirmation participants, the team's session tables read through the team's own loaders (same
trials and exclusions as H1, H3 and `levels.py`). Slopes in within-person standard deviations of
the signal per rating point; intervals resample people and videos together (pigeonhole bootstrap);
Holm over the six signals. A signal "follows" a part when its interval excludes 0 and its corrected
*p* < 0.05.

| Signal | Clip's part | Person's part | Person − clip | Trials |
|---|---|---|---|---|
| **EEG exponent (primary)** | −0.002 [−0.025, +0.024] | +0.013 [−0.002, +0.029], Holm *p* = 0.59 | +0.015 [−0.015, +0.042] | 15 252 |
| Heart-rate change | −0.032 [−0.060, −0.005], Holm *p* = 0.054 | +0.000 [−0.018, +0.017] | +0.033 [−0.001, +0.065] | 13 940 |
| Skin conductance | **+0.060** [+0.026, +0.097], Holm *p* = 0.003 | +0.006 [−0.011, +0.022] | −0.054 [−0.090, −0.019] | 12 241 |
| Breathing rate | **+0.041** [+0.018, +0.064], Holm *p* = 0.003 | +0.007 [−0.009, +0.023] | −0.034 [−0.061, −0.008] | 14 610 |
| Breathing amplitude | **−0.040** [−0.069, −0.013], Holm *p* = 0.012 | +0.005 [−0.011, +0.022] | +0.045 [+0.016, +0.079] | 14 610 |
| Pupil | +0.016 [−0.007, +0.038] | −0.004 [−0.020, +0.012] | −0.020 [−0.047, +0.009] | 14 993 |

Verdicts by the rule: skin conductance, breathing rate and breathing amplitude **follow the clip**;
**no signal follows the person**; the exponent, primary, follows neither.

**Why the pupil stays in Q3.** The rule of Q3, written on 18 November 2026, covers six signals, the pupil
among them, and corrects the slopes over these six; removing it now would change a rule after its run.
On 25 November the organisers announced that the eye recordings are aligned neither with the other
signals nor with the video timestamps, and asked teams not to use them. The pupil's line is therefore read
with that reserve: a shifted window can blur or move its response. No model of the team reads the pupil
(`model/MODEL_CARD.md`), and no conclusion of the project rests on it; its result here, that it follows
neither part, is reported as it ran. The same reserve applies to the pupil in Q3c.

Variants, each run once:
- *With the trial's order in the session* (session drift): every number is unchanged to the third
  decimal. Drift does not explain these results.
- *Clip part predicted from content (Q1) instead of the other raters' mean*: only breathing rate
  still follows the clip (Holm *p* = 0.024). Skin conductance splits between the two parts (clip
  +0.043, person +0.022, neither significant after correction). This is expected: content predicts
  the clip's arousal imperfectly (*r* = 0.66), so part of what the clip does moves into the
  "personal" part, which is why the raters' mean is the primary definition.

What it says:
1. **The body reads the clip, not the person.** When a clip is more arousing for viewers in
   general, skin conductance rises, breathing speeds up and gets shallower; the heart tends to slow
   down, the classic orienting response to emotional scenes, just short of significance. When a
   person finds a clip more arousing than other viewers do, none of these signals moves.
2. **The exponent points the other way, but too weakly to conclude.** Its slope is zero for the
   clip's part and positive for the person's part, the pattern H1 suggested, but with people and
   videos resampled together the interval touches 0 (+0.013 [−0.002, +0.029]). This is consistent
   with H1 being small and fragile, not a confirmation of "the brain follows the person".
3. **Why decoding plateaus.** The personal part of arousal is the larger one (about 60 % of the
   rating variance with the moment), and no recorded signal reads it. What the body says about
   arousal, it says about the clip, which knowing the clip says better (0.70 against 0.53 – 0.56).

### Q3c · Light, motion, cuts and loudness (run of 20 November 2026, rule written the same day)

Q3 again, with seven physical properties of each clip as covariates (luminance, its change,
contrast, motion, cuts per second, loudness, sudden sounds), fixed before any code.

| Signal | Clip's part, Q3 | Clip's part, with physical control | Ratio | Verdict |
|---|---|---|---|---|
| Skin conductance | +0.060 | **+0.057** [+0.022, +0.095], Holm *p* = 0.003 | 0.95 | survives |
| Breathing rate | +0.041 | **+0.046** [+0.018, +0.071], Holm *p* = 0.005 | 1.13 | survives |
| Breathing amplitude | −0.040 | **−0.041** [−0.073, −0.015], Holm *p* = 0.008 | 1.04 | survives |
| Heart-rate change | −0.032 | −0.039 [−0.071, −0.009], Holm *p* = 0.042 | 1.21 | follows the clip (secondary) |
| Pupil | +0.016 | +0.014 [−0.009, +0.038], Holm *p* = 0.47 | — | does not follow arousal (secondary) |
| EEG exponent | −0.002 | +0.002 [−0.026, +0.030] | — | follows neither part |

No signal follows the person's part, as in Q3 (exponent +0.013 [−0.003, +0.029], Holm *p* = 0.62).

What it says:
1. **The body follows what the clip means, not only how it looks or sounds.** Accounting for the
   clips' light, motion, editing and loudness leaves the clip effects on skin conductance and
   breathing unchanged (95 – 113 % of their size). Within this dataset, these physical properties
   do not carry the body's response to the clip.
2. **The heart slows down for arousing clips.** Once the physical properties are accounted for,
   the deceleration crosses the threshold (−0.039, Holm *p* = 0.042), consistent with the orienting
   response to emotional scenes and with the deceleration that picture motion and attention produce
   (Detenber et al. 1998). It was not a primary signal, so it is reported as a secondary finding.
3. **The pupil still says nothing.** Unlike the luminance-corrected pupil of Pansara et al. (2025),
   which predicted arousal well, ours follows neither part. The control here is coarse: one mean
   luminance per clip on the team's baseline-corrected dilation, not a frame-by-frame model of each
   person's light reflex. This null is therefore weak evidence about the pupil, and a frame-level
   correction is the natural next step.

## Conclusion

**What sets how arousing a video is.** Across 245 clips and 82 themes, the average arousal that
viewers report is largely written in the clip itself. Its content predicts it for kinds of clips
never seen in training (*r* = 0.66), its category alone almost reaches the agreement between two
groups of viewers (0.905 against 0.945), and a vision-language model that has never seen a rating
predicts it at *r* = 0.78. What matters is what the scene **means**, far more than its light,
motion or sound: the physical image reaches 0.28, the soundtrack alone 0.15, and sound adds only
0.015 to what is seen.

**What it means for brain and body.** Rated arousal has three parts: about a third set by the clip,
a little by the person, and the rest by the encounter of this person with this clip on this day
(team variance decomposition). The first part is predictable without any sensor, and even without
any human data. So a decoder that recognises the clip, directly or through the body's response to
its light and motion, will score well without reading emotion, which is the caution of the
dataset's authors; and a sensor is only worth what it says about the other parts. This explains
why the team's multimodal models plateau near chance for unseen people (0.53 – 0.56) while knowing
the clip reaches 0.70. Q3 makes it precise: skin conductance and breathing follow the clip's part of arousal, and no
recorded signal follows the person's own part. Q3c shows that these clip effects are not carried by
the clips' light, motion, editing or loudness: the body follows what the clip means. The EEG exponent leans towards the person's part
(+0.013, clip part 0) but too weakly to conclude, in line with H1 being small and fragile; its
coupling with heart rate (H3) remains the team's most solid result, and it is a link between two
organs, not a reading of the rating.

**What the intended emotion is worth.** Personalised clips evoked the emotion they were chosen for
in only 45 % of trials: disgust and relaxation reliably, surprise and guilt almost never. Labels
of intended emotion should not stand for what was felt; ratings and first reports should.

**For anyone decoding emotion from physiology with video stimuli,** three practices follow from
this module: hold out whole themes, not only clips, since sibling clips of a theme let a model
recognise the theme (a module test shows a model reaching *r* = 0.96 on clips and losing it on
themes); report a content-only baseline beside every physiological decoder, and a zero-shot
vision-language score is one that needs no training data at all; and compare with the agreement
between independent groups of viewers, the ceiling of what any predictor of clip means can reach.

**Open questions.** Whether a frame-by-frame correction of each person's light reflex lets the
pupil read arousal, as it did in Pansara et al. (2025); whether the zero-shot
result holds for other wordings, decided in advance, and for other models.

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
  models.py       Q1: out-of-fold ridge (folds by clip or by theme), bootstrap, permutation, Holm, paired comparison
  cli.py          python -m stimulus <step>
  audio.py        Q1b: seven sound features of the soundtrack shown, through ffmpeg
  personal.py     Q3: clip part vs personal part of arousal, pigeonhole bootstrap
tests/stimulus/   synthetic clips and tables with known answers
```

## Limitations

- Clip content is summarised by sampled frames and by seven loudness and timbre features: speech,
  music and their meaning are not described separately, and loudness reflects how each file was
  mixed, not the level heard in the room.
- Q1c rests on one set of six descriptions, fixed before the run; other wordings may give other
  values. The comparison between the zero-shot score and the trained model is descriptive.
- A clip's viewers are self-selected through the personalisation; clip means describe these
  viewers, not the population.
- `self_reported_emotion_1` is missing in about a third of trials, and `expected_emotion_source`
  has two values; congruence is reported per source.
- CLIP was trained on web images and text; its biases carry into the semantic features.

## References

- Armstrong, K. L., & Cutting, J. E. (2023). On the physical variables filmmakers use to engage
  viewers. *Psychology of Aesthetics, Creativity, and the Arts*, 17(5), 541–552.
- Detenber, B. H., Simons, R. F., & Bennett, G. G. (1998). Roll 'em!: The effects of picture motion
  on emotional responses. *Journal of Broadcasting & Electronic Media*, 42(1), 113–127.
- Gerster et al. (2026), on stimulus recognition inflating emotion decoding in FACED; cited by the
  dataset paper (`docs/starter_kit/Dataset_Paper.pdf`, Introduction).
- Hasler, D., & Süsstrunk, S. (2003). Measuring colourfulness in natural images. *Proc. SPIE* 5007.
- Pansara, Z., et al. (2025). Quantifying emotional arousal through pupillary response: isolating
  the luminosity effect. arXiv:2504.13886.
- Preuschoff, K., 't Hart, B. M., & Einhäuser, W. (2011). Pupil dilation signals surprise: evidence
  for noradrenaline's role in decision making. *Frontiers in Neuroscience*, 5, 115. (Phase 2, Q4b.)
- Radford, A., et al. (2021). Learning transferable visual models from natural language supervision. ICML.
- On the use of vision-language models for visual sentiment analysis: a study on CLIP. arXiv:2310.12062.
- Organization of valence and arousal in vision-language representations of built environments
  (EMOIS). arXiv:2609.06870.
- Raiturkar, P., Kleinsmith, A., Keil, A., Banerjee, A., & Jain, E. (2016). Decoupling light reflex
  from pupillary dilation to measure emotional arousal in videos. *ACM Symposium on Applied
  Perception*, 89–96.
