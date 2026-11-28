# Cor Loquitur: is emotional arousal a joint brain–heart state?

**HABS Neuro-AI Hackathon 2026 · Université Paris-Saclay · Multimodal AI track**

About 300 people watched 10-second emotional clips while their brain (EEG), heart, breathing, skin and
eyes were recorded, and rated how intense each clip felt (**arousal**, 1–9).

**Our question: is felt arousal written in the brain and the heart, and how much of it can be read?**

We answer it in two steps:

1. **Test side:** does the brain's background 1/f activity follow arousal, together with the heart? This
   tests Catrambone et al. (2026, IEEE TBME) on ten times more people, with hypotheses frozen before
   any result.
2. **Measure side:** the link turns out weak, so how much of a person's arousal can brain and body read,
   for people never seen, and what sets the limit?

## Read the project in five notebooks

Each notebook runs in seconds, without the data: it reads the aggregate results copied in
[`notebooks/resultats/`](notebooks/resultats) (no participant in them) and calls the project's own functions.

| Notebook | Part |
|---|---|
| [1 · Data and signals](notebooks/01_data_and_signals.ipynb) | the split, the EEG 1/f exponent, heart rate, the per-trial table |
| [2 · Brain and heart](notebooks/02_brain_heart_hypotheses.ipynb) | the hypotheses H1 to H3, tested once, and their replication on FACED |
| [3 · The arousal model](notebooks/03_arousal_model.ipynb) | the five members, their score on people never seen, the tests |
| [4 · What the model reads](notebooks/04_what_the_model_reads.ipynb) | the ceiling, the clip's part and the person's part |
| [5 · The clips](notebooks/05_stimulus.ipynb) | what sets how arousing a clip is (`stimulus/`) |

## In short

- **Brain and heart move together.** What it means is that when a person's heart speeds up during a
  clip, the steepness of their EEG spectrum rises with it, beyond what the clip itself imposes. This is
  our most solid result.
- **The brain's direct link with arousal is tiny and does not replicate.** It holds in HABS and survives
  the control of cardiac artefacts, but is absent from an independent dataset (FACED).
- **Arousal can be predicted for new people, modestly.** Our model reaches a balanced accuracy of
  **0.57** (chance 0.5), in line with the literature. Knowing which clip was shown gives 0.70; a
  perfect predictor of the reliable part of a rating would reach about 0.75.
- **Why it stops there: the body reads the clip's part of arousal**, what the clip makes everyone feel,
  much less the person's own part (figure 3). And what the clip shows and plays predicts how intense it
  feels, even for themes never seen (r = 0.66, [`stimulus/`](stimulus/README.md)).

![Balanced accuracy of the model and of its five members, between chance, the video identity and the ceiling](analysis/reproduce/figures/score.png)

*Figure 1. Our model and its five members on people never seen in training, each averaged over five
training seeds. The video identity is a reference, never an input of the model.*

![The delivered model: inputs of a trial, five members, combination](analysis/reproduce/figures/architecture_compact.png)

*The delivered model at a glance. Full diagram and explanation:
[`docs/MODEL_ARCHITECTURE.md`](docs/MODEL_ARCHITECTURE.md).*

## The hypotheses, tested once

Written and frozen before any result, then tested once on 253 people never looked at before.
β is the change of the EEG 1/f exponent per rating point, within each person.

| | Hypothesis | Result | Decision |
|---|---|---|---|
| H1 | The exponent follows arousal | β = +0.0049 [+0.0014 ; +0.0084], p = 0.007 | Confirmed, small; **not found in FACED** (β = −0.0004 [−0.0053 ; +0.0046], 123 people) |
| H1b | …more than it follows valence | difference +0.0008 [−0.0044 ; +0.0059] | Not confirmed |
| H2 | H1 is not an artefact of the heart | after cardiac cleaning β = +0.0134 [+0.0065 ; +0.0202]; with cardiac covariates +0.0061 [+0.0025 ; +0.0098] | Confirmed |
| H3 | Exponent and heart rate covary beyond the clip | β = +0.0050 per bpm [+0.0029 ; +0.0071], p = 3 × 10⁻⁶; stronger than pairing the brain of one person with the heart of another who saw the same clip (p = 0.005) | Confirmed |

![H1 and its cardiac controls, the replication on FACED, and H3 against its null](analysis/reproduce/figures/hypotheses.png)

*Figure 2. Left: H1 holds before and after the heart's electrical field is cleaned out of the EEG.
Middle: in standardised units, it is absent from FACED. Right: within a person, the EEG exponent
follows heart-rate change (blue) far more than when one person's brain is paired with the heart of
another who watched the same clip (grey, 200 pairings).*

## One thread: the clip's part and the person's part

Each rating can be split in two: the **clip's part**, what the clip makes everyone feel (its mean
rating among other viewers), and the **person's part**, their own deviation from it. Every part of the
project answers the same question, *what reads which part?*

![Each signal and the delivered model on the clip's part and on the person's part of arousal](analysis/reproduce/figures/two_parts.png)

*Figure 3. Six signals and our model passed through the same regression, within each person. Skin
conductance and breathing follow the clip's part; no signal follows the person's part; the model reads
the clip's part five times more than the person's. Brain-heart coupling (H3), by contrast, is personal:
it vanishes when one person's brain is paired with another viewer's heart (figure 2). Yet trials where
brain and heart move together do not carry a higher person's part: an equivalence test bounds that link
below r = 0.03, half of what the model reads (exploratory, `analysis/hypotheses/coupling_equivalence.py`).*

The same function splits the ratings everywhere (`clip_part`, `stimulus/targets.py`); its two definitions,
the clip's mean among the exploration viewers or among the other confirmation viewers, agree at
r = 0.96.

## What the project brings

- **Hypotheses frozen, tested once, failures reported**: the FACED non-replication is shown, not hidden.
- **A reference every arousal decoder should report**: the video identity alone gives 0.70, against 0.57
  for physiology. Without it, recognising the clip can pass for reading the emotion.
- **A measured budget**: chance 0.5, model 0.57, video 0.70, ceiling 0.75. It says where the information is.
- **A practical use**: rating a clip's intensity from its content (r = 0.66) helps choose stimuli before
  an experiment.
- **A crowd's bodies rate the clip** (exploratory): averaged over 20 viewers, the model's output tracks the
  others' rating at r = 0.56; 20 to 30 bodies are worth one rating. Holds for these clips, not new ones.
- **Reusable code** (MIT, tested): 1/f fits, cardiac cleaning, per-trial extraction for any EEG + ECG data.

## How we worked

- **Two groups, never mixed**: 63 participants to explore and tune, 253 to confirm, split once
  (`analysis/config/split_v1.json`) before any result.
- **Measures.** The EEG 1/f exponent is fitted over 3–30 Hz with the alpha band left out, a setting
  chosen on the exploration group blind to the ratings; heart-rate change runs from 5 s before the clip
  to its end. Mixed models centre the ratings within each person and take the clip as a fixed effect.
- **A rule before every run.** Every later analysis is labelled exploratory and has its decision rule
  written in its code before it first ran. A change of the model was kept only if it helped on two
  independent sets of seeds; 44 were tested, most did not.
- **Corrected for the number of tests**: of 371 exploratory tests with a p-value, the 26 that survive Holm's correction
  over all of them are the ones to trust.
- **The video is never an input**, nor, at the organisers' request, the eye data
  (gaze and pupil are not aligned with the other signals); no value of a single participant leaves the
  data.

## Start here

| To see | Read |
|---|---|
| The findings, their figures, and the commands that rerun them | [`analysis/reproduce/README.md`](analysis/reproduce/README.md) |
| The model delivered for the held-out participants | [`model/MODEL_CARD.md`](model/MODEL_CARD.md) |
| How much of arousal the clip itself sets | [`stimulus/README.md`](stimulus/README.md) |
| Every result with its rule | [`docs/RESULTS.md`](docs/RESULTS.md) |
| The project told as one story, for the article and the video | [`docs/THREAD.md`](docs/THREAD.md) |
| How the delivered model is built, with its diagram | [`docs/MODEL_ARCHITECTURE.md`](docs/MODEL_ARCHITECTURE.md) |

## Repository layout

```
process.py      entry point for the HABS platform (calls model/predict.py)
model/          the delivered arousal model, its training scripts and its model card
extraction/     reads the recordings: BDF files, trials, 1/f fits, heart, cardiac cleaning, batches
analysis/       one file per question, indexed in analysis/README.md
  representation/  the learned encoders of the model: alignment, predictive member, pre-trained body
  measures/     per-trial measures, the leak-free decoding and the session shift
  hypotheses/   H1 to H3, the replication on FACED, the brain-heart coupling
  readout/      what the model reads: ceiling, clip's part and person's part, crowd
  experiments/  the last tests of the model (27 November), one file each
  reproduce/    four scripts and four figures for the main findings (H1 to H3, the model, the two parts)
  config/       frozen split, settings and cleaning subset (do not edit)
  archive/      closed questions and the work notes, kept so every result stays traceable
stimulus/       the stimulus module: what in a clip carries its arousal
tests/          tests of everything above (python -m pytest)
docs/           RESULTS.md (every result), STATE_OF_THE_ART.md (literature), THREAD.md (the story),
                MODEL_ARCHITECTURE.md (the delivered model)
  starter_kit/  from the organisers: guidelines, dataset paper and description, platform guide,
                a sample recording (P001, day 1) and starting notebooks
```

## Reproduce

```bash
conda create -n cor python=3.12 -y && conda activate cor
pip install -r requirements.txt huggingface_hub       # what the platform installs to run process.py
pip install -r requirements-dev.txt                   # torch, the encoders, the figures, opencv (stimulus/)
pip install --no-deps -r requirements-mantis.txt      # the Mantis encoder, apart (see the file)
python -m pytest                                      # tests/, the stimulus module's included
```

The stimulus module's sound features also need the `ffmpeg` executable (`conda install ffmpeg`).

The data are gated: request access to
[HABSteam/multimodal-eeg-emotion](https://huggingface.co/datasets/HABSteam/multimodal-eeg-emotion),
then `hf auth login`. They are never committed (`data/` and `out/` are git-ignored).

```bash
# per-trial tables of the confirmation participants (downloads, extracts and deletes in batches)
python -m extraction.batch --split analysis/config/split_v1.json --subset confirmation \
    --settings analysis/config/settings_v1.json --clean-subset analysis/config/clean_subset_v1.json \
    --batch 6 --out out/confirmation --data data --workers 3
# the hypotheses H1 to H3 and the replication on FACED, then the figures
python analysis/reproduce/hypotheses.py
python analysis/reproduce/figures.py
```

The model's findings and the files they need: [`analysis/reproduce/README.md`](analysis/reproduce/README.md). Predict on the platform's data:
`habs run --data <data root> --out <out dir>`.

## Limitations

- One person may hold several IDs across the five cohorts, which the split cannot detect.
- The per-trial EEG exponent is noisy (split-half reliability about 0.24), which weakens any
  per-trial link; the H1 effect is small enough that a failed replication is not surprising.
- H3 is not controlled for muscle tension. In an exploratory test of brain-heart coupling, removing
  the EMG removed most of the coupling (`docs/RESULTS.md`, section 6).
- Cardiac cleaning also removes brain activity locked to the heartbeat; it was applied to a subset of
  30 participants.
- The body's link with the clip may partly come from its light and sound, to which the heart and skin
  can respond without emotion; the stimulus module checks this.

## Outlook

A hypothesis, not a result: the person's part likely comes from their own history.
- **Theory**: experience trains the brain to predict, much like a learned model (Seth 2013; Barrett 2017).
- **Evidence**: personal memories strengthen a video's emotion and help predict it (Dudzik et al. 2020);
  a trait changes the brain's response to the same story, in specific networks (Finn et al. 2018).
- **Why our model misses it**: each body reacts in its own way (Lacey; Hoemann et al. 2020), and even how
  one rates arousal depends on how well one feels one's heart (Barrett et al. 2004). A model trained on
  other people learns what all share: the clip's part.
- **Next**: measure that history (traits, heartbeat detection, each clip's familiarity and memories); the
  data hold only age and gender. About half of the person's part is also rating noise.

Sources and links: [`docs/STATE_OF_THE_ART.md`](docs/STATE_OF_THE_ART.md), section 12.

## Data and ethics

Pseudonymised human neurophysiological data, used under the HABS data use agreement: no
re-identification, no redistribution, deletion at the end of the project. This repository holds code,
configuration and aggregate results only; it contains no participant-level data.

## Licence

The code is under the [MIT licence](LICENSE) (Cor Loquitur, 2026). It does not cover:
- the HABS data, used under the HABS data use agreement; the only recordings in this repository are
  the organisers' sample of P001 in `docs/starter_kit/sample/`, part of their starter kit;
- the delivered model files (`model/*.npz`, `*.pkl`, `*.json`), learnt from the HABS data and
  provided for the hackathon's evaluation under that agreement;
- `model/third_party/mantis/`, copied code under its own Apache-2.0 licence;
- the HuBERT-ECG weights (CC BY-NC 4.0, non-commercial), downloaded at run time and never committed.

External data and models used: FACED (Chen et al. 2023, *Scientific Data*), HuBERT-ECG (Coppola et al.
2024), Mantis (Feofanov et al. 2025); BBBD (Madsen et al. 2025) and Pavlov et al. 2022 were tested and
not kept. Full citations in [`model/MODEL_CARD.md`](model/MODEL_CARD.md).

## Team

Cor Loquitur: Wassim Bahmani, Iliane Chikhaoui, Thomas Taalbi.

## Acknowledgements

HABS (Human Augmented Brain Systems) for the dataset and mentoring, and Université Paris-Saclay.
