# Architecture of the delivered arousal model

This document describes the model submitted on 7 December 2026 end to end: what it reads, how each of its
six members turns a trial into a probability, how these probabilities are combined, and what answers when
it cannot run. The model card, with the figures and the licences, is
[`model/MODEL_CARD.md`](../model/MODEL_CARD.md); the prediction code is in [`model/`](../model/).

![Architecture of the delivered model](../analysis/reproduce/figures/architecture.png)

*The diagram is drawn by `python analysis/reproduce/architecture.py`, which also writes a condensed version
for the report, [`architecture_compact.png`](../analysis/reproduce/figures/architecture_compact.png):*

![Condensed architecture](../analysis/reproduce/figures/architecture_compact.png)

## What the model predicts

For each trial (a 10 s video watched by one person), the model gives `p_high_arousal`, the probability that
the person rated this video **above their own median arousal**. Above 0.5, the answer is "high arousal".
Performance is measured as balanced accuracy per participant, and chance is 0.5.

The target is relative to each person, because two people do not use the 1 to 9 scale the same way. The
model **never** reads the ratings of the person it predicts.

## 1 · Inputs of a trial

Two kinds of input, both taken from the recordings of the session:

| Input | Content | Code |
|---|---|---|
| **Trial window** | from 5 s before the start of the video to its end (15 s): EEG band power (one value per second), ECG, breathing and skin conductance (EDA) | `analysis/representation/inputs.py` (`trial_windows`), `model/fusion.py` |
| **Per-trial measures** | 22 measures: changes of the skin, heart and breathing during the video, EEG 1/f exponent and offset, theta, alpha and beta oscillations by region, muscle seen in the EEG by region, plus the place of the trial in the session | `extraction/extract.py`, `extraction/extra.py`, `model/combined.py` (`place`) |

All inputs are centred within the person or within the session, from the recording alone. The model uses
neither the video nor the eye data: the organisers announced that gaze and pupil are not aligned with the
other signals.

## 2 · The six members

Each member gives its own probability of high arousal. Three members learn a representation of the
signals, and two read the per-trial measures.

### `fusion` (inspired by CLIP\*): alignment across signals

1. **The encoders.** Four small three-layer convolutional networks, one per signal (EEG, heart,
   breathing, skin). Each turns a window into a 32-dimensional vector of norm 1.
2. **Training, without any rating.** On 518 sessions, including those of the exploration participants,
   contrastive learning brings together the vectors of the four signals of the same window and pushes
   apart those of other windows. The encoders thus learn what brain and body share at a given moment.
3. **The peak-end summary.** The body responds a few seconds late. Each trial is therefore encoded on its
   window and on windows moved by +2 and +4 s. The summary is the mean of the maximum of these vectors and
   of the vector moved by +4 s.
4. **The regression.** The 4 × 32 dimensions are z-scored within each person, then fed to a two-class
   logistic regression, where each training trial weighs by the distance of its rating from the person's
   median. Its regularisation C is chosen by an inner cross-validation over whole people (0.3 for one
   copy, 0.1 for the other four).
5. **Five copies**, trained with different seeds; their mean is the member's probability.

### `body`: the body read by pre-trained encoders

The same construction as `fusion`, but the heart is read by **HuBERT-ECG** (Coppola et al. 2024), and
breathing and skin by **Mantis** (Feofanov et al. 2025). These two models, pre-trained on large signal
datasets, stay frozen; their weights are downloaded from Hugging Face at prediction time. It is the most
useful member: removing it loses about 0.006 on both seed series.

### predictive (inspired by JEPA\*\*): prediction across signals

Called `jepa` in the code and in `model/combined_model.npz`. It borrows JEPA's principle (predicting a
representation, against a moving-average target, without negatives) but is not the model of the paper:
I-JEPA predicts masked parts of one image from the rest, while this member predicts one signal from the
others, with small convolutional encoders instead of Vision Transformers.

1. **The encoders** are trained by prediction in representation space (JEPA): the vector of one signal is
   predicted from the mean of the vectors of the others, and the target is a smoothed copy of the encoder
   (exponential moving average). There are no negative examples, and no ratings.
2. **The lag.** Heart, breathing and skin are read **6 s after** the EEG, in training as in prediction, to
   follow the slow response of the body (`analysis/representation/inputs.py`, `lagged_windows`).
3. **The regression**, weighted the same way, over five copies, on the peak-end summary of the windows
   (as `fusion`; since 30 November 2026, by the author's decision: test 61, rule not met, +0.002 and +0.003).

This member was delivered by the author's decision, without meeting the project's rule (see below).

### generative: flow matching across signals

Called `flow` in the code and in `model/combined_model.npz` (`analysis/representation/flow.py`, test 60).
The same encoders, windows and 6 s lag as `jepa`; only the training objective changes:

1. **Conditional flow matching** (Lipman et al. 2023): for each signal, a small network learns to carry
   Gaussian noise to that signal's vector, guided by the mean of the vectors of the other signals. The
   encoders learn through that guide what describes the distribution of the other signals.
2. **The contrastive loss of `fusion`** is added with weight 1, so the encoders also get a direct
   signal. No ratings.
3. **The regression**, weighted the same way, over five copies, on the peak-end summary of the windows.

This sixth member was delivered on 30 November 2026 by the author's decision. Its test did not meet the
rule: +0.003 [−0.002 ; +0.008] over the five others on seeds 1 to 5; seeds 6 to 10 were not run.

### `logistic` and `boosting`: the per-trial measures

The 22 measures and the place in the session are fed to a **logistic regression** (`logistic`) and to
**gradient-boosted decision trees** (`boosting`), both with the same trial weighting. The two members read
the same measures, which makes them partly redundant.

## 3 · The combination

1. **The mean** of the six probabilities.
2. **Smoothing with neighbours.** The ratings of two consecutive trials are slightly correlated (0.118):
   each probability becomes 0.9 × its own + 0.1 × the mean of the previous and next trials, if they are
   less than 120 s apart.
3. **Recentring.** Each probability is first centred on the person's median, then moved towards the
   median of its session, this shift being shrunk for small sessions by a factor n / (n + 32) for a
   session of n trials:
   `p − (person's median − 0.5) − n / (n + 32) × (session's median − person's median)`.
   Since the target is each person's median, about half of their trials should be "high".

The result is `p_high_arousal`, written to `predictions.csv`.

## 4 · When something is missing

A trial gets the mean of the models it has (`combined` in the `model` column):

1. if torch is missing or the pre-trained weights cannot be downloaded, `body` is left out of every trial;
2. if a session's windows cannot be read, its trials keep `logistic` and `boosting` on their measures;
3. a trial with none of the six gets 0.5 (**`none`**).

The fallback models used before 29 November 2026 (the earlier multimodal model and a two-signal model,
heart and skin) are at the git tag `archive-2026-11-29-fallbacks`.

## Training

- **Data**: the 240 confirmation participants with usable trials (14,849 rated trials). The split between
  exploration and confirmation participants was frozen on 11 November 2026, before any result.
- **Who sees the ratings**: the encoders learn without any rating; only the regressions, the trees and the
  choice of C see them.
- **Weighting**: each training trial weighs |rating − median of the person's ratings|, scaled to a mean of
  1. A trial rated at the median, ambiguous, weighs nothing.
- **Commands**, in order: section "Run and reproduce" of `model/MODEL_CARD.md`.

## Performance

Measured on people never seen in training: participants are split into groups, and each group is predicted
by models trained on the others.

| | Balanced accuracy |
|---|---|
| Chance | 0.500 |
| **Delivered model**, six members, smoothing and shrunk recentring (seeds 1 to 5; `analysis/readout/postprocess_score.py`) | **0.571** |
| The same before smoothing and shrunk recentring (`analysis/reproduce/delivered_figures.py`) | 0.574 |
| Knowing the video (reference, never an input) | 0.697 |
| Ceiling of a perfect predictor of the reliable part of a rating | about 0.75 |

The model mostly reads **the clip's part**, what the video makes everyone feel (+0.20 [+0.15 ; +0.25]
standard deviation per rating point), five times more than the person's own part (+0.04 [+0.02 ; +0.06];
`analysis/reproduce/two_parts.py`). The details are in the notebook
[5 · What the model reads](../notebooks/05_what_the_model_reads.ipynb).

## How the architecture was chosen

Each change was tested with a rule written before the computation: the gain had to be positive, with an
interval excluding zero, on seeds 1 to 5 **and** on five new seeds 6 to 10. Of 62 changes tested, three met
the rule: alignment on more recordings, the mean of five seeds, and the combined model. The other elements
of the architecture (trial weighting, place in the session, smoothing, shrunk recentring, peak-end summary,
the predictive member, the 6 s lag, the choice of C, the muscle among the measures) were delivered by the author's decision, without showing a
gain: their intervals contain zero. They are listed with their differences in `model/MODEL_CARD.md`, and
all tests in section 8 of [`docs/RESULTS.md`](RESULTS.md).

## Where each part lives in the code

| Part | File |
|---|---|
| Platform entry point | `process.py` → `model/predict.py` |
| Windows, lag | `analysis/representation/inputs.py` |
| Fusion encoders (prediction in numpy, without torch) | `model/fusion.py` |
| Pre-trained body encoders | `model/body.py`, `model/third_party/mantis` |
| Combination, smoothing, recentring | `model/combined.py` |
| Training, every decision in one pass | `model/train_combined.py` |
| Model files | `model/combined_model.npz`, `model/combined_boosting.pkl` |

## References

\* **CLIP**: Radford, A., Kim, J. W., Hallacy, C., et al. (2021). *Learning Transferable Visual Models From
Natural Language Supervision*. ICML 2021.

\*\* **JEPA**: Assran, M., Duval, Q., Misra, I., et al. (2023). *Self-Supervised Learning from Images with a
Joint-Embedding Predictive Architecture*. CVPR 2023.
