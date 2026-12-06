# Cor Loquitur: physiology reads the clip's arousal more than the person's

**HABS Neuro-AI Hackathon 2026 · Université Paris-Saclay · Multimodal AI track**

Wearables and affective computing systems claim to read how intensely a person feels from their physiology,
but whether they read the person or merely the stimulus is rarely tested. We ask whether the intensity of an
emotion (**arousal**) is written in the brain and the heart, and how much of it can be read in a person never
seen before. On the HABS dataset (316 people, 10-s emotional clips rated 1 to 9, EEG, ECG, breathing, skin
conductance), we froze four hypotheses before any result and tested them once on 253 people held out until then.

## Findings

- **Brain and heart move together**, beyond what the clip imposes and in a way specific to each person (H3):
  our most solid result.
- **The slope of the brain's spectrum follows arousal only faintly** (H1): tiny, no stronger than for
  valence, and absent from an independent dataset (FACED).
- **A six-member model reads arousal in people never seen, modestly**: balanced accuracy **0.574**
  (chance 0.5; video identity 0.697; ceiling about 0.75).
- **Body signals and the model mostly read the clip's part** of a rating, what the clip makes everyone feel;
  no single signal reads the person's part, and the model only faintly.

## Question

Beneath its oscillations, the EEG spectrum holds an aperiodic 1/f^χ component whose exponent χ is often read
as the balance between excitation and inhibition: a flatter spectrum usually goes with higher arousal, across
states (wakefulness, sleep, anaesthesia). Within one state, the only trial-by-trial test, on 28 people, found
the opposite (Borah et al. 2025), and in 27 adults the heartbeat drives the aperiodic EEG, more so during
emotional videos (Catrambone et al. 2026). We test this link on about ten times more people, controlling its two
pitfalls: the heart's electrical field leaking into the EEG, and the content of the video, shared by all viewers.
Since brain and heart read arousal only weakly, we then widen the question to the whole body and ask what sets
the limit, by splitting each rating into a **clip's part**, shared by everyone who watched that clip, and a
**person's part**, what they add to it.

## Methods

- **Two groups, never mixed**: 63 people to choose the settings, 253 to confirm, split before any result.
  The video explains 31.6 % of the variance of raw arousal ratings, the person's mean level 8.7 %, the rest
  (59.7 %) is each person's own reaction and rating noise. Gaze and pupil are excluded at the organisers'
  request, except the pupil in the clip/person analysis, whose rule names it.
- **Per-trial measures**: the aperiodic exponent of the Welch spectrum of each 10-s clip (3–30 Hz, alpha left
  out, mean over electrodes), chosen blind to the ratings by split-half reliability; heart-rate change, during
  the clip minus the 5 s before. In 30 people the heart's field was removed from the EEG.
- **Hypotheses**, frozen on 11 November 2026 with their code and tested once: linear mixed models with a slope
  per person, the video as a fixed effect, muscle power, rank in the session and cohort as covariates.
- **Prediction**: whether each rating is above the person's median, scored by balanced accuracy on folds of
  whole people (215 people, 10,247 trials, five seeds). A change was kept only if its gain excluded zero on
  two independent sets of seeds: of 62 tested, 3 met the rule, 12 others were kept by decision.
- **Every analysis after 11 November is exploratory** and has its rule written before its first run.

## Results

### The hypotheses (253 people, tested once)

| | Hypothesis | β, change of the EEG 1/f exponent | Decision |
|---|---|---|---|
| H1 | The exponent follows arousal within each person | +0.0049 per point [+0.0014 ; +0.0084], p = 0.007, BF01 = 3.2 | Confirmed, tiny; **absent in FACED** (−0.0004, 123 people) |
| H1b | …more than valence | +0.0008 [−0.0044 ; +0.0059] | Not confirmed |
| H2 | H1 is not a cardiac artefact | +0.0134 [+0.0065 ; +0.0202] after cleaning; +0.0061 with cardiac covariates | Confirmed |
| H3 | Exponent and heart rate covary beyond the clip | +0.0050 per bpm [+0.0029 ; +0.0071], p = 3 × 10⁻⁶, BF01 = 0.004 | Confirmed, personal (beats the "same video, other person" control, p = 0.005) |

A more intense clip goes with a slightly *steeper* spectrum, as in Borah et al. (2025), unlike the
between-state pattern.

![H1 and its cardiac controls, the replication on FACED, and H3 against its null](analysis/figures/hypotheses.png)

### Prediction in people never seen

The model averages six members: four read 15-s windows of the four signals through encoders learnt without any
rating (contrastive alignment, frozen HuBERT-ECG and Mantis, prediction of one signal from the others, flow
matching), two read 22 per-trial measures. Their mean is smoothed with neighbouring trials and recentred per
session. It never reads the video, the eyes, or any rating of the person it predicts.

![The delivered model: inputs of a trial, six members, combination](analysis/figures/architecture_compact.png)

![Balanced accuracy of the six members and the model, between chance, the video identity and the ceiling](analysis/figures/score.png)

The signals alone, in a plain regression, reach 0.535. The model reaches **0.574** [0.563 ; 0.585]; smoothing
and recentring, the last two steps, change it by −0.003 (0.571 as delivered). The identity of the video alone
gives **0.697**, and a perfect predictor of the reliable part of a rating about **0.75**: two clips of a theme
are rated alike across days (r = 0.53), so about half of a rating is reliable. The clip's mean rating explains
34 % of the variance of centred ratings; the model, 5 %.

| Dataset (people, signals) | Study | Accuracy | F1 | Trivial accuracy* |
|---|---|---|---|---|
| DEAP (32, EEG) | 4 networks, [Kukhilava et al. 2025](https://arxiv.org/abs/2505.18175) | 0.53–0.57 | 0.52–0.57 | 0.59 |
| DEAP (32, EEG) | MAC-ETN, [Yang et al. 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13796520/) | 0.61 | 0.58 | – |
| AMIGOS (40, EEG) | 4 networks, Kukhilava et al. 2025 | 0.56–0.60 | 0.64–0.70 | 0.66 |
| DREAMER (23, EEG) | 4 networks, Kukhilava et al. 2025 | 0.46–0.48 | 0.41–0.47 | 0.52 |
| MAHNOB-HCI (27, EEG) | 4 networks, Kukhilava et al. 2025 | 0.52–0.54 | 0.43–0.49 | 0.34 |
| MAHNOB-HCI (27, EEG) | MAC-ETN, Yang et al. 2026 | 0.63 | 0.63 | – |
| **HABS (215, EEG, heart, breathing, skin)** | **ours** | **0.567** | **0.561** (macro) | 0.571 |

\* Always answering the person's majority class. Like most published models, ours does not beat it on plain
accuracy, but its balanced accuracy and AUC (0.598 [0.582 ; 0.612]) are above what a constant answer can reach,
and it beats chance for 82 % of the people. Higher published scores mostly come from leaks between trials
([Khan et al. 2025](https://arxiv.org/abs/2508.02417)), which our folds close. The comparison is indicative
(different data, signals, label thresholds and F1 definitions).

### What reads which part

![Each signal and the model on the clip's part and on the person's part of arousal](analysis/figures/two_parts.png)

Skin conductance (+0.060 SD per rating point), breathing rate (+0.041) and breathing amplitude (−0.040) follow
the clip's part. **No signal follows the person's part**, and the exponent follows neither. The model reads the
clip's part (+0.20 [+0.15 ; +0.25]) about five times more than the person's (+0.04 [+0.02 ; +0.06]). The
brain–heart coupling of H3, although personal, does not carry the person's part (an equivalence test bounds that
link below r = 0.03).

## Discussion

The slope of the brain's spectrum reads almost nothing of arousal; the only truly personal link is the
co-movement of brain and heart (H3). The model's limit is not a flaw: the reliable part of a rating is mostly
what the clip makes everyone feel, and that is what body signals and the model read. A decoder that does not
report the video-identity reference may mistake recognising the clip for reading the emotion; we propose to
report this budget: **chance 0.5, physiology 0.57, video 0.70, ceiling 0.75**. FACED may differ through power
(3,444 trials against 15,333; difference p = 0.058) and design (the same 28 long clips for everyone). Next: the
person's part may come from their history (memories, heartbeat perception, familiarity with the clip), and the
exponent flattens with valence in both datasets, which remains to be confirmed.

## Read and run

| To see | Open |
|---|---|
| Two notebooks, run without the gated data: [1 · data, signals and the brain–heart hypotheses](notebooks/01_data_and_hypotheses.ipynb), [2 · the model, its score and what it reads](notebooks/02_the_model.ipynb) | [`notebooks/`](notebooks) |
| The commands behind each finding | [`analysis/README.md`](analysis/README.md) |
| The delivered model | [`model/MODEL_CARD.md`](model/MODEL_CARD.md), [`docs/MODEL_ARCHITECTURE.md`](docs/MODEL_ARCHITECTURE.md) |
| Every result with its rule; the literature | [`docs/RESULTS.md`](docs/RESULTS.md), [`docs/STATE_OF_THE_ART.md`](docs/STATE_OF_THE_ART.md) |
| What the clip itself carries (content, sound, CLIP), by Iliane | [`stimulus/README.md`](stimulus/README.md) |
| The organisers' guidelines and dataset description | [`docs/starter_kit/`](docs/starter_kit) |

```bash
pip install -r requirements.txt -r requirements-dev.txt   # Python 3.12
python -m pytest
```

The data are gated ([HABSteam/multimodal-eeg-emotion](https://huggingface.co/datasets/HABSteam/multimodal-eeg-emotion))
and never committed. On the platform, `process.py` predicts the held-out participants.

```
process.py   entry point of the platform (calls model/predict.py)
model/       the delivered model, its training and its card
extraction/  reads the recordings
analysis/    one file per part (hypotheses, representation, measures, readout), each a set of commands;
             reproduce.py reruns the findings. The model imports measures.py and representation.py
stimulus/    what the clip carries and which signal follows which part (Q1 to Q4)
notebooks/   two notebooks: the data and the hypotheses, then the model
tests/       python -m pytest (the delivered model, the extraction, H1 to H3, the stimulus)
docs/        results, literature, architecture; starter_kit/ from the organisers
```

## Data, licence, team

Pseudonymised data used under the HABS data use agreement (no re-identification, no redistribution); the
repository holds code and aggregate results only. Code under the [MIT licence](LICENSE), which does not cover the
HABS data, the model files learnt from them, `model/third_party/mantis/` (Apache-2.0) or the HuBERT-ECG weights
(CC BY-NC 4.0). External data and models (FACED, HuBERT-ECG, Mantis) are cited in
[`model/MODEL_CARD.md`](model/MODEL_CARD.md).

**Cor Loquitur**: Wassim Bahmani, Iliane Chikhaoui, Thomas Taalbi. Thanks to HABS, Université Paris-Saclay and Microsoft, partner of the hackathon.
