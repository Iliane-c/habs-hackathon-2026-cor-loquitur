# Cor Loquitur: is emotional arousal a joint brain–heart state?

**HABS Neuro-AI Hackathon 2026 · Université Paris-Saclay · Multimodal AI track**

About 300 people watched 10-second emotional clips while their EEG, heart, breathing and skin were
recorded, and rated how intense each clip felt (**arousal**, 1–9). Is arousal written in the brain and the
heart, and how much of it can be read for people never seen? Hypotheses were frozen before any result
(after Catrambone et al. 2026).

## Findings

- **Brain and heart move together** beyond what the clip imposes (H3): our most solid result.
- **The brain's direct link with arousal is tiny and does not replicate** (H1 holds in HABS but not in FACED).
- **Arousal is predictable for new people, modestly**: balanced accuracy **0.571** (chance 0.5; video
  identity 0.697; ceiling about 0.75).
- **The body reads the clip's part of arousal**, what everyone feels, far more than the person's own part.

## 1. Hypotheses (tested once, 253 people)

| | Hypothesis | β, change of the EEG 1/f exponent | Decision |
|---|---|---|---|
| H1 | The exponent follows arousal | +0.0049 per point [+0.0014 ; +0.0084], p = 0.007 | Confirmed, small; **absent in FACED** |
| H1b | …more than valence | +0.0008 [−0.0044 ; +0.0059] | Not confirmed |
| H2 | H1 is not a cardiac artefact | +0.0134 [+0.0065 ; +0.0202] after cleaning | Confirmed |
| H3 | Exponent and heart rate covary beyond the clip | +0.0050 per bpm [+0.0029 ; +0.0071], p = 3 × 10⁻⁶ | Confirmed |

![H1 and its cardiac controls, the replication on FACED, and H3 against its null](analysis/reproduce/figures/hypotheses.png)

## 2. The model

The mean of six members (four read signal windows through encoders learnt without ratings, two read
per-trial measures), then recentred per session. Never an input: the video, the eye data, the person's ratings.

![The delivered model: inputs of a trial, six members, combination](analysis/reproduce/figures/architecture_compact.png)

![Balanced accuracy of the model and of its six members, between chance, the video identity and the ceiling](analysis/reproduce/figures/score.png)

**Against the state of the art**: binary arousal for people left out of training (leave-one-subject-out).

| Dataset (people, signals) | Study | Accuracy | F1 | Trivial accuracy* |
|---|---|---|---|---|
| DEAP (32, EEG) | 4 networks, [Kukhilava et al. 2025](https://arxiv.org/abs/2505.18175) | 0.53–0.57 | 0.52–0.57 | 0.59 |
| DEAP (32, EEG) | MAC-ETN, [Yang et al. 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13796520/) | 0.61 | 0.58 | – |
| AMIGOS (40, EEG) | 4 networks, Kukhilava et al. 2025 | 0.56–0.60 | 0.64–0.70 | 0.66 |
| DREAMER (23, EEG) | 4 networks, Kukhilava et al. 2025 | 0.46–0.48 | 0.41–0.47 | 0.52 |
| MAHNOB-HCI (27, EEG) | 4 networks, Kukhilava et al. 2025 | 0.52–0.54 | 0.43–0.49 | 0.34 |
| MAHNOB-HCI (27, EEG) | MAC-ETN, Yang et al. 2026 | 0.63 | 0.63 | – |
| **HABS (215, EEG, heart, breathing, skin)** | **ours** | **0.567** | **0.561** (macro) | 0.571 |

\* Always answering the subject's majority class. Ours also gives **balanced accuracy 0.571** [0.560 ; 0.581]
and **AUC 0.598** [0.582 ; 0.612] within each person, which a constant answer cannot reach (0.5), and beats
chance for **82 %** of the people. The AUC, accuracy, F1 and figures are those of the six models before the
last two steps, smoothing and shrunk recentring (0.574); these two steps change the score by −0.003
[−0.007 ; +0.001]. A person holding two IDs, one in training and one in test, would flatter the score by
at most +0.0004 [−0.005 ; +0.006]. Like most published models, ours does not beat the trivial answer on
plain accuracy: our classes are not exactly equal within a person (ties at the median), and the trivial
answer needs each person's ratings, which a new person does not give. The comparison is indicative
(different data, signals, label thresholds and F1 definitions); higher published scores mostly come from
leaks between trials of a person or a video ([Khan et al. 2025](https://arxiv.org/abs/2508.02417)), which our splits close.

## 3. What it reads

![Each signal and the delivered model on the clip's part and on the person's part of arousal](analysis/reproduce/figures/two_parts.png)

No signal follows the person's part; the model reads the clip's part five times more.

## Method

- **Two groups, never mixed**: 63 participants to explore, 253 to confirm, split before any result.
- **A rule before every run**: a model change was kept by rule only if it helped on two independent sets
  of seeds (62 tested, 3 met it; the others kept are marked as decisions in the model card).

## Read and run

| To see | Open |
|---|---|
| Five notebooks, one per part, run without the gated data: [1 · data and signals](notebooks/01_data_and_signals.ipynb), [2 · brain and heart](notebooks/02_brain_heart_hypotheses.ipynb), [3 · the model](notebooks/03_the_model.ipynb), [4 · performance](notebooks/04_performance.ipynb), [5 · what the model reads](notebooks/05_what_the_model_reads.ipynb) | [`notebooks/`](notebooks) |
| The commands behind each finding | [`analysis/reproduce/README.md`](analysis/reproduce/README.md) |
| The delivered model | [`model/MODEL_CARD.md`](model/MODEL_CARD.md), [`docs/MODEL_ARCHITECTURE.md`](docs/MODEL_ARCHITECTURE.md) |
| Every result with its rule; the literature | [`docs/RESULTS.md`](docs/RESULTS.md), [`docs/STATE_OF_THE_ART.md`](docs/STATE_OF_THE_ART.md) |
| The clip's part and the person's part of a rating | [`stimulus/README.md`](stimulus/README.md) |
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
analysis/    one file per question; reproduce/ reruns the findings. The model imports eight of them:
             decode, threshold, inputs, extras, multimodal, heart_encoder, heart_raw, body_encoders
stimulus/    splits each rating into the clip's part and the person's part
notebooks/   five notebooks, one per part of the project
tests/       python -m pytest (the delivered model, the extraction, H1 to H3)
docs/        results, literature, architecture; starter_kit/ from the organisers
```

## Limitations

- The per-trial EEG exponent is noisy (split-half reliability about 0.24).
- H3 is not controlled for muscle.
- One person may hold several IDs across cohorts; cardiac cleaning ran on 30 participants.

## Data, licence, team

Pseudonymised data used under the HABS data use agreement; the repository holds code and aggregate results
only. Code under the [MIT licence](LICENSE), which does not cover the HABS data, the model files learnt from
them, `model/third_party/mantis/` (Apache-2.0) or the HuBERT-ECG weights (CC BY-NC 4.0). External data and
models (FACED, HuBERT-ECG, Mantis) are cited in [`model/MODEL_CARD.md`](model/MODEL_CARD.md).

**Cor Loquitur**: Wassim Bahmani, Iliane Chikhaoui, Thomas Taalbi. Thanks to HABS and Université Paris-Saclay.
