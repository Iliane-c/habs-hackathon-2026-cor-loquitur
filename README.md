# Cor Loquitur: is emotional arousal a joint brain–heart state?

**HABS Neuro-AI Hackathon 2026 · Université Paris-Saclay · Multimodal AI track**

About 300 people watched 10-second emotional clips while their EEG, heart, breathing and skin were
recorded, and rated how intense each clip felt (**arousal**, 1–9). Is arousal written in the brain and the
heart, and how much of it can be read for people never seen? Hypotheses were frozen before any result
(after Catrambone et al. 2026).

## Findings

- **Brain and heart move together** beyond what the clip imposes (H3): our most solid result.
- **The brain's direct link with arousal is tiny and does not replicate** (H1 holds in HABS but not in FACED).
- **Arousal is predictable for new people, modestly**: balanced accuracy **0.574** (chance 0.5; video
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

## 3. What it reads

![Each signal and the delivered model on the clip's part and on the person's part of arousal](analysis/reproduce/figures/two_parts.png)

No signal follows the person's part; the model reads the clip's part five times more.

## Method

- **Two groups, never mixed**: 63 participants to explore, 253 to confirm, split before any result.
- **A rule before every run**: a model change was kept by rule only if it helped on two independent sets
  of seeds (61 tested, 3 met it; the others kept are marked as decisions in the model card).

## Read and run

| To see | Open |
|---|---|
| The project in five notebooks, without the data | [`notebooks/`](notebooks) |
| The commands behind each finding | [`analysis/reproduce/README.md`](analysis/reproduce/README.md) |
| The delivered model | [`model/MODEL_CARD.md`](model/MODEL_CARD.md), [`docs/MODEL_ARCHITECTURE.md`](docs/MODEL_ARCHITECTURE.md) |
| Every result with its rule; the literature | [`docs/RESULTS.md`](docs/RESULTS.md), [`docs/STATE_OF_THE_ART.md`](docs/STATE_OF_THE_ART.md) |
| The clips | [`stimulus/README.md`](stimulus/README.md) |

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
analysis/    one file per question; reproduce/ reruns the findings
stimulus/    what in a clip carries its arousal
notebooks/   five notebooks on aggregate results
tests/       python -m pytest
docs/        results, literature, architecture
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
