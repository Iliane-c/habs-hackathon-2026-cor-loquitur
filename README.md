# Cor Loquitur: is emotional arousal a joint brain–heart state?

**HABS Neuro-AI Hackathon 2026 · Université Paris-Saclay · Multimodal AI track**

About 300 people watched 10-second emotional clips while their EEG, heart, breathing and skin were
recorded, and rated how intense each clip felt (**arousal**, 1–9). **Is felt arousal written in the brain
and the heart, and how much of it can be read?** We test it (hypotheses frozen before any result, after
Catrambone et al. 2026, on ten times more people), then measure how much a model can read for people
never seen, and what sets the limit.

## Findings

- **Brain and heart move together**, beyond what the clip imposes (H3): our most solid result.
- **The brain's direct link with arousal is tiny and does not replicate** (H1 holds in HABS, survives the
  cardiac controls, but is absent from the independent FACED dataset).
- **Arousal can be predicted for new people, modestly**: balanced accuracy **0.57** (chance 0.5). Knowing
  which clip was shown gives 0.70; a perfect predictor of the reliable part of a rating, about 0.75.
- **Why it stops there: the body reads the clip's part of arousal**, what the clip makes everyone feel,
  far more than the person's own part. What the clip shows predicts its intensity (r = 0.66,
  [`stimulus/`](stimulus/README.md)), and 20 viewers' bodies averaged rate a clip at r = 0.56 (exploratory).

![Balanced accuracy of the model and of its five members, between chance, the video identity and the ceiling](analysis/reproduce/figures/score.png)

*Figure 1. The model and its five members on people never seen in training (mean of five seeds). The
video identity is a reference, never an input.*

![The delivered model: inputs of a trial, five members, combination](analysis/reproduce/figures/architecture_compact.png)

*The delivered model; full diagram in [`docs/MODEL_ARCHITECTURE.md`](docs/MODEL_ARCHITECTURE.md).*

| | Hypothesis (tested once, 253 people) | Result: β, change of the EEG 1/f exponent | Decision |
|---|---|---|---|
| H1 | The exponent follows arousal | +0.0049 per point [+0.0014 ; +0.0084], p = 0.007 | Confirmed, small; **absent in FACED** (−0.0004 [−0.0053 ; +0.0046]) |
| H1b | …more than valence | difference +0.0008 [−0.0044 ; +0.0059] | Not confirmed |
| H2 | H1 is not a cardiac artefact | after cleaning +0.0134 [+0.0065 ; +0.0202] | Confirmed |
| H3 | Exponent and heart rate covary beyond the clip | +0.0050 per bpm [+0.0029 ; +0.0071], p = 3 × 10⁻⁶ | Confirmed |

![H1 and its cardiac controls, the replication on FACED, and H3 against its null](analysis/reproduce/figures/hypotheses.png)

*Figure 2. H1 before and after cardiac cleaning; H1 in FACED; H3 within a person (blue) against one
person's brain paired with another viewer's heart (grey).*

![Each signal and the delivered model on the clip's part and on the person's part of arousal](analysis/reproduce/figures/two_parts.png)

*Figure 3. Each signal and the model on the clip's part and the person's part of the rating, within each
person. No signal follows the person's part; the model reads the clip's part five times more.*

## How we worked

- **Two groups, never mixed**: 63 participants to explore, 253 to confirm, split once before any result.
- **A rule before every run**, written in the script's docstring; a change of the model was kept only if
  it helped on two independent sets of seeds (44 tested). Of 371 exploratory tests, 26 survive Holm.
- **Never an input**: the video, and the eye data (misaligned, at the organisers' request).

## Read and run

| To see | Open |
|---|---|
| The project in five notebooks, without the data | [`notebooks/`](notebooks) (1 data · 2 hypotheses · 3 model · 4 what it reads · 5 clips) |
| The commands that rerun each finding | [`analysis/reproduce/README.md`](analysis/reproduce/README.md) |
| The delivered model | [`model/MODEL_CARD.md`](model/MODEL_CARD.md), [`docs/MODEL_ARCHITECTURE.md`](docs/MODEL_ARCHITECTURE.md) |
| Every result with its rule; the literature | [`docs/RESULTS.md`](docs/RESULTS.md), [`docs/STATE_OF_THE_ART.md`](docs/STATE_OF_THE_ART.md) |
| The project as one story, for the article and the video | [`docs/THREAD.md`](docs/THREAD.md) |

```bash
pip install -r requirements.txt -r requirements-dev.txt   # Python 3.12; Mantis apart: requirements-mantis.txt
python -m pytest
```

The data are gated ([HABSteam/multimodal-eeg-emotion](https://huggingface.co/datasets/HABSteam/multimodal-eeg-emotion))
and never committed. On the platform, `process.py` predicts the held-out participants.

```
process.py   entry point of the HABS platform (calls model/predict.py)
model/       the delivered model, its training scripts and its card
extraction/  reads the recordings: trials, 1/f fits, heart, cardiac cleaning
analysis/    one file per question (analysis/README.md); reproduce/ reruns the findings
stimulus/    what in a clip carries its arousal
notebooks/   the five notebooks and the aggregate results they read
tests/       python -m pytest
docs/        results, literature, architecture; starter_kit/ from the organisers
```

## Limitations

- The per-trial EEG exponent is noisy (split-half reliability about 0.24); a small H1 failing to
  replicate is not surprising.
- H3 is not controlled for muscle: in an exploratory test, removing the EMG removed most of the coupling.
- One person may hold several IDs across the five cohorts; cardiac cleaning ran on 30 participants.
- **Outlook** (a hypothesis): the person's part likely comes from their history (memories, interoception),
  which the data, with only age and gender, cannot measure ([`docs/STATE_OF_THE_ART.md`](docs/STATE_OF_THE_ART.md), section 12).

## Data, licence, team

Pseudonymised data used under the HABS data use agreement; this repository holds code, configuration and
aggregate results only (plus the organisers' P001 sample in `docs/starter_kit/sample/`). The code is under
the [MIT licence](LICENSE); it does not cover the HABS data, the model files learnt from them,
`model/third_party/mantis/` (Apache-2.0) or the HuBERT-ECG weights (CC BY-NC 4.0, downloaded at run time).
External data and models: FACED (Chen et al. 2023), HuBERT-ECG (Coppola et al. 2024), Mantis (Feofanov et
al. 2025); citations in [`model/MODEL_CARD.md`](model/MODEL_CARD.md).

**Cor Loquitur**: Wassim Bahmani, Iliane Chikhaoui, Thomas Taalbi. Thanks to HABS (Human Augmented Brain
Systems) for the dataset and mentoring, and to Université Paris-Saclay.
