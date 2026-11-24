# Cor Loquitur : is emotional arousal a joint brain-heart aperiodic state?

**HABS Neuro-AI Hackathon 2026 · Université Paris-Saclay · Multimodal AI track**

> Does emotional arousal change the aperiodic (1/f) activity of the brain, and does it do so
> jointly with the heart?

We test, at the scale of ~300 participants and single 10-s video trials, whether the EEG
aperiodic exponent tracks rated arousal within each person, whether this survives the control
of cardiac artefacts, and whether it covaries with the cardiac response beyond what the video
itself imposes. The project is framed as a **test and extension** of Catrambone et al. (2026,
IEEE TBME), who reported enhanced heart-to-brain aperiodic coupling during emotional videos in
27 adults. We add trial-by-trial arousal ratings, the arousal–valence distinction, an explicit
control of cardiac leakage into the EEG, and a sample about ten times larger.

**Start here**

| To see | Read |
|---|---|
| The arousal model's four findings, its figures, and the one command that reruns them | [`reproduce/README.md`](reproduce/README.md) |
| The model delivered for the held-out participants: inputs, training, evaluation, limits | [`deliver/MODEL_CARD.md`](deliver/MODEL_CARD.md) |
| How much of arousal the clip itself sets (stimulus module) | [`stimulus/README.md`](stimulus/README.md) |
| Every result, with its rule written before its run (in French) | [`docs/RESULTATS.md`](docs/RESULTATS.md) |

---

## Why this question

How the question was reached, from the dataset and the literature to the hypotheses, and how its answers led to the stimulus module.

```mermaid
flowchart TB
    subgraph START["1 · The starting point"]
        direction TB
        A1["Hackathon track<br/>multimodal AI"]
        A2["HABS dataset<br/>brain + heart + body<br/>while watching emotional videos"]
    end

    subgraph KNOW["2 · What the literature says"]
        direction TB
        B1["Arousal = intensity of emotion<br/>driven by the autonomic system<br/>that also drives the heart"]
        B2["Under the EEG oscillations lies<br/>a 1/f background whose slope<br/>tracks brain state (sleep, anaesthesia)"]
        B3["The heart's rhythm has<br/>1/f dynamics too;<br/>brain and heart interact"]
    end

    subgraph GAP["3 · Where we come in"]
        direction TB
        C1["Catrambone et al. 2026:<br/>1/f brain-heart links<br/>under emotion"]
        C2["Our contribution: test it on 253 people,<br/>rules fixed in advance,<br/>replication on another dataset"]
    end

    subgraph LIM["4 · What the data allow"]
        direction TB
        D1["10-s trials: ~13 heartbeats,<br/>too few for the heart's 1/f<br/>→ use heart-rate change"]
        D2["253 people held back<br/>for a single confirmatory test"]
    end

    Q["5 · THE QUESTION<br/>Does emotional arousal jointly change<br/>the brain's 1/f background and the heart?<br/>H1 brain follows arousal · H2 not a cardiac artefact · H3 brain and heart covary"]

    subgraph NEXT["6 · What the answers raised"]
        direction TB
        E1["Brain and heart covary (H3),<br/>but signals predict arousal poorly<br/>while knowing the clip does well"]
        E2["New question (stimulus module):<br/>how much of arousal is set by the clip,<br/>and what do sensors add?"]
    end

    START --> KNOW --> GAP --> LIM --> Q --> NEXT
```

## The project at a glance

From the question to the message. Numbers and their meaning are in `docs/RESULTATS.md` (team analyses) and [`stimulus/README.md`](stimulus/README.md) (the stimulus module).

```mermaid
flowchart TB
    QU["QUESTION<br/>Does emotional arousal jointly change<br/>the brain's 1/f background and the heart?"]

    subgraph DATA["DATA · HABS, 10-s video trials"]
        direction TB
        D1["Brain<br/>EEG 1/f exponent"]
        D2["Body<br/>heart, skin,<br/>breathing, pupil"]
        D3["Ratings<br/>arousal, valence"]
        D4["Split frozen before testing<br/>63 explore · 253 confirm"]
    end

    subgraph CONF["CONFIRMATORY · written 11 Nov, run once on 253 people"]
        direction TB
        H1["H1 · exponent follows arousal<br/>yes, but small and fragile"]
        H2["H2 · not an artefact of the heart's<br/>electrical field · confirmed"]
        H3["H3 · exponent and heart rate move together<br/>most solid result"]
    end

    subgraph EXP["EXPLORATORY · rule before each run, Holm over all tests"]
        direction TB
        E1["Replication on FACED<br/>H1 not found"]
        E2["Multimodal AI<br/>predicts arousal at 0.57<br/>knowing the clip: 0.70"]
        E3["stimulus module<br/>clip content predicts arousal (0.66–0.78);<br/>body follows the clip, nothing the person"]
    end

    MSG["MESSAGE<br/>1 · Brain and heart move together beyond the video.<br/>2 · The direct link with rated arousal is small and does not replicate.<br/>3 · Sensors read what the clip sets, not what the person adds:<br/>that is why multimodal AI plateaus."]

    QU --> DATA --> CONF --> EXP --> MSG
```

## Hypotheses (frozen on 2026-11-11, before any confirmatory result)

| | Hypothesis | Decision rule |
|---|---|---|
| H1 | The EEG exponent of a video varies with rated arousal, within each person | 95 % CI of the within-person effect excludes 0 |
| H1b | …more than with valence | CI of \|β arousal\| − \|β valence\| above 0 |
| H2 | The H1 effect survives the control of cardiac artefacts | Same sign and CI excluding 0 in both controls (cleaned subset; leak and heart-rate covariates) |
| H3 | EEG exponent and cardiac response covary beyond the video watched | CI excluding 0 **and** above the "same video, other person" null (p < 0.05) |

Any analysis added after the confirmatory run is labelled exploratory.
Amendments made before the run are dated in the commit history.

## Design

- **Data.** HABS multimodal EEG emotion dataset (PREPROCESSED): 64-channel EEG at 1 kHz with
  ECG, skin conductance, respiration and eye-tracking, recorded while participants watched
  10-s emotional clips and rated arousal and valence (1–9).
- **Exploration / confirmation split.** Participants are split once, per cohort
  (`config/split_v1.json`): 63 for exploration (all tuning), 253 for confirmation, analysed
  **once** with frozen code and settings.
- **EEG measure.** Censored log-log regression over 3–30 Hz (alpha 7–14 Hz excluded), mean over
  electrodes; chosen on the exploration set **blind to the ratings**, by split-half reliability
  (`config/settings_v1.json`).
- **Cardiac measures.** R-peak detection and RR acceptance rules; heart-rate change from the 5 s
  before to the 10 s of the video.
- **Cardiac leakage.** Heartbeat-locked template subtraction on a random cohort-stratified subset
  of 30 confirmation participants (`config/clean_subset_v1.json`).
- **Statistics.** Linear mixed models with ratings centred per participant, video as a fixed
  effect, EMG proxy, trial order and cohort as covariates; BIC Bayes factors; permutation null
  for H3.

## Results

*To be completed after the confirmatory run.* Each result below is produced by one command
(see "Reproduce").

| | Result | Figure |
|---|---|---|
| H1 / H1b | TBD | `out/figures/fig2_h1.png` |
| H2 | TBD | `out/figures/fig4_cardiac_leak.png` |
| H3 | TBD | TBD |
| Track 2 — multimodal | Balanced accuracy 0.570 / 0.571 on participants never seen (chance 0.5, video identity 0.697, ceiling about 0.75); the body reads the arousal everyone shares (r = 0.25), little of the personal part (r = 0.06) | [`reproduce/figures/`](reproduce/README.md) |

## Repository layout

```
process.py  entry point for the HABS platform (calls deliver/predict.py)
deliver/    the delivered arousal model, its training scripts and its model card
reproduce/  one script and two figures for the main findings on the model
analysis/   one file per question, indexed in analysis/README.md
stimulus/   the stimulus module: how much of arousal the clip sets
cor/        extraction library (BDF reading, trials, aperiodic fits, cardiac cleaning, batching)
config/     frozen split, settings and cleaning subset (do not edit)
tests/      tests of everything above (python -m pytest)
archive/    scripts of closed questions, kept with their tests so every result stays traceable
docs/       RESULTATS.md (every result), ETAT_DE_L_ART.md (literature), journal/ (work notes)
```

## Reproduce

**Environment** (Python ≥ 3.11):

```bash
conda create -n cor python=3.12 -y && conda activate cor
pip install -r requirements.txt huggingface_hub
pip install -r requirements-dev.txt                  # torch, the pre-trained encoders, the figures
pip install --no-deps -r requirements-mantis.txt     # the Mantis encoder, apart (see the file)
python -m pytest
```

`requirements.txt` is what the platform installs to run `process.py`; the two others are for training
and analysis only.

**Main findings on the arousal model:** see [`reproduce/README.md`](reproduce/README.md).

**Data access.** Request access to
[HABSteam/multimodal-eeg-emotion](https://huggingface.co/datasets/HABSteam/multimodal-eeg-emotion)
(gated, data use agreement), then `hf auth login`. The data are never committed (`data/` and
`out/` are git-ignored) and must be deleted at the end of the project.

**Extraction of the confirmation set** (downloads, extracts and deletes raw files in batches):

```bash
python -m cor.batch --split config/split_v1.json --subset confirmation \
    --settings config/settings_v1.json --clean-subset config/clean_subset_v1.json \
    --batch 6 --out out/confirmation --data data --workers 3
```

**Confirmatory tests (run once):**

```bash
python analysis/confirm.py --sessions out/confirmation --split config/split_v1.json \
    --out out/confirmation/results.json
```

**Exploration tools** (exploration participants only; archived, see [`archive/README.md`](archive/README.md)):

```bash
python archive/analysis/explore.py --sessions out/exploration/sessions --out out/exploration/report.csv
python archive/analysis/clean_check.py --data data --pids P067 P119 --out out/exploration/clean_check.csv
python archive/analysis/multimodal_explore.py --pid P067 --day 1
```

## Known limitations

- The split mixes the 5 cohorts, while one person may hold several IDs across cohorts.
- Cardiac cleaning also removes brain activity locked to the heartbeat (heartbeat-evoked
  potential).
- Sessions stored at 998 or 999 Hz are excluded (about 2 %).
- Split-half reliability of the per-trial exponent is low (~0.24 after EMG correction), which
  attenuates any per-trial association.

## Data and ethics

Pseudonymised human neurophysiological data, used under the HABS data use agreement: no
re-identification, no redistribution, deletion at the end of the project. This repository holds
code, configuration and aggregate results only; it contains no participant-level data.

## Licence

The code is under the [MIT licence](LICENSE) (Cor Loquitur, 2026). It does not cover:
- the HABS data, used under the HABS data use agreement and never in this repository;
- the delivered model files (`deliver/*.npz`, `*.pkl`, `*.json`), learnt from the HABS data and
  provided for the hackathon's evaluation under that agreement;
- `deliver/third_party/mantis/`, copied code under its own Apache-2.0 licence;
- the HuBERT-ECG weights (CC BY-NC 4.0, non-commercial), downloaded at run time and never committed.

## Team

Cor Loquitur — *TBD: names*

## Acknowledgements

HABS (Human Augmented Brain Systems) for the dataset and mentoring, and Université Paris-Saclay.
