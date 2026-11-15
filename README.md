# Cor Loquitur — is emotional arousal a joint brain–heart aperiodic state?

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

---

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
| Track 2 — multimodal | TBD | `out/figures/fig3_multimodal.png` |

## Repository layout

```
cor/        extraction library (BDF reading, trials, aperiodic fits, cardiac cleaning, batching)
analysis/   explore.py (blind setting choice), clean_check.py, confirm.py (H1–H3),
            multimodal_explore.py (track 2, exploration only)
config/     frozen split, settings and cleaning subset — do not edit
docs/       state of the art, follow-up tracks, work log, hackathon platform guide
process.py  entry point for the HABS GPU platform
```

## Reproduce

**Environment** (Python ≥ 3.11):

```bash
conda create -n cor python=3.12 -y && conda activate cor
pip install -r requirements.txt huggingface_hub
python -m pytest
```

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

**Exploration tools** (exploration participants only):

```bash
python analysis/explore.py --sessions out/exploration/sessions --out out/exploration/report.csv
python analysis/clean_check.py --data data --pids P067 P119 --out out/exploration/clean_check.csv
python analysis/multimodal_explore.py --pid P067 --day 1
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

## Team

Cor Loquitur — *TBD: names*

## Acknowledgements

HABS (Human Augmented Brain Systems) for the dataset and mentoring, and Université Paris-Saclay.
