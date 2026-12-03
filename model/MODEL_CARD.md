# Model card: rated arousal from brain and body (Cor Loquitur)

HABS Neuro-AI Hackathon 2026 · model delivered for the organisers' held-out participants.
Every number below comes from `docs/RESULTS.md` or from the metadata of `model/combined_model.npz`.

## In one paragraph

For each emotional video a participant watched, the model gives the probability that the participant
rated the video **above their own median arousal**. It reads the EEG, the heart (ECG), the breathing,
and the skin conductance recorded during the trial, **never the eyes** (see below) and **never the video**. It is the mean of
six models of different kinds, then corrected for the level of each session. On participants it never
saw, its balanced accuracy is about **0.56–0.57** (chance 0.5). This is in line with the literature on
cross-subject arousal and well below what the video identity alone would give (0.697), for a reason we
measured: the body reads mostly the part of arousal that everyone shares, and only a little of what is
personal.

## Task and output

- **Target**: per participant, a video is "high" if its arousal rating is above the participant's own
  median. Each participant thus has two classes of about equal size, and chance is 0.5 whatever the
  scale a person uses.
- **Metric**: balanced accuracy computed within each participant, then averaged over participants.
- **Output** (`out_dir/predictions.csv`, one row per trial): `participant_id, day, start_marker, video,
  p_high_arousal, high_arousal (p > 0.5), n_signals, model`. `model` names what answered:
  `combined`, or `none` (0.5) for a trial without any of its models.
- **Entry point**: `process.py` (mode `predict`, the default), which calls `model/predict.py`.

## How it works

Six models, averaged:

| Member | Input | Model |
|---|---|---|
| `fusion` | windows of EEG, heart, breathing and skin from 5 s before the video to its end, encoded by an alignment trained on the recordings (contrastive, no rating) | logistic regression on the embeddings, its strength C chosen by an inner cross-validation over whole participants, 5 seeds |
| `body` | the same, with heart read by the frozen HuBERT-ECG and breathing and skin by the frozen Mantis | logistic regression on the embeddings, 5 seeds |
| `logistic` | 22 per-trial measures (skin, heart and breathing changes, EEG aperiodic exponent and offset, theta/alpha/beta oscillations by region, muscle seen in the EEG by region) and the place of the trial in its session | logistic regression |
| `boosting` | the same measures | gradient-boosted trees |
| `jepa` | the windows of `fusion` with heart, breathing and skin read 6 s after the EEG, encoded by encoders trained by joint-embedding prediction on such windows (each signal's embedding predicted from the others, no negatives, 160 epochs, no rating) | logistic regression on the embeddings, 5 seeds |
| `flow` | the windows of `jepa`, encoded by encoders trained by conditional flow matching between the signals (each signal's embedding generated from noise, conditioned on the mean of the others) with the contrastive loss of `fusion` added (160 epochs, no rating) | logistic regression on the embeddings, 5 seeds |

The four members with encoders (`fusion`, `body`, `jepa`, `flow`) summarise each trial by its peak and its
end (in `jepa` and `flow` every window has its body part 6 s late): the mean of the maximum of the
embeddings of the windows moved by 0, +2 and +4 s and of the +4 s one (the body answers late).

The mean of the six probabilities is then, in this order:
1. mixed with that of its neighbouring trials in the session (0.9 / 0.1, neighbours within 120 s);
2. shifted by the median of the session, the shift shrunk by the session's size (K = 32).

Every input is centred within the participant or the session from the recording itself: no rating of
the participant is ever read. Training trials are weighted by how far their rating is from the
participant's median.

**When something is missing**, a trial gets the mean of the models it has: without torch or the encoder
weights (no download), `body` is left out of every trial; a session whose windows cannot be read keeps
`logistic` and `boosting` on its measures; a trial with none of the six gets 0.5. `predictions_summary.json`
says whether the encoders were available and lists the sessions concerned. The fallback models used
before 29 November 2026 (the earlier multimodal model and the two-signal model) are at the git tag `archive-2026-11-29-fallbacks`.

## Training data

- **Who**: the 240 confirmation participants with usable trials (14,849 trials). The alignment also
  saw 518 sessions of recordings, including those of the 63 exploration participants, **without their
  ratings**.
- **Split**: `analysis/config/split_v1.json`, frozen on 11 November 2026, before any result. Exploration and
  confirmation participants never mix in a test.
- **Source**: the `PREPROCESSED` recordings of the HABS dataset.

## Evaluation

The protocol never lets a participant be in both training and test: participants are split into
groups, and each group is predicted by models trained on the others.

| | Balanced accuracy | Source |
|---|---|---|
| Combined model, delivered by its rule (seeds 1–5) | 0.561 [0.550 ; 0.571] | `combined.json` |
| With the later decisions below, before the eye data was withdrawn (seeds 1–5 / 6–10) | 0.568 / 0.571 | `representation.py stack --position` |
| Four models, no eye data (seeds 1–5 / 6–10) | 0.570 / 0.572 | `no_eyes.json`, `no_eyes_new.json` |
| With the fifth model `jepa`, no eye data (seeds 1–5 / 6–10) | 0.567 / 0.565 | the same |
| The same with `jepa` read 6 s later (seeds 1–5 / 6–10; C of `fusion` at 1) | 0.571 / 0.569 | `members_loo.json`, `members_loo_new.json` |
| The same with the muscle seen in the EEG among the measures (seeds 1–5 / 6–10) | 0.572 / 0.572 | `out/emg_test/emg_member.json` (test 54) |
| Six models, with `flow`, `jepa` and `flow` on the peak-end summary, before smoothing and shrunk recentring (seeds 1–5) | 0.574 [0.563 ; 0.585] | `analysis/reproduce.py delivered_figures` |
| **Delivered now**, with smoothing and shrunk recentring as `model/combined.py` runs them (seeds 1–5; −0.003 [−0.007 ; +0.001] against the row above) | **0.571** [0.560 ; 0.581] | `analysis/readout.py postprocess_score` |
| Reference: the video identity (never an input) | 0.697 [0.683 ; 0.710] | section 7 of `docs/RESULTS.md` |
| Ceiling of a perfect predictor of the reliable part of a rating | about 0.75 [0.73 ; 0.76] | `analysis/readout.py ceiling` |

The rule to deliver a change was written before each test: the gain had to be positive with an interval
excluding zero on seeds 1 to 5 **and** on five new seeds 6 to 10. The combined model met it (+0.008 and
+0.010 over the previous model). Sixty-two changes were tested this way: a summary in section 8 of `docs/RESULTS.md`, every result
with its rule in `analysis/archive/journal/RESULTATS_MODELE_DETAIL.md` (git tag `archive-2026-11-28`).

**Changes delivered by decision, without meeting the rule** (none was shown to help: every interval
includes zero; the expected performance stays that of the combined model):

| Since | Change | Seeds 1–5 | Seeds 6–10 |
|---|---|---|---|
| 20 Nov | training trials weighted by distance to the median | +0.002 [−0.005 ; +0.008] | +0.005 [−0.002 ; +0.012] |
| 21 Nov | place of the trial in its session | +0.002 [−0.004 ; +0.007] | +0.005 [−0.001 ; +0.011] |
| 21 Nov | session shift shrunk by its size (K = 32) | −0.001 [−0.002 ; −0.000] | +0.002 [−0.001 ; +0.005] |
| 21 Nov | smoothing with neighbouring trials | 0.000 [−0.004 ; +0.003] | +0.004 [−0.000 ; +0.007] |
| 22 Nov | peak-end summary of the embeddings | +0.002 [−0.005 ; +0.008] | +0.002 [−0.005 ; +0.010] |
| 24 Nov | fifth model `jepa` (joint-embedding prediction, 160 epochs) | +0.001 [−0.004 ; +0.006] | +0.000 [−0.005 ; +0.006] |
| 25 Nov | the same `jepa`, kept once the eye data was withdrawn | −0.003 [−0.008 ; +0.002] | **−0.007 [−0.012 ; −0.002]** |
| 27 Nov | `jepa` with the body read 6 s after the EEG (five minus the four others) | +0.001 [−0.005 ; +0.007] | −0.003 [−0.008 ; +0.002] |
| 27 Nov | C of the `fusion` regression chosen by inner cross-validation (0.3, 0.1, 0.1, 0.1, 0.1 in the test; 1.0, 1.0, 0.3, 0.1, 0.3 in the weights retrained on 29 Nov) | +0.002 [−0.000 ; +0.004] | −0.001 [−0.003 ; +0.001] |
| 28 Nov | the muscle seen in the EEG (mean log10 power 30–45 Hz during the video, frontal, central, posterior) among the measures of `logistic` and `boosting` (test 54, `analysis/experiments/emg_member.py`, git tag `archive-2026-11-29`); it reads neither part of the rating more: clip's part −0.001 [−0.023 ; +0.023], person's part +0.005 [−0.014 ; +0.024] | +0.001 [−0.003 ; +0.005] | +0.003 [−0.001 ; +0.008] |
| 30 Nov | the peak-end summary read by `jepa` and `flow` too (test 61, `representation.py stack --peak-end`); kept by the author's decision, its rule not met | +0.002 [−0.004 ; +0.007] | +0.003 [−0.002 ; +0.008] |
| 30 Nov | sixth model `flow` (conditional flow matching plus the loss of `fusion`, test 60, `analysis/representation.py`); its rule was not met on seeds 1–5, so seeds 6–10 were not run | +0.003 [−0.002 ; +0.008] | not run |

## What the model reads, and why it stops at 0.57

Three analyses, each with its rule written before the run (`docs/RESULTS.md`, 23–24 November), rerun
without the eye data on 25 November (`analysis/reproduce.py model_findings`; the verdicts do not change):

- **The ceiling.** About half of the variance of a participant's rating is reliable (ratings of two
  sibling videos of the same theme correlate at 0.53 across days). The video identity explains 34 % of
  the variance; the model 4 % (5 % for the model delivered on 1 December).
- **The clip's part or the person's part?** Split into the clip's part (the mean rating of the video among
  the other participants) and the person's part (their own deviation from it), the model's prediction
  correlates 0.26 with the clip's part and 0.06 with the person's part (seeds 1–5; 0.25 and 0.07 on seeds
  6–10). **The body reads mostly what the content makes everyone feel**, as do the skin and breathing
  signals alone ([`analysis/figures/two_parts.png`](../analysis/figures/two_parts.png)).
- **Is readability a trait?** How closely a person's ratings follow the model was not stable from one
  day to the next (−0.18 [−0.42 ; +0.07], 57 participants; replication on 17 exploration participants
  +0.44 [−0.07 ; +0.80]). With a few dozen trials per session, a modest stability cannot be shown or
  excluded (`readability.py`, git tag `archive-2026-12-03`).

## Limitations

- **Where the held-out recordings are.** They are in neither `PREPROCESSED` nor `CURATED` of the public
  dataset. Since 24 November the model looks for a session in `PREPROCESSED`, then `CURATED`, then any
  folder under the data root (`extraction/signals.py`) and logs where it found it (`data_sources`). Recordings
  that are raw (`CURATED`) rather than cleaned would differ from what the model was trained on.
- **Trials without signal** (outside the released recording segment) get 0.5.
- **The encoder weights are downloaded at run time** from Hugging Face; without network access the model
  runs without `body`, the most useful member.
- **Small gains.** The decisions above were not shown to help; the real performance on new people may
  be closer to 0.56. Without the eye data, the fifth model `jepa` lowered the cross-validated score, by an
  amount whose interval excluded zero on seeds 6 to 10. Read 6 s later it no longer does, but neither it
  nor any other member is shown to help: left out one at a time, no member changes the score with an
  interval excluding zero (`analysis/experiments/members_loo.py`, git tag `archive-2026-11-28`); the body is the most useful (+0.006 on both series). The sixth model `flow` (test 60) and the peak-end summary in `jepa` and `flow` (test 61) did not meet
  their rules either (+0.003, and +0.002 / +0.003).
- **The clip's part may include physical properties of the videos** (brightness, sound) to which the
  heart and the skin can respond without emotion. An earlier analysis of the clips' image and sound suggested that body
  responses survive these properties (git tag `archive-2026-12-01-stimulus`).
- **Cohorts.** One person may hold several IDs across the five cohorts, which the split cannot detect.
  Its largest effect was bounded: giving the model the predicted person's own other day gains
  +0.0004 [−0.005 ; +0.006] (`duplicate_bound.py`, git tag `archive-2026-12-03`), so such a leak is negligible.

## No eye data (since 25 November 2026)

The organisers announced that the gaze and pupil recordings are aligned neither with the other signals nor
with the video timestamps, and asked teams not to use them. Five measures were removed from every model
that read them: `pupil`, `blink_n_video`, `sacc_n_video`, `sacc_amp_video`, `gaze_disp_video`. The
`logistic` and `boosting` members of the combined model and the regression on the measures of the
fallback of that time (`model/fusion_model.npz`, git tag `archive-2026-11-29-fallbacks`) were refitted without them (`model/reweight_combined.py --no-eyes`, git tag `archive-2026-11-29`);
the embedding members never read the eyes. The trials scored in the cross-validation stay those chosen
before the announcement, so the numbers above remain comparable.

## Run and reproduce

Predict (same contract as the platform):

```bash
habs run --data <data root> --out <out dir>                      # the held-out participants
COR_PREDICT_PIDS=P001,P002 habs run --data ./data --out ./out   # chosen participants instead
```

Train the delivered model (the script documents its inputs; the extraction is in
`analysis/README.md`):

```bash
python -m model.train_combined --sessions out/confirmation --split analysis/config/split_v1.json \
    --extra out/exploration_v2 --heart-encoder out/ecg_emb --heart-weights out/hubert_ecg \
    --body-encoder out/mantis --rule out/confirmation/combined.json out/confirmation/combined_new.json
```

`train_combined` applies every change of the table above in one pass (weights, place, peak-end, `jepa` read
6 s later, no eye data, C of the fusion, EMG, `flow`, peak-end for `jepa` and `flow`).

## Licences and citations

- **Pre-trained encoders** (weights downloaded at run time, never in the repository):
  - HuBERT-ECG: Coppola et al. 2024, medRxiv, doi:10.1101/2024.11.14.24317328; weights
    `Edoardo-BS/hubert-ecg-base`, **CC BY-NC 4.0 (non-commercial)**.
  - Mantis: Feofanov et al. 2025, arXiv:2502.15637; weights `paris-noah/Mantis-8M`, Apache-2.0;
    architecture copied in `model/third_party/mantis`.
- **External datasets** used in the analyses, not in the delivered model:
  - FACED: Chen et al. 2023, *Scientific Data* 10, 740, doi:10.1038/s41597-023-02650-w (replication of H1).
  - BBBD: Madsen, Kuppa, Parra 2025, bioRxiv, doi:10.1101/2025.04.29.651259; Zenodo
    doi:10.5281/zenodo.19241964, CC-BY-4.0 (tested in the alignment, not kept).
  - Pavlov et al. 2022, *Scientific Data*, doi:10.1038/s41597-022-01414-2; OpenNeuro ds003838, CC0
    (tested in the alignment, not kept).
- **HABS data**: used under the HABS data use agreement. The model files hold no participant data.
- **This code**: MIT licence (`LICENSE`, Cor Loquitur 2026); the model files are not covered by it.
