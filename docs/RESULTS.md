# Results in figures (11 to 25 November 2026)

This document gathers the important figures of the result files of `out/confirmation/` and `out/faced/`,
which stay out of the repository. It holds aggregate values only: no value of a single participant,
session or trial.

Each result is given with its decision rule, written before the computation; the main README and
`analysis/reproduce/README.md` give the essentials.

How to read it:
- **Confirmatory**: H1 to H3, tested only once on 11/11, code frozen at commit `faa3815`.
- **Exploratory**: everything else, run afterwards. Each script wrote its decision rule before looking at
  the result, but these analyses remain exploratory.
- Intervals are 95 % confidence intervals. "CI" = confidence interval.
- Unless stated otherwise, an exponent coefficient β is the change of the EEG exponent per rating point,
  within each person.

## 1. The data used

| | Value | Interpretation |
|---|---| --- |
| Confirmation participants | 253 (63 others in exploration) | The hypotheses are tested on a group never looked at during exploration |
| Confirmation sessions extracted | 418 of 425 (7 excluded: recorded at 998 or 999 Hz) | Almost all sessions are usable |
| Sessions cleaned of the cardiac artefact | 50 (30 participants) | The H2 control rests on a subgroup: its conclusion holds for these 30 people |
| Trials excluded by the cardiac rules | 1,307 trials, 20 sessions | Trials with an unreadable heart are removed before H3, by a rule set in advance |
| Variance of the arousal rating | 8.7 % between people, 31.6 % due to the video, 59.7 % residual | A third of the rated intensity is set by the video; 60 % depends on the moment (the person facing this video, that day, and rating noise) |
| Variance of the valence rating | 1.7 % between people, 72.8 % due to the video, 25.4 % residual | How pleasant a video is nearly reaches consensus: it is mostly the video that sets it |
| Videos | 252 in the confirmation set | Almost all the videos of the dataset are represented |

## 2. Confirmatory results (H1 to H3)

| Hypothesis | Estimate | 95 % CI | p | Trials / people | Decision | Interpretation |
|---|---|---|---|---|---| --- |
| **H1**: the exponent follows rated arousal, within each person | β = +0.0049 | [+0.0014 ; +0.0084] | 0.007 | 15,333 / 241 | **Confirmed** | When a person rates a clip more intense than usual, their EEG spectrum becomes very slightly steeper. Real but tiny, and fragile (BF01 = 3.2 leans towards no effect) |
| H1, effect of valence (same model) | β = −0.0041 | [−0.0078 ; −0.0005] | 0.027 | 15,333 / 241 | — | The more pleasant the clip, the flatter the spectrum: the exponent also follows pleasantness |
| **H1b**: more with arousal than with valence | difference = +0.0008 | [−0.0044 ; +0.0059] | — | 15,333 / 241 | **Not confirmed** | The exponent is not a specific marker of intensity: it reacts as much to pleasantness |
| **H2a**: H1 on the cleaned sessions, before cleaning | β = +0.0141 | [+0.0053 ; +0.0230] | 0.002 | 1,831 / 30 | — | On the sessions where the heart leaks most into the EEG, the effect exists before cleaning… |
| **H2a**: H1 on the cleaned sessions, after cleaning | β = +0.0134 | [+0.0065 ; +0.0202] | 0.0001 | 1,831 / 30 | — | … and stays the same after: it does not come from the heart's electrical field |
| **H2b**: H1 with cardiac leakage and heart rate as covariates | β = +0.0061 | [+0.0025 ; +0.0098] | 0.001 | 14,011 / 229 | — | Even accounting for leakage and heart rate, the effect stays: H1 is not a cardiac artefact |
| **H2** (both controls) | | | | | **Confirmed** | H1 survives both controls of the cardiac artefact |
| H2c: 20 least contaminated electrodes | not feasible | | | | the tables keep only averages per region | Control impossible with these tables, to cite as a limitation |
| **H3**: the exponent and the cardiac response covary | β = +0.0050 per bpm | [+0.0029 ; +0.0071] | 3 × 10⁻⁶ | 19,160 / 242 | — | When a person's heart speeds up during a clip, their exponent rises with it. The most solid result (BF01 = 0.004: about 250 times more compatible with an effect) |
| H3, "same video, other person" control (200 permutations) | β = +0.0044 | | 0.005 | 19,160 / 242 | — | Pairing one person's brain with the heart of another who saw the same clip gives a weaker link: the coupling is personal, not only caused by the video |
| **H3** (both conditions) | | | | | **Confirmed** | Brain–heart coupling is established |

Bayes factors (BF01, smaller = more in favour of the effect):
- H1: BF01 = 3.2, hence slightly in favour of no effect, despite p = 0.007;
- H2a after cleaning: 0.03;
- H3: 0.004.

Size of the H1 effect: +0.0107 exponent units per standard deviation of person-centred arousal,
CI [+0.0030 ; +0.0184]. It is a small effect.

Power and type S and M errors (Gelman and Carlin, `analysis/hypotheses/multiplicity.py`, git tag `archive-2026-11-29`):

| | Assumed true effect | Power | Expected exaggeration | Interpretation |
|---|---|---|---| --- |
| H1 | equal to the estimate | 0.78 | ×1.14 | If the true effect equals the estimate, we had a 78 % chance of seeing it, and the estimate is barely inflated |
| H1 | half the estimate | 0.27 | ×1.89 | If it is twice smaller, we had only a 27 % chance of seeing it, and the estimate would be inflated about 1.9 times |
| H1 | a quarter of the estimate | 0.10 | ×3.57 | If it is four times smaller, the detection was mostly luck |
| H3 | equal to the estimate | 0.997 | ×1.00 | H3 was almost certain to be detected: its estimate is reliable |
| H3 | half the estimate | 0.65 | ×1.24 | Even twice smaller, H3 would often still be detected |

## 3. Replication of H1 on FACED (exploratory)

FACED: Chen et al. 2023, *Scientific Data* 10, 740, doi:10.1038/s41597-023-02650-w; Synapse syn50614194;
BIDS copy NEMAR nm000112 (CC-BY-4.0). Model run only once on 12/11, same measure and same model as H1.

| | Estimate | 95 % CI | p | Interpretation |
|---|---|---|---| --- |
| FACED, arousal (123 people, 3,444 trials) | β = −0.0004 | [−0.0053 ; +0.0046] | 0.88 | On another dataset (other people, videos, hardware), the arousal effect disappears |
| FACED, arousal, standardised | −0.0007 | [−0.0095 ; +0.0082] | | Same conclusion in comparable units |
| HABS, arousal, standardised | +0.0107 | [+0.0030 ; +0.0184] | | Reminder of the effect in HABS, in the same units |
| FACED, valence | β = −0.0052 | [−0.0095 ; −0.0009] | 0.018 | The valence effect is found again, with the same sign as in HABS: it may be the more general one |
| HABS and FACED combined | +0.0058 | [−0.00002 ; +0.0116] | 0.051 | The two datasets together: the effect is at the edge of significance |
| HABS − FACED difference | z = −1.89 | | 0.058 | The two datasets are not clearly incompatible: with such a small effect, a failed replication is expected fairly often |

**Decision written in advance: "inconsistent".** H1 is not found in FACED. The valence effect, however,
has the same sign in both datasets. No region of FACED shows an arousal effect (frontal, central,
posterior, first 10 s: all CIs contain 0).

## 4. Robustness of H1 and H3 (exploratory)

| Question | H1 (β of arousal) | H3 (β of heart rate) | Interpretation |
|---|---|---| --- |
| Without control (reminder) | +0.0049 [+0.0014 ; +0.0084] | +0.0050 [+0.0029 ; +0.0071] | Starting point of the controls |
| With breathing as a covariate | +0.0054 [+0.0019 ; +0.0090] | +0.0046 [+0.0025 ; +0.0068] | Breathing explains neither H1 nor H3 |
| With oscillations (theta, alpha, beta) | +0.0048 [+0.0014 ; +0.0082] | +0.0054 [+0.0034 ; +0.0075] | Classic oscillations explain nothing: it is indeed the slope of the background that matters |
| With the FOOOF method instead of the frozen regression | +0.0049 [+0.0016 ; +0.0083] | | Another way of computing the slope gives the same result |
| Exponent before the video (the link cannot be a reaction there) | −0.0012 [−0.0041 ; +0.0018] | | Before the clip, nothing: the link is a reaction to the clip, not a pre-existing state |
| Exponent during minus before the video | +0.0057 [+0.0020 ; +0.0094] | | The change from before the clip also follows arousal |
| Exponent during, adjusted for the one before | +0.0052 [+0.0019 ; +0.0085] | | Even accounting for the state before, the effect stays |
| Placebo: rating of the previous trial | −0.0025 [−0.0055 ; +0.0006] | | The previous clip's rating predicts nothing: it is not a slow drift |
| Placebo: rating of the next trial | +0.0008 [−0.0023 ; +0.0039] | | The next clip's rating predicts nothing: it is not a rating habit |
| Rating of the trial, with both neighbours | +0.0059 [+0.0020 ; +0.0098] | | The effect does belong to the rating of the clip watched |
| Squared arousal (extreme ratings) | +0.0006 [−0.0006 ; +0.0017] | | No effect specific to extreme ratings: the link is roughly linear |
| Extra slope for unpleasant videos | +0.0009 [−0.0050 ; +0.0069] | | The link is no different for unpleasant clips |
| Heterogeneity across the 5 cohorts | p = 0.35 | p = 0.37 | The 5 cohorts give compatible results |
| Interaction with recording day | −0.0010 [−0.0059 ; +0.0040] | +0.0004 [−0.0023 ; +0.0032] | The link does not change from one recording day to the next |
| Cleaned sessions, before / after | | +0.0042 [−0.0024 ; +0.0107] / +0.0034 [−0.0031 ; +0.0098] (2,440 trials) | Too few cleaned trials to conclude on H3 in this subgroup |
| Interaction with cardiac leakage | | −0.0005 [−0.0024 ; +0.0013] | The amount of cardiac leakage does not change H3 |
| H3 extrapolated to zero leakage | | +0.0057 [+0.0025 ; +0.0088] | Without any leakage, H3 would be the same |
| Low / high leakage sessions | | +0.0060 [+0.0034 ; +0.0085] / +0.0061 [+0.0031 ; +0.0091] | H3 is identical in barely and heavily contaminated sessions |
| Link at the video level (one mean per video) | | −0.0002 [−0.0090 ; +0.0087] | Clips that speed up hearts on average do not steepen spectra on average: the coupling plays out in each person's fluctuations |

Key points:
- H1 holds with all controls. It does not exist before the video, and does not follow the rating of
  neighbouring trials.
- H3 does not depend on cardiac leakage, but does not exist at the video level. On the cleaned sessions,
  there are too few trials to conclude.

By region, H1 gives: frontal +0.0058 [+0.0018 ; +0.0097], central +0.0045 [+0.0009 ; +0.0081],
posterior +0.0047 [+0.0012 ; +0.0082].

## 5. The exponent beyond body signals (exploratory)

Coefficients in rating points per standard deviation of the signal (person-centred), video fixed effect.

| Signal | Arousal, alone | Arousal, with all signals | Valence, alone | Interpretation |
|---|---|---|---| --- |
| **EEG exponent** | +0.052 [+0.023 ; +0.081] | **+0.085 [+0.051 ; +0.120]** | −0.026 [−0.048 ; −0.005] | The exponent carries information on intensity that the body lacks; it stands out even better once the body is accounted for |
| Skin conductance | +0.036 [+0.004 ; +0.068] | +0.030 [−0.004 ; +0.065] | −0.037 [−0.061 ; −0.012] | The skin follows intensity a little, but adds almost nothing once the other signals are accounted for |
| Heart rate | −0.013 [−0.043 ; +0.018] | −0.018 [−0.053 ; +0.017] | +0.020 [−0.003 ; +0.043] | Heart rate does not follow the rating within a person |
| Breathing rate | +0.019 [−0.010 ; +0.048] | +0.027 [−0.007 ; +0.061] | +0.024 [+0.003 ; +0.046] | Breathing does not follow intensity, but follows pleasantness a little |
| Breathing amplitude | +0.007 [−0.023 ; +0.036] | −0.018 [−0.052 ; +0.016] | +0.019 [−0.003 ; +0.041] | Breathing amplitude adds nothing |

The exponent's gain beyond the body (10,536 trials) survives Holm correction over all tests (p = 1.5 × 10⁻⁶).
Gain by region: frontal +0.091, central +0.072, posterior +0.079. Re-run without the pupil on 3 December
(`analysis/measures/multimodal.py`); with it, the gain was +0.087 on 10,429 trials.

**At the video level** (one mean per video), it is skin conductance (+0.066 [+0.043 ; +0.088]) and
breathing rate (+0.051 [+0.033 ; +0.068]) that follow arousal, not the exponent (−0.010
[−0.029 ; +0.009]).

Breathing does not follow arousal within people (rate +0.026 [−0.012 ; +0.064]).

## 6. Brain–heart coupling (exploratory)

| Analysis | Result | Interpretation |
|---|---| --- |
| The brain predicts the heart (out-of-sample R², 14,004 trials, 229 people) | R² = 0.050; across-video control p = 0.01 | In people never seen, the brain predicts 5 % of heart-rate changes: little, but above chance |
| The heart predicts the brain | R² = 0.003; control p = 0.01 | In the other direction, almost nothing (0.3 %) |
| Brain → heart minus heart → brain | +0.047 [+0.036 ; +0.059] | Information flows better from brain to heart than the reverse |
| Does brain → heart coupling change with arousal? | R² higher by +0.021 [+0.004 ; +0.039] for high-arousal trials | The link is a little stronger when the emotion is intense |
| The same, without muscle (EMG removed on both sides) | R² = 0.008 and 0.013; direction: −0.005 [−0.011 ; +0.001]; arousal: CI contains 0 | Once muscle tension is removed, most of it disappears: the "coupling" went mostly through the muscles, visible in the EEG and acting on the heart |
| Contrastive brain–heart alignment (414 sessions, AUC of finding the right window) | raw 0.615; cleaned 0.616; other person 0.503 | The model finds the right body window in 61.5 % of cases (chance: 50 %), and not in another person |
| The same, with breathing alone | 0.908 | Breathing alone reaches 0.908: it dominates brain–body synchrony |
| The same, after removing muscle and breathing | 0.535 [0.531 ; 0.540]: some coupling remains | Without muscle or breathing, a small coupling remains |
| Heartbeat-evoked potential against arousal (20,625 trials, 251 people) | −0.041 [−0.108 ; +0.027]: no effect, neither in the controls nor by region | The heartbeat-evoked potential does not follow emotion |
| Candia-Rivera's SDG model (40 tests per family, 20,878 trials, 251 people) | no test survives Holm, even within its family | The literature's model shows nothing here |
| 1/f exponents of brain and heart, between people (241 people) | β = −0.157 [−0.266 ; −0.037], r = −0.15 | People with a steeper brain spectrum have a slightly flatter cardiac spectrum |
| The same, from one day to the next | +0.050 [−0.108 ; +0.226] | This link is not stable from one day to the next: fragile |
| The same, per 3-min block, and their link with arousal | interaction +0.010 [−0.030 ; +0.051] | The two slopes do not get closer when the emotion is intense |

Key points:
- The brain predicts the heart a little, beyond the video, but most of it goes through muscle.
- The HEP and the SDG model show nothing (their extraction: git tag `archive-2026-11-29-extraction`).

**Does the brain–heart co-movement carry the person's part?** (`analysis/hypotheses/coupling_personal.py`, git tag `archive-2026-11-29`,
rule written before the computation on 25/11). H3 trials (13,940, 229 people). Per person: exponent e and
cardiac change h in z; co-movement e×h. Coefficient of e×h on the personal part, in rating points:

| Model | Personal part | Clip's part |
|---|---|---|
| A: e, h, e×h | −0.007 [−0.058 ; +0.045] | −0.004 [−0.046 ; +0.036] |
| B: A + muscle and muscle×h | −0.002 [−0.054 ; +0.049] | −0.005 [−0.050 ; +0.037] |

**Verdict: not shown.** Trials where brain and heart move together do not have a higher personal part.
The project's only personal link (H3) therefore does not read the personal part of arousal. Limitation,
written in advance: the per-trial exponent is noisy (reliability ≈ 0.24), so a null here is weak evidence.

**Equivalence test** (`analysis/hypotheses/coupling_equivalence.py`, git tag `archive-2026-11-29`, rule written before the computation on
25/11). Bound: r = 0.058, what the delivered model reads of the personal part (`components.py`, 24/11).
Standardised slope of e×h, 90 % interval: A −0.004 [−0.029 ; +0.020]; B −0.001 [−0.027 ; +0.023].

**Verdict: met.** The co-movement carries less of the personal part than the model reads; if it exists,
its effect is below 0.03. Limitations: the bound was set after seeing the intervals of the previous test
(but it is a figure from 24/11); it holds for the co-movement measured per trial, which is noisy.

## 7. Predicting the rated arousal of people never seen (exploratory)

Balanced accuracy (0.5 = chance), logistic regression, folds made of whole people and whole videos,
permutation null. Re-run on 3 December without the eye data (`analysis/measures/decode.py`): the body is
heart, skin and breathing, without the pupil, and the eye-movement row is gone.

| Signals | Balanced accuracy | AUC | Interpretation |
|---|---|---| --- |
| Heart and skin | 0.527 [0.516 ; 0.536] | 0.536 | The best single signal does barely better than a coin toss |
| The whole body | 0.528 [0.518 ; 0.537] | 0.536 | The whole body brings no more than heart and skin |
| Exponent and offset | 0.506 [0.497 ; 0.515] | 0.508 | The exponent alone predicts nothing in an unknown person |
| Band power | 0.519 [0.511 ; 0.527] | 0.524 | Classic frequency bands, almost nothing |
| The whole EEG | 0.519 [0.510 ; 0.529] | 0.523 | The whole EEG, almost nothing |
| All signals | 0.535 [0.524 ; 0.545] | 0.544 | Putting everything together barely helps: we reach the ceiling of these signals |
| **Knowing the video only** | **0.698 [0.685 ; 0.711]** | **0.772** | Knowing which video was watched does much better than all the sensors: intensity is largely set by the video |

- A careless protocol (folds mixing people, without grouping) inflates the EEG from 0.519 to 0.541, and
  "all signals" from 0.535 to 0.547.
- The video row is scored, like "all signals", on the 10,536 trials where every signal exists (folds mixing
  people, the video being known); on the 10,302 trials of the run with the eyes it gave 0.697 [0.683 ; 0.710].
- No prediction test survives Holm correction.

## 8. The multimodal model and the delivered model (exploratory)

Balanced accuracy on the same 10,247 trials (215 people), folds of whole people; two values separated by
"/": seeds 1 to 5, then seeds 6 to 10. The details of the first 44 changes tested, each with its rule
written before the computation, are in `analysis/archive/journal/RESULTATS_MODELE_DETAIL.md` (in French);
their code in `analysis/archive/analysis/stack_variants.py` (both at the git tag `archive-2026-11-28`).

### 8.1 How the delivered model was built

| Step | Date | Balanced accuracy | Why delivered |
|---|---|---|---|
| Multimodal (brain, heart, breathing, skin) | 12/11 | 0.536 [0.526 ; 0.546] | |
| Two signals (heart and skin): the fallback | 13/11 | 0.526 [0.516 ; 0.536] | backup model until 29/11 (git tag `archive-2026-11-29-fallbacks`) |
| Alignment on more recordings, mean of five seeds | 13/11 | 0.554 | rule met (+0.012 then +0.009) |
| Mean with the regression on the measures, rating order | 14/11 | 0.559 [0.549 ; 0.569] | team decision |
| Combined model: four models of different kinds, including the body read by pre-trained encoders, then recentring per session | 19/11 | 0.561 [0.550 ; 0.571] | rule met on both series (+0.008 and +0.010) |
| Weighted trials, place in the session, shrunk recentring, smoothing with neighbours, peak-end summary | 20-22/11 | 0.568 / 0.571 | author's decisions, no rule met |
| Fifth member, predictive (JEPA-inspired) | 24/11 | difference +0.001 / +0.000 | author's decision |
| Without eye data, four members | 25/11 | 0.570 / 0.572 | organisers' request |
| Five members, without the eyes | 25/11 | 0.567 / 0.565 | without the eyes, the predictive member lowers the score: −0.003 [−0.008 ; +0.002] / −0.007 [−0.012 ; −0.002] |
| The predictive member reads the body 6 s after the brain, fusion C chosen | 27/11 | 0.571 / 0.569 (C at 1) | author's decisions, no rule met (8.2, tests 45 to 53) |
| The muscle seen in the EEG among the measures | 28/11 | 0.572 / 0.572 | author's decision, no rule met (8.2, test 54) |
| Sixth member `flow` (conditional flow matching with the loss of `fusion`) | 30/11 | difference +0.003 [−0.002 ; +0.008] (seeds 1–5) | author's decision, no rule met (8.2, test 60) |
| `jepa` and `flow` read the peak-end summary too | 01/12 | 0.574 [0.563 ; 0.585] (seeds 1–5) | author's decision, no rule met (8.2, test 61: +0.002 / +0.003) |
| **Delivered, as `model/combined.py` runs it: the mean smoothed with its neighbours, the session shift shrunk** (`analysis/readout/postprocess_score.py`) | 03/12 | **0.571** [0.560 ; 0.581] (seeds 1–5); minus the row above −0.003 [−0.007 ; +0.001] (smoothing −0.003, shrinking −0.001) | descriptive, no rule: both steps kept since 21/11 |

Taken alone: the brain (learned encoder) reaches 0.518, the body 0.534, the per-trial measures 0.539. The
body carries most of what is predictable.

### 8.2 The 62 changes tested

Three meet their rule: alignment on more recordings (+0.012 [+0.001 ; +0.023]), the mean of five seeds
(+0.009 [+0.004 ; +0.014]) and the combined model. The pre-trained body alone met it once against a
reference changed afterwards, but not on five new seeds (+0.009 [−0.002 ; +0.020]). The others:

| Family | Changes | Result |
|---|---|---|
| Encoders and pre-training | encoders trained with the ratings, power per electrode, external datasets (BBBD, Pavlov et al. 2022), longer or cross-person alignment, per-modality objective, modality dropout, body shifted by 2 s, frozen or fine-tuned HuBERT-ECG, Mantis, LoRA, false negatives removed, cross-session negatives, sigmoid loss, warm-up then cosine, transductive alignment, shifted windows | no confirmed gain (differences from −0.009 to +0.011) |
| Combining the models | learned weights, mean of logits, rating order in the combined model, ten seeds instead of five | nothing (from −0.004 to +0.001) |
| Extra measures | fast skin response, change after the video, respiratory and cardiac phase at onset | nothing; the phase lowers it (−0.004 / −0.006 [−0.011 ; −0.001]) |
| Session and neighbours | inputs centred per session, partial centring, partial recentring of the probabilities, contrast with the previous trial | nothing; centring the inputs per session loses (−0.005 / −0.005) |
| Learning | valence and dominance as auxiliaries, rated exploration trials, similar participants, self-training, directions fixed by the literature | nothing (from −0.005 to +0.002) |
| Predictive (JEPA-inspired) | separate member (40 then 160 epochs), mixed with the contrastive alignment | nothing; alone, the predictive member stays below the contrastive alignment |
| Predictive, 27/11 (tests 45 to 49) | body read 2, 4, 5, 6 or 8 s after the brain; VICReg and SIGReg regularisers; one lag per modality (withdrawn before any result) | nothing; at 6 s, the predictive member gains +0.007 / +0.008 but the model does not: five minus four +0.001 [−0.005 ; +0.007] / −0.003 [−0.008 ; +0.002]; delivered by decision |
| Fusion, 27/11 (tests 50 to 52) | body read 6 s later; regression C chosen by inner validation; regression without the brain | nothing: 6 s +0.003 / −0.002; C chosen +0.002 [−0.000 ; +0.004] / −0.001 [−0.003 ; +0.001], delivered by decision; without the brain −0.006 / **−0.009 [−0.017 ; −0.002]**: the brain helps in the fusion |
| Members, 27/11 (test 53) | each member removed in turn (99 % intervals) | none shown useful or harmful; the body helps most (+0.006 / +0.007), logistic and boosting slightly negative, each redundant with the other |
| Muscle, 28/11 (test 54, `analysis/experiments/emg_member.py` (git tag `archive-2026-11-29`)) | the muscle seen in the EEG (mean log10 power 30–45 Hz during the video, three regions) among the measures of `logistic` and `boosting` | rule not met: +0.001 [−0.003 ; +0.005] / +0.003 [−0.001 ; +0.008]; it adds neither to the clip's part (−0.001 [−0.023 ; +0.023]) nor to the person's part (+0.005 [−0.014 ; +0.024]); delivered by decision |
| Coupling, 28/11 (test 55, `analysis/experiments/coupling_member.py` (git tag `archive-2026-11-29`)) | the brain–body agreement of each trial in the alignment (cosine of each signal's embedding with the sum of the three others) among the measures of `logistic` and `boosting` | rule not met, sign unstable: −0.002 [−0.006 ; +0.003] / +0.002 [−0.003 ; +0.006]; neither part of the rating (clip −0.001 [−0.026 ; +0.024], person −0.004 [−0.022 ; +0.016]); not delivered |
| Consensus teacher, 28/11 (test 56, `analysis/experiments/consensus_teacher.py` (git tag `archive-2026-11-29`)) | the five heads fitted on soft targets, 0.5 × the hard target + 0.5 × sigmoid of the video's consensus among the other training participants (training only; the video is never an input) | rule not met, both negative: −0.003 [−0.008 ; +0.003] / −0.002 [−0.009 ; +0.004]; the candidate reads the clip's part (0.203) and the person's part (0.035) as the reference does (0.199, 0.037); not delivered |
| Riemannian EEG, 29/11 (test 57, `analysis/experiments/eeg_cov.py`, `analysis/experiments/riemann_member.py`, git tag `archive-2026-11-29`) | a sixth member: logistic regression on the 19 × 19 EEG covariances during the video (4-13 and 13-30 Hz) in tangent space, re-centred on each participant's own log-Euclidean mean (380 values; raw EEG downloaded again, every scored trial covered) | rule not met: −0.002 [−0.008 ; +0.005] / 0.000 [−0.007 ; +0.007]; the member alone reaches 0.515 / 0.514; not delivered |
| Flow matching, 29/11 (test 58, `analysis/representation/flow.py`, `stack.py --flow`) | encoders trained by conditional flow matching between modalities (each signal's embedding generated from noise, conditioned on the mean of the three others; body read 6 s later, 160 epochs, otherwise as `jepa`), tested in place of `jepa` and as a sixth member | rule not met on seeds 1 to 5, so seeds 6 to 10 not run: in place of `jepa` +0.000 [−0.004 ; +0.005], sixth member +0.002 [−0.003 ; +0.007]; no collapse (lowest spread 0.032, level 0.018); not delivered |
| Flow matching with read-out, 30/11 (test 59, `flow.py --flow-readout` at the git tag `archive-2026-12-01`) | test 58 with t drawn logit-normal around 0.5, the condition dropped with probability 0.15, and the hidden layer of each velocity network at t = 0.5 read beside the embedding (docs: Esser et al. 2024; Chefer et al. 2026, Self-Flow) | rule not met on seeds 1 to 5, so seeds 6 to 10 not run: in place of `jepa` +0.002 [−0.005 ; +0.008], sixth member −0.001 [−0.007 ; +0.005]; no collapse (lowest spread 0.027, level 0.018); not delivered |
| Flow matching with the contrastive loss, 30/11 (test 60, `flow.py --flow-contrast`) | test 58 with the loss of the `fusion` member (`loo_loss`, learned temperature) added to the flow loss with weight 1, so the encoders get a direct gradient besides the one through the condition | rule not met on seeds 1 to 5, so seeds 6 to 10 not run: in place of `jepa` +0.002 [−0.004 ; +0.007], sixth member +0.003 [−0.002 ; +0.008]; no collapse (lowest spread 0.040, level 0.018); delivered on 30/11 as the sixth model by the author's decision, the rule not met |
| Peak-end summary in `jepa` and `flow`, 30/11-01/12 (test 61, `stack.py --peak-end`, `pretrain_seeds.py --peak-end`) | the regressions of `jepa` and `flow` read the peak-end summary of the trial's window and of the windows moved by +2 and +4 s, as `fusion` and `body`; compared with the delivered six on the same encoders | flow_sixth_pe minus flow_sixth: seeds 1 to 5 +0.002 [−0.004 ; +0.007], seeds 6 to 10 +0.003 [−0.002 ; +0.008]; rule not met; no collapse; kept on 01/12 by the author's decision |
| Weighted mean of the members, 01/12 (test 62, `analysis/representation/weighted_mean.py` at the git tag `archive-2026-12-01`) | the six members weighted instead of averaged: weights chosen per seed and group, nested (members refitted on the other groups, each inner group left out in turn; no note of the predicted group read), grid of step 0.1 maximising the pooled balanced accuracy after the shift, shrunk halfway towards equal weights | rule not met: +0.001 [−0.003 ; +0.004] / −0.002 [−0.006 ; +0.002]; unshrunk −0.002 / −0.001; the chosen weights change from group to group (body from 0 to 0.4). Weights chosen on the predicted people themselves, a cheating bound, would gain only +0.008 / +0.004; not delivered |

### 8.3 What these tests teach

- **Training randomness**: re-run on the GPU with the same seeds, the same models move by about 0.4 point,
  more than most of the differences tested. Hence the rule of two independent seed series.
- **The video as a landmark, never as an input**: the video's mean rating among the other participants
  reaches 0.697; with all signals added, 0.696. The signals add nothing to what the video already says.
- **A person with two IDs** (`analysis/readout/duplicate_bound.py`, rule written on 2/12 before the run):
  the organisers warn that one person may hold IDs in two cohorts. Giving the model the predicted person's
  own other day, the most faithful duplicate there is, against another test person's day, gains
  +0.0004 [−0.005 ; +0.006] (72 people with two sessions, seeds 1–5): below the 0.01 bound, the leak is negligible.
- **A single test on the exploration participants** (14/11): 0.543 [0.521 ; 0.566] for the model
  delivered on 13/11; the three changes of 14/11 together, difference −0.005 [−0.022 ; +0.012].

### 8.4 What the model reads

The three analyses below had their rule written before the computation (23-24/11); they were re-run
without the eye data on 25/11 (`analysis/reproduce/model_findings.py`), without changing their verdict.

**Is the body's readability a trait of the person?** (`analysis/readout/readability.py`). The readability
of a session is the Spearman correlation, across its rated trials, between the out-of-fold probability and
the rating. 57 participants have a valid session on both days: day 1 / day 2 correlation of −0.18
[−0.42 ; +0.07] (−0.13 with the eyes); the smallest detectable correlation is 0.33. Replication on 17
exploration participants: +0.44 [−0.07 ; +0.80]. **The rule is not met**: nothing indicates a stable
trait, and a modest stability can be neither shown nor excluded.

**The ceiling of the score** (`analysis/readout/ceiling.py`). The ratings of two sister videos (same theme)
correlate at 0.58 on the same day and 0.53 on different days: about half of a rating's variance is
reliable. A perfect predictor of that part would reach about 0.75 [0.73 ; 0.76]. The video's mean rating
explains 34 % of the variance of centred ratings; the model of 25 November, 4 %; the model delivered on
1 December, 5 % (`delivered_figures.py`).

**Does the body read the content or the person?** (`analysis/readout/components.py`). The centred rating
is split into a shared part (the video's mean rating among the other participants) and a personal part
(the deviation from that consensus); the video only serves this split afterwards.

| | Shared part | Personal part | Difference |
|---|---|---|---|
| Seeds 1 to 5 | 0.26 [0.24 ; 0.28] | 0.06 [0.04 ; 0.08] | +0.20 [+0.17 ; +0.23] |
| Seeds 6 to 10 | 0.25 [0.23 ; 0.28] | 0.07 [0.05 ; 0.09] | +0.19 [+0.16 ; +0.22] |

**Verdict: the body mostly follows the shared part**, what the video makes everyone feel. Limitation: this
part can also reflect the brightness and sound of the videos, to which the heart responds without emotion.

**How many bodies to rate a video?** (`analysis/readout/crowd.py`, git tag `archive-2026-11-29`, rule written before the computation on
25/11). The model's probability is averaged over N viewers of a video and compared with the mean rating of
the other viewers. 109 videos have at least 40 viewers; 500 draws of crowds and videos.

| N viewers | 1 | 5 | 10 | 20 | 30 |
|---|---|---|---|---|---|
| Bodies, seeds 1 to 5 | 0.24 [0.05 ; 0.43] | 0.44 | 0.51 | 0.56 [0.45 ; 0.66] | 0.57 |
| Bodies, seeds 6 to 10 | 0.24 [0.04 ; 0.42] | 0.44 | 0.51 | 0.56 [0.44 ; 0.66] | 0.57 |
| Human ratings (reference) | 0.56 | 0.82 | 0.89 | 0.92 | 0.92 |

**Verdict: both rules are met.** A crowd of 20 bodies rates the video (r = 0.56), much better than one
(gain +0.32 [+0.15 ; +0.52], both seed series). 90 % of the plateau is reached around 15 viewers; it takes
20 to 30 bodies to be worth a single human rating. Limitations, written in advance: the model was trained
on other viewers of the same videos, so the result holds for these videos, not for videos never seen;
part of it may come from light and sound.

**Comparison with the state of the art** (targeted search). Leaving each subject out, arousal is predicted
between 0.52 and 0.57 on DEAP and between 0.56 and 0.60 on AMIGOS (2025 review, arXiv 2505.18175): our
score is within this norm. No study found tests the day-to-day stability of readability. The ceiling is a
form of the noise ceiling of neuroscience (Lage-Castellanos et al. 2019); since sister videos are not the
same video, 0.75 is probably a lower bound.

**The clip's part and the person's part, one method** (25/11, descriptive, written before the computation
in `analysis/reproduce/two_parts.py`). One function splits the ratings everywhere (`clip_part`,
`stimulus/targets.py`); its two definitions, the video's mean among exploration participants (Q3 of the
stimulus module) or among the other confirmation participants (`components.py`), correlate at 0.96 over
10,247 trials. Q3, re-run as registered, gives back the slopes of the stimulus module to the third
decimal. Passed through the same regression, the model's probability follows the clip's part
(+0.19 [+0.15 ; +0.23] standard deviation per rating point) five times more than the person's part
(+0.04 [+0.02 ; +0.05]); no signal follows the person's part. The model delivered on 1 December
(`analysis/reproduce/delivered_figures.py`, seeds 1 to 5) gives the same picture: +0.20 [+0.15 ; +0.25] and
+0.04 [+0.02 ; +0.06].

Sources of the external encoders: HuBERT-ECG (Coppola et al. 2024, doi:10.1101/2024.11.14.24317328;
weights `Edoardo-BS/hubert-ecg-base`, CC BY-NC 4.0); Mantis (Feofanov et al. 2025, arXiv:2502.15637;
weights `paris-noah/Mantis-8M`, Apache-2.0).

## 9. How many tests, and which survive

| | Tests | p < 0.05 | Holm within the family | Holm over all | Interpretation |
|---|---|---|---|---| --- |
| Confirmatory | 10 | 8 | (no correction, as planned) | | The hypotheses written in advance: 8 tests of 10 significant |
| Exploratory (43 families) | 371 | 174 | 82 | 26 | Of 371 tests, about 19 would come out by chance; the 26 that survive the strictest correction are the results to believe |

The 26 tests that survive Holm over all exploratory tests concern three things:
1. H3 and its controls (breathing, oscillations, eyes, cardiac leakage, day);
2. the exponent's gain beyond body signals for arousal, overall and by region;
3. skin conductance and breathing rate at the video level.

No control of H1 survives Holm over all tests, but most survive within their family. The variants of the
multimodal model (section 8) are not in this count, nor the analyses judged by an interval rule over two
seed series or by bootstrap, without a p-value (`components.py`, `readability.py`, `duplicate_bound.py`, `crowd.py`,
`coupling_personal.py`, `coupling_equivalence.py`; the last three at the git tag `archive-2026-11-29`).

## 10. One sentence per result

- **H1**: the EEG exponent rises a little with rated arousal, within each person. The effect is small,
  holds with the controls, but is not found in FACED.
- **H1b**: it is no stronger than the valence effect.
- **H2**: it survives the control of the cardiac artefact.
- **H3**: the exponent and heart rate covary beyond the video. It is the most solid result, but it does
  not exist at the video level. Predicting one organ from the other (section 6), however, goes mostly
  through muscle.
- **Prediction**: the rated arousal of people never seen is barely predictable (0.53 to 0.57 balanced
  accuracy), far from what the video's identity gives (0.70).

**Without the eye data** (25/11). The organisers announced that gaze and pupil are aligned neither with
the other signals nor with the video timestamps, and asked us not to use them. Five measures are removed
from all models (`pupil`, `blink_n_video`, `sacc_n_video`, `sacc_amp_video`, `gaze_disp_video`); the
trials evaluated stay the same, for comparison: their list is frozen in `analysis/config/trial_selection_v1.csv.gz`,
so that no code reads the eyes to choose them. The new figures are in section 8; sections 4, 5 and 7 were
re-run without the eyes on 3 December. Since then the eye data is used only by the stimulus part (Q3,
`stimulus/`, `analysis/reproduce/two_parts.py`), whose rule of 18 November names the pupil; the blink and
saccade measures are no longer extracted.
