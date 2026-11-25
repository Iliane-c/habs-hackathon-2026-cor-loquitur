"""Every change tested against the delivered model, each with its rule written before its run. EXPLORATORY.

analysis/stack.py as it stood on 25 November 2026, unchanged except this paragraph and the path of
ROOT. analysis/stack.py now keeps only the delivered model and its members; this file keeps every
test run there, from the fifteenth to the forty-fourth (results in analysis/archive/journal/RESULTATS_MODELE_DETAIL.md). Run it from the root of the
repository, e.g. `python analysis/archive/analysis/stack_variants.py ... --shrink`.

First title: Does a mean of models of other kinds beat the delivered blend? EXPLORATORY.

    python analysis/stack.py --sessions out/confirmation --split analysis/config/split_v1.json
        --fusion out/confirmation/pretrain_seeds_gpu --body out/confirmation/pretrain_seeds_body
        --out out/confirmation/stack.json
    python analysis/stack.py ... --fusion out/confirmation/pretrain_seeds_gpu_new
        --body out/confirmation/pretrain_seeds_body_new --out out/confirmation/stack_new.json

Run after the one-shot confirmatory analysis: every number here is exploratory. Written on 19
November, before any run of it. The mean of the delivered alignment and of the regression on the
measures gained (analysis/blend.py): models of other kinds make other errors. Here two more kinds join:
  fusion     mean over the seeds of `fusion_pre` (alignment trained on the graphics card)
  logistic   logistic regression on the per-trial measures (`all` of analysis/decode.py)
  boosting   gradient boosting on the same measures (scikit-learn defaults, as in decode.py)
  body       mean over the seeds of `fusion_pre` whose heart, breathing and skin come from the
             frozen pre-trained encoders (analysis/body_encoders.py: HuBERT-ECG, Mantis)
  reference  (fusion + logistic) / 2: the delivered blend
  stack      (fusion + logistic + boosting + body) / 4: the candidate
Equal weights: no weight is learned, so no inner loop is needed. The regressions are fitted on the
training groups of every seed only, on measures centred within the participant (as blend.py).

Rule, written before the run: the stack is delivered only if `stack` minus `reference` is positive and
its interval excludes zero (participants resampled) on seeds 1 to 5, AND again on the five new seeds
6 to 10 (pretrain_seeds_gpu_new, pretrain_seeds_body_new), run after. It is the fifteenth change
tested on these trials. HuBERT-ECG: Coppola et al. 2024, doi:10.1101/2024.11.14.24317328 (CC BY-NC
4.0); Mantis: Feofanov et al. 2025, arXiv:2502.15637 (Apache-2.0).
Combined candidate (`--session-shift`), written on 19 November after the run above and before its own.
It joins the changes whose gain came back in every run, each acting at another place of the model:
  - the alignment member `body` trained with the pre-trained body (HuBERT-ECG, Mantis, frozen) AND the
    negatives taken from every session of the batch except the same video (pretrain_seeds.py
    --heart-encoder --body-encoder --cross-session: pretrain_seeds_combined, seeds 1 to 5, and
    pretrain_seeds_combined_new, seeds 6 to 10);
  - the stack of four above, with that member in place of `body`;
  - then each probability shifted by the median of its session (p - median + 0.5), as
    analysis/threshold.py does by participant: no rating is used.
Reference: the delivered blend, as above. Rule: the combined candidate is delivered only if
`combined` minus `reference` is positive and its interval excludes zero on seeds 1 to 5 AND on seeds
6 to 10. One test, the sixteenth on these trials; nothing else is tried after it on the same seeds.
Learned weights (`--session-shift --learned-weights`), written on 20 November before its run. The
combined model (delivered on 20 November) gives the four members equal weights. Here the weights are
chosen on a grid (steps of 0.1, summing to 1: 286 sets) by the balanced accuracy after the session shift,
in an inner loop: for each group of participants (the groups of the first seed), the weights are chosen
on the other groups only, then applied to that group. Reference: the combined model itself. Rule: the
learned weights are delivered only if `weighted` minus `combined` is positive and its interval excludes
zero on seeds 1 to 5 AND on seeds 6 to 10. The seventeenth test on these trials, run although the line
above said nothing else would be tried: asked for by the author on 20 November; read with that in mind.
Logit mean (`--session-shift --logit-mean`), written on 20 November after the learned weights failed
and before its own run (analysis/archive/journal/ETAT_DE_L_ART_MODELE_DETAIL.md, part 15): the four members averaged as logits
(probabilities clipped to 0.001 .. 0.999), back to a probability, then the session shift. No parameter
is estimated. Reference: the combined model. Rule: delivered only if `logit` minus `combined` is
positive and its interval excludes zero on seeds 1 to 5 AND on seeds 6 to 10. The eighteenth test.
Order of the ratings (`--session-shift --ranked BODY_EMB`), written on 20 November before its run
(analysis/archive/journal/ETAT_DE_L_ART_MODELE_DETAIL.md, part 15.3). The regressions of the combined model learn two classes. Here the
three regressions (fusion, body, logistic) learn the order of the ratings within each training
participant instead (rank_scores of analysis/ranking.py, as tested alone on 14 November: +0.004, rule
not met); the boosting is unchanged, then the mean and the session shift. No encoder changes: the
inputs of the regressions are those kept by pretrain_seeds.py --embeddings (fusion: the seed files
already given; body: BODY_EMB, the combined body run again with --embeddings,
pretrain_seeds_combined_emb and pretrain_seeds_combined_emb_new). Reference: the combined model, with
the two-class probabilities of those same files. Rule: delivered only if `ranked` minus `combined` is
positive and its interval excludes zero on seeds 1 to 5 AND on seeds 6 to 10. The nineteenth test.
More seeds (`--session-shift --more-fusion F --more-body B`), written on 20 November before its run.
Two runs of the same combined model with the same seeds differ by about 0.4 point (graphics card not
deterministic): the variance of the members is larger than the gains tested. Averaging more members
lowers it. Here the fusion and body members are the mean of ten seeds instead of five (the five of
--fusion/--body plus the five of F/B); the logistic and boosting members and the shift are unchanged.
Reference: the combined model with the five seeds of --fusion/--body. Rule: delivered only if `more`
minus `combined` is positive and its interval excludes zero on seeds 1 to 5 completed by 11 to 15 AND
on seeds 6 to 10 completed by 16 to 20. The twentieth test.
Trials weighted by the distance of their rating to the median (`--session-shift --trial-weights`,
with --body BODY_EMB as for --ranked), written on 20 November before its run (analysis/archive/journal/ETAT_DE_L_ART_MODELE_DETAIL.md,
part 16.5). A trial rated at the participant's median is the least certain: one point decides its
class. Here each training trial weighs |rating - median of the participant's ratings| (scaled to a
mean of 1 over the training trials; a trial at the median weighs 0) in the four members: the two-class
regressions of fusion and body refitted on the kept inputs, the logistic regression and the boosting
on the measures; then the mean and the session shift. Reference: the same four members refitted
without weights on the same inputs and groups (`unweighted`), so that only the weights differ. Rule:
delivered only if `trial_weighted` minus `unweighted` is positive and its interval excludes zero on
seeds 1 to 5 AND on seeds 6 to 10. The twenty-first test.
Phasic skin response (`--session-shift --trial-weights --scr`, with --body BODY_EMB), written on 20
November before its run (analysis/archive/journal/ETAT_DE_L_ART_MODELE_DETAIL.md, part 16.2). The skin measures compare mean levels; the
event-related response (phasic) is what follows the onset (Benedek and Kaernbach 2010; Bach et al.,
PsPM). Here one measure is added per trial: the peak of the skin window 1 to 6 s after the onset minus
its mean in the last second before it (window of analysis/inputs.py, 4 Hz, z-scored in the session),
centred within the participant like the other measures. It enters the logistic regression and the
boosting; everything else is the delivered model (trials weighted). Reference: the same without it
(`trial_weighted`). Rule: delivered only if `scr` minus `trial_weighted` is positive and its interval
excludes zero on seeds 1 to 5 AND on seeds 6 to 10. The twenty-second test.
Inputs centred within the session (`--session-shift --trial-weights --session-centre`, with --body
BODY_EMB), written on 20 November before its run. The inputs of every regression are centred within
the participant; a participant has up to three sessions on different days, and the sensors (electrode
contact, skin) differ from one day to the next. Here the inputs of the four members (the embeddings of
fusion and body, the measures) are centred again within the session, at training and at prediction,
no rating used; everything else is the delivered model (trials weighted). Reference: the delivered
model (`trial_weighted`). Rule: delivered only if `session_centred` minus `trial_weighted` is positive
and its interval excludes zero on seeds 1 to 5 AND on seeds 6 to 10. The twenty-third test.
Place in the session (`--session-shift --trial-weights --position`, with --body BODY_EMB), written on
21 November before its run. A rating depends on when the video comes: habituation and fatigue lower
arousal late in a session, novelty raises it early (order effects on affective ratings, e.g.
Lang-type picture studies; serial dependence of arousal ratings). The order of presentation is hidden
for the held-out participants, but the onsets of their trials are in their recordings. Here one input
is added per trial: the rank of its onset in its session divided by the number of trials of the
session (0 first, 1 last), centred within the participant like the measures; it enters the logistic
regression and the boosting. No video and no rating is used. Everything else is the delivered model.
Reference: the delivered model (`trial_weighted`). Rule: delivered only if `position` minus
`trial_weighted` is positive and its interval excludes zero on seeds 1 to 5 AND on seeds 6 to 10. The
twenty-fourth test.
Contrast with the previous trial (`--session-shift --trial-weights --contrast`, with --body BODY_EMB),
written on 21 November before its run. Sequential affective ratings show contrast (a video seems
less intense after a more intense one) or, for arousal, sometimes assimilation (PMC4451429; van den
Burg et al. 2021). Here the delivered probability p of a trial (mean of the four members, before the
session shift) becomes p - lam * (p_prev - median of p in the session), where p_prev is p of the
previous scored trial of the session (by onset; the first trial keeps p), then the session shift.
lam is chosen in an inner loop on the grid -1 .. 1 by 0.25 (negative: assimilation), by the balanced
accuracy on the other groups, then applied to each group. No video and no rating is used at
prediction. Reference: the delivered model (`trial_weighted`). Rule: delivered only if `contrast`
minus `trial_weighted` is positive and its interval excludes zero on seeds 1 to 5 AND on seeds 6 to
10. The twenty-fifth test.
Partial centring within the session (`--session-shift --trial-weights --position --partial`, with
--body BODY_EMB), written on 21 November before its run. Centring every input within the session lost
0.005 (twenty-third test): a session mean rests on half the trials and erases a real difference
between days. Here the inputs (embeddings of fusion and body, measures; not the place) move only part
of the way: x - a * (mean of x in the session), x being already centred within the participant, with
a in {0, 0.25, 0.5} chosen in an inner loop (by the balanced accuracy after the shift on the other
groups, then applied to each group); a = 0 is the delivered model, so the loop can keep it.
Everything else is the delivered model (trials weighted, place). Reference: the delivered model
(`position`). Rule: delivered only if `partial` minus `position` is positive and its interval
excludes zero on seeds 1 to 5 AND on seeds 6 to 10. The twenty-sixth test.
Partial session shift (`--session-shift --trial-weights --position --partial-shift`, with --body
BODY_EMB), written on 21 November before its run, after a description of the training ratings: the
share of trials rated high varies between the sessions of a participant more than chance (sd 0.095
against 0.077), so forcing every session to one half, as the delivered shift does, erases a real
difference. Here the shift is split: p - (m_part - 0.5) - b * (m_sess - m_part), m_part and m_sess
the medians of the participant's and of the session's probabilities (before any shift), b in
{0, 0.25, 0.5, 0.75, 1} chosen in an inner loop; b = 1 is the delivered shift, so the loop can keep
it. No rating is used at prediction. Reference: the delivered model (`position`). Rule: delivered
only if `partial_shift` minus `position` is positive and its interval excludes zero on seeds 1 to 5
AND on seeds 6 to 10. The twenty-seventh test.
Shrunk session shift (`--session-shift --trial-weights --position --shrink`, with --body BODY_EMB),
written on 21 November before its run, after a search of the literature: batch-effect correction
(ComBat, Johnson et al. 2007, Biostatistics 8:118) shrinks the offset of each batch towards the pooled
one by its reliability (empirical Bayes). A session median rests on few trials, and a noisy one moves
every trial of the session. Here the session part of the delivered shift is weighed by its
reliability: p - (m_part - 0.5) - b_s * (m_sess - m_part), b_s = n_s / (n_s + k), n_s the number of
scored trials of the session, k in {0, 4, 8, 16, 32} chosen in an inner loop (as for the twenty-seventh
test); k = 0 is the delivered shift. No rating is used at prediction. Reference: the delivered model
(`position`). Rule: delivered only if `shrunk` minus `position` is positive and its interval excludes
zero on seeds 1 to 5 AND on seeds 6 to 10. The twenty-eighth test.
Smoothing between neighbouring trials (`--session-shift --trial-weights --position --smooth`, with
--body BODY_EMB), written on 21 November before its run, after a description of the training ratings:
centred on the participant and on the session, the ratings of two consecutive trials of a session
correlate at 0.115, against -0.029 [-0.049 ; -0.008] with the order shuffled within the session. Here the
mean probability, before the shift, is mixed with that of its neighbours in the session (by onset):
(1 - l) * p + l * (mean of the previous and the next trial's p; the one neighbour at an end), l in
{0, 0.1, 0.2, 0.3, 0.4} chosen in an inner loop (as for the twenty-seventh test), then the delivered
shift of `position`; l = 0 is `position`. No rating is used at prediction. Reference: `position`. Rule:
delivered only if `smoothed` minus `position` is positive and its interval excludes zero on seeds 1 to
5 AND on seeds 6 to 10. The twenty-ninth test (-0.002 [-0.006 ; +0.002] on seeds 1 to 5, l = 0.1, 0.2,
0, 0.2, 0; +0.003 [-0.001 ; +0.007] on seeds 6 to 10, l = 0.1 in every group).
Fixed smoothing (`... --smooth --fixed-smooth`), written on 21 November before its run. The training
ratings correlate only between directly consecutive trials (0.118 up to two minutes apart, -0.11 on
the few pairs further apart; 0.023 two trials apart). The inner loop spent part of its gain choosing l on
few groups; here l = 0.1, the value seeds 6 to 10 chose in every group, is fixed, and a neighbour more
than 120 s away is not used. Since l comes from seeds 6 to 10, seeds 1 to 5 are the honest check.
Reference: `position`. Rule: delivered only if `smoothed` minus `position` is positive and its interval
excludes zero on seeds 1 to 5 AND on seeds 6 to 10. The thirtieth test.
Shifted windows (`--session-shift --trial-weights --position --versus-fusion F --versus-body B`), written
on 21 November before its run. The probabilities are noisy trial by trial, and the body answers a video
with a delay that varies between people: a single window can miss part of the answer. Test-time
augmentation averages the predictions over moved copies of the input. Here the seeds are trained again
(analysis/pretrain_seeds.py --tta) with the input of every regression the mean of the embeddings of the
window and of the window moved by -2, -1, +1 and +2 s (a moved window that cannot be used is replaced by
the trial's own; the moved windows may reach 2 s after the video or before its 5 s of baseline). The
encoders are trained as before. The candidate is `position` (the reference of the last tests: weighted
trials, place, full shift) computed on the new seeds, the reference `position` on the seed files of
the earlier tests, on the same trials. Rule: delivered only if the difference is positive and its
interval excludes zero on seeds 1 to 5 AND on seeds 6 to 10. The thirty-first test.
Transductive alignment (`... --versus-fusion F --versus-body B --versus-name transductive`), written on
21 November before its run. The alignment of the four signals reads no rating, so it may also see the
recordings of the participants to be predicted: the seeds are trained again (analysis/pretrain_seeds.py
--transductive) with, in every fold, the sessions of the test participants added to the alignment
(their ratings stay unread; the regressions are fitted on the training participants as before).
Everything else, the comparison and the rule are those of the thirty-first test. Delivering it would
mean training the encoders on the platform at prediction. The thirty-second test.
Valence and dominance as auxiliary tasks (`--session-shift --trial-weights --position --auxiliary`, with
--body BODY_EMB), written on 21 November before its run. The training tables also give the valence and
the dominance of every trial; learning them with the arousal can steady a regression fitted on few trials
per person. For each embedding member (fusion, body), in every fold, two ridge regressions (alpha 10, on
the standardised embedding) predict the valence and the dominance, centred within the participant, and
the two predictions join the inputs of the arousal regression: out of fold (five inner groups by
participant) for the training trials, from the fit on all of them for the test trials. No rating is used
at prediction. Everything else is `position`. Reference: `position`. Rule: delivered only if
`auxiliary` minus `position` is positive and its interval excludes zero on seeds 1 to 5 AND on seeds 6
to 10. The thirty-third test.
Rated exploration trials in training (`--session-shift --trial-weights --position --labelled-extra
--extra-sessions out/exploration_v2`, with seeds of analysis/pretrain_seeds.py --labelled-extra),
written on 21 November before its run, with the author's agreement to read the exploration ratings for
training (the hypotheses are not touched). The regressions learn from the confirmation trials only; the
exploration participants (3051 complete rated trials, 63 people) feed only the alignment. Here, in every
fold, their scored trials join the training rows of every member (the embeddings from that fold's
encoders, the measures and the place, the trial weights computed among them), never the test rows; the
score stays on the confirmation trials. The reference is `position` from the same seed files, so both
share their encoders. Rule: delivered only if `labelled_extra` minus `position` is positive and its
interval excludes zero on seeds 1 to 5 AND on seeds 6 to 10. The thirty-fourth test.
Peak-end rule (`--session-shift --trial-weights --position --versus-fusion F --versus-body B
--versus-name peak_end`), written on 22 November before its run. A felt arousal rated after an episode
follows its strongest moment and its end more than its mean (Kahneman's peak-end rule), and the body
answers a video a few seconds late. The seeds are trained again (analysis/pretrain_seeds.py --peak-end)
with the input of every regression the mean of a peak and an end: the peak is the maximum, dimension by
dimension, of the embeddings of the window moved by 0, +2 and +4 s; the end is the embedding of the
window moved by +4 s (a moved window that cannot be used is replaced by the trial's own). The encoders
are trained as before. Comparison and rule are those of the thirty-first test. The thirty-fifth test.
Improving the peak-end summary (`--session-shift --trial-weights --position --peak-variants`, with seeds
of analysis/pretrain_seeds.py --peak-views), written on 22 November before its run. The seeds are trained
again keeping, per fold, the embeddings of the windows moved by -2, 0, +2, +4 and +6 s; the encoders are
trained as before. Ten summaries are computed from them, each centred within the participant as before:
a * (maximum over the windows moved by 0 .. E s) + (1 - a) * (the window moved by E s), for E in {4, 6}
and a in {0, 0.25, 0.5, 0.75, 1} (E = 4, a = 0.5 is the delivered peak-end summary). Each is compared
with `position` from the reference seed files, on the same trials. The variant with the best difference
on seeds 1 to 5 is chosen there; rule: it replaces the delivered summary only if its difference is
positive and its interval excludes zero on seeds 6 to 10. The thirty-sixth test.
Change after the video (`--session-shift --trial-weights --position --late`), written on 22 November
before its run. The body measures of `logistic` and `boosting` compare the video (0 .. 10 s) with the 5 s
before it; the body answers late, and the tables also hold the 10 s after the video (10 .. 20 s). Four
measures are added, each the window after the video minus the one before it: heart rate (hr_late -
hr_pre, the heart rules of the confirmatory analysis, |change| at most MAX_DHR and at least MIN_RR_VIDEO
beats after), breathing rate and log breathing amplitude (the plausibility rules of
analysis/respiration.py, on the pre and late windows) and the skin's tonic level (eda_tonic_late -
eda_tonic_pre, trials with eda_ok). Each is centred within the participant on the scored trials, a
missing value then set to 0 (the participant's mean); no trial is dropped. They join `place` in the
measures of `logistic` and `boosting`; the embedding members are unchanged. Same seed files, same
trials. Reference: `position`. Rule: delivered only if `late` minus `position` is positive and its
interval excludes zero on seeds 1 to 5 AND on seeds 6 to 10. The thirty-seventh test.
Phase at the start of the video (`--session-shift --trial-weights --position --phase`), written on 23
November before its run. The same film may land differently depending on when it starts in the breath
and in the heartbeat. Two phases at the onset of each trial: the breathing phase (angle of the analytic
signal of <session>.body.csv.gz `resp`, band-passed to RESP_BAND, at the sample nearest the onset) and
the cardiac phase (2 pi times the time since the last beat of <session>.beats.npy over the interval to
the next beat; NaN if that interval is outside 0.3 .. 2 s). Four measures, the cosine and sine of each,
each centred within the participant on the scored trials, a missing value then 0; no trial is dropped.
They join `place` in the measures of `logistic` and `boosting`; the embedding members are unchanged.
Same seed files, same trials. Reference: `position`. Rule: delivered only if `phase` minus `position`
is positive and its interval excludes zero on seeds 1 to 5 AND on seeds 6 to 10. The thirty-eighth test.
Learning from similar participants (`--session-shift --trial-weights --position --similar`), written on
23 November before its run. People react differently; each participant to predict is given regressions
fitted with more weight on the training participants who resemble them. The profile of a participant is
the standard deviation of each hand measure (`measures`, already centred within the participant) over
all their scored trials, each column then z-scored across participants; it uses no rating, so it is
known for a participant to predict. For each participant q of a held-out group, a training participant
p gets exp(-d(p, q)^2 / median over p of d(p, q)^2) (d: Euclidean distance of the profiles), times the
usual trial weights, rescaled to a mean of 1; the four members are fitted again for q with these weights.
Same seed files, same trials, same measures (with `place`). Reference: `position`. Rule: delivered only
if `similar` minus `position` is positive and its interval excludes zero on seeds 1 to 5 AND on seeds 6
to 10. The thirty-ninth test.
Self-training on the participant to predict (`--session-shift --trial-weights --position --pseudo`),
written on 23 November before its run, with the cautions of the literature (one round, balanced and
down-weighted pseudo-labels). Only the two embedding members (fusion and body, logistic) change: in each
held-out group, the member fitted as before predicts the group; then, for each participant q of the
group, the PSEUDO_SHARE of q's trials with the highest probability are added as high and the same number
with the lowest as low (q's ratings are split at q's median, so the two classes have the same size),
each with weight PSEUDO_WEIGHT (the training trials keep their usual weights, mean 1); the member is
fitted again and predicts q's trials. No rating of q is used. The hand-measure members are unchanged.
Same seed files, same trials. Reference: `position`. Rule: delivered only if `pseudo` minus `position`
is positive and its interval excludes zero on seeds 1 to 5 AND on seeds 6 to 10. The fortieth test.
Directions fixed by the literature (`--session-shift --trial-weights --position --signed`), written on
24 November before its run, after an argumentation-based system (hypotheses such as "a large skin
response means high arousal" kept only once replicated) suggested it. The two hand-measure members
learn the direction of every measure from the training participants, and a direction learned there may
not hold for a new person. Here the direction of the measures whose link to rated arousal is
established in the literature, without looking at these data, is fixed; it is SIGNED_UP, both positive:
  eda    phasic skin conductance response: grows with rated arousal (Lang et al. 1993, Psychophysiology
         30:261; Bradley et al. 2001, Emotion 1:276; Kreibig 2010, Biol Psychol 84:394)
  pupil  pupil dilation: grows with rated arousal (Bradley et al. 2008, Psychophysiology 45:602)
Not constrained, the literature giving no single direction: the heart rate change (deceleration for
unpleasant films whatever their arousal, Bradley et al. 2001), breathing (mixed in Kreibig 2010), the
eyes, the EEG and the place. `logistic` becomes the same penalised regression (standardised inputs,
C = 1, balanced classes, same trial weights) whose coefficients of SIGNED_UP may not be negative
(L-BFGS-B with bounds); `boosting` gets `monotonic_cst` = +1 on SIGNED_UP. The embedding members are
unchanged. Same seed files, same trials. Reference: `position`. Rule: delivered only if `signed` minus
`position` is positive and its interval excludes zero on seeds 1 to 5 AND on seeds 6 to 10. The
forty-first test.
A joint-embedding predictive member (`--session-shift --trial-weights --position --jepa F,F_NEW`),
written on 24 November before any code or run of it. The alignment members learn by contrast (InfoNCE,
fusion.loo_loss): a window must be told apart from negatives, and sister videos or nearby windows are
false negatives. A JEPA (Assran et al. 2023, I-JEPA; Bardes et al. 2024, V-JEPA; for EEG, Guetschel et
al. 2024, S-JEPA) has no negatives: it predicts, in the latent space, the embedding of a hidden part.
Everything of `fusion_pre` is kept (pretrain.train_mixed: our encoders, DIM, the training and
exploration recordings, EPOCHS, SESSIONS_PER_BATCH x WINDOWS_PER_SESSION, AdamW 1e-3, weight decay 1e-4,
the seeds, hence the groups) except the objective. Each modality m has a target encoder, an exponential
moving average of its encoder (momentum from 0.99 to 1 by a cosine over the steps, as BYOL; 0.99 rather
than 0.996 because a fold has only about 2 200 steps, see analysis/archive/journal/ETAT_DE_L_ART_MODELE_DETAIL.md part 17.3), never
trained by the gradient, and a predictor (Linear DIM -> 4 DIM, BatchNorm, ReLU, Linear 4 DIM -> DIM, as
the two-layer predictor of BYOL and SimSiam). The predictor of m reads the mean of the other modalities'
embeddings of the same window and predicts the target embedding of m; the loss is the mean over m of
2 - 2 cos(prediction, target) (Grill et al. 2020). The regression reads the encoders, not the targets
nor the predictors. These choices come from the cited papers and part 17 of analysis/archive/journal/ETAT_DE_L_ART_MODELE_DETAIL.md
(revised there on 24 November, still before any code or run) and are fixed here; none is tried against
another.
Collapse, checked before any score and with no rating: the standard deviation, per dimension, of each
modality's unit embedding over up to 4 096 training windows of each fold, averaged (analysis/jepa.py);
collapse if below 0.1 / sqrt(DIM) in any modality, fold and seed. Then, once and only then, the same
run with the variance term of VICReg (Bardes et al. 2022: hinge on the standard deviation of each
dimension, weight 1) added to the loss, the hinge at 1 / sqrt(DIM), the spread of isotropic unit
vectors, since the embeddings have norm 1 and could never reach VICReg's 1 (both corrections written on
24 November, from the code, before any run); if it still collapses, the test has failed and is
reported so. No other setting is ever changed.
The member `jepa` is the logistic regression of `position` (trial weights, place) on these encoders,
averaged over the seeds; the candidate is the mean of the five members (fusion, body, logistic,
boosting, jepa) with the session shift. The seed files of the JEPA must have the groups of those of
--fusion. Reference: `position`. Rule: delivered only if the candidate minus `position` is positive and
its interval excludes zero on seeds 1 to 5 AND on seeds 6 to 10 (here the two series are independent:
the JEPA encoders depend on the seed). Reported as well, descriptive: `jepa` alone against `fusion`
alone. The forty-second test.
A longer-trained joint-embedding predictive member (the same command, the JEPA seed files from
`pretrain_seeds.py --embeddings --jepa --epochs 160`), written on 24 November after the forty-second test
(negative: +0.001 and -0.002) and before any run of it. Part 17.3 of analysis/archive/journal/ETAT_DE_L_ART_MODELE_DETAIL.md named, before
that test, its main limit: about 2 200 steps per fold, while a JEPA takes 5 000 to 10 000 steps to reach
80 % of its gain (LeNEPA); the JEPA member alone was below the contrastive one (-0.009 and -0.004).
Only the number of epochs changes, 40 -> 160 (about 8 800 steps per fold, inside that range); everything
else of the forty-second test is kept, the momentum from 0.99 to 1 included (its cosine stretches over
the steps), the collapse check and its single fallback too. The rule is that of the forty-second test,
on seeds 1 to 5 AND on seeds 6 to 10 (independent series); `jepa` alone against `fusion` alone is
reported again, descriptive. This is a second try on the same idea, so it may pass by chance more
easily than a first; the two independent series are what guard against it. No third length is tried.
The forty-third test.
A contrastive and predictive alignment (`--session-shift --trial-weights --position --versus-fusion H
--versus-body B --versus-name hybrid`, H the seed files of `pretrain_seeds.py --embeddings --jepa
--hybrid`, B the --body folder itself), written on 24 November after the forty-third test (negative:
+0.001 and +0.000; the JEPA member alone still below the contrastive one) and before any code or run of
it. The JEPA as a separate member adds nothing; here it shapes the contrastive encoders themselves, as
SLIP adds a self-supervised loss to CLIP's (Mu et al. 2022, equal weights) and C-JEPA mixes a JEPA with a
VICReg term. The encoders of `fusion` are trained on the sum, with weight 1 each, of the contrastive loss
of fusion.train_encoders (fusion.loo_loss, learned temperature clamped as there) and of the predictive
loss of the forty-second test (EMA targets 0.99 -> 1, the same predictors, 2 - 2 cos); 40 epochs, as the
delivered `fusion` (160 did not help the JEPA); everything else of fusion.train_encoders is kept. No
weight is tried against another. The collapse statistic is recorded but cannot trigger a fallback (the
contrastive term already prevents collapse). The candidate `hybrid` is `position` with these encoders in
place of those of `fusion` (four members, same body, same measures); reference `position`. Rule: delivered
only if hybrid minus `position` is positive and its interval excludes zero on seeds 1 to 5 AND on seeds 6
to 10 (independent series). Third try on the JEPA idea: more likely than a first to pass by chance, the
two independent series guard against it; it is the last one on this idea. The forty-fourth test.
The output holds no value of a single participant or session.
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT))
import confirm  # noqa: E402
import decode  # noqa: E402
from blend import scored_measures  # noqa: E402
from fusion import _stats, paired_difference  # noqa: E402
from longer import load  # noqa: E402
from negatives import load as load_sessions  # noqa: E402
from pretrain_seeds import _balanced  # noqa: E402
from threshold import shift  # noqa: E402

MODEL = "fusion_pre"


def out_of_fold(x: np.ndarray, y: np.ndarray, fold: np.ndarray, kind: str) -> np.ndarray:
    """Probability of every trial from the model `kind` fitted without its group."""
    p = np.full(len(y), np.nan)
    for k in np.unique(fold):
        train, test = fold != k, fold == k
        p[test] = decode._model(kind).fit(x[train], y[train]).predict_proba(x[test])[:, 1]
    return p


def weight_grid(n: int = 4, step: int = 10) -> np.ndarray:
    """Every set of n weights in steps of 1/step that sums to 1."""
    import itertools
    return np.array([c for c in itertools.product(range(step + 1), repeat=n) if sum(c) == step], float) / step


def learned(members: np.ndarray, y: np.ndarray, who: np.ndarray, session: np.ndarray, group: np.ndarray
            ) -> tuple[np.ndarray, np.ndarray]:
    """Probability with weights chosen without each group (members: models x trials), and the weights."""
    grid = weight_grid(len(members))
    ids, codes = np.unique(who, return_inverse=True)
    shifted = np.vstack([shift(w @ members, session) for w in grid])
    out, chosen = np.full(len(y), np.nan), []
    for g in np.unique(group):
        train = group != g
        score = [_balanced(_stats(y[train], q[train], codes[train], len(ids)), np.unique(codes[train]))
                 for q in shifted]
        best = int(np.nanargmax(score))
        out[~train] = shifted[best, ~train]
        chosen.append(grid[best])
    return out, np.array(chosen)


def trial_weights(rating: np.ndarray, who: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """|rating - median of the participant| for `rows`, scaled to a mean of 1 (all ones if every weight is 0)."""
    w = np.zeros(len(rows))
    for p in np.unique(who[rows]):
        m = who[rows] == p
        w[m] = np.abs(rating[rows][m] - np.median(rating[rows][m]))
    return w / w.mean() if w.mean() > 0 else np.ones(len(rows))


PSEUDO_SHARE, PSEUDO_WEIGHT = 0.2, 0.3


def pseudo_rows(p: np.ndarray, share: float = PSEUDO_SHARE) -> tuple[np.ndarray, np.ndarray]:
    """Indices (into `p`) of the most confident trials, the top `share` then the bottom `share` of the
    probabilities in equal numbers, and their pseudo-labels (fortieth test)."""
    n = int(round(share * len(p)))
    if n == 0:
        return np.empty(0, int), np.empty(0)
    order = np.argsort(p, kind="stable")
    rows = np.r_[order[-n:], order[:n]]
    return rows, np.r_[np.ones(n), np.zeros(n)]


def profiles(x: np.ndarray, who: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per participant (sorted ids): the standard deviation of each column of `x`, z-scored across
    participants (thirty-ninth test)."""
    ids = np.unique(who)
    s = np.array([np.nanstd(x[who == p], axis=0) for p in ids])
    sd = s.std(axis=0)
    return ids, np.nan_to_num((s - s.mean(axis=0)) / np.where(sd > 0, sd, 1))


def similarity(prof: np.ndarray, q: int, others: np.ndarray) -> np.ndarray:
    """exp(-d^2 / median d^2) of the profiles `others` (indices) to the profile `q`."""
    d2 = ((prof[others] - prof[q]) ** 2).sum(axis=1)
    m = np.median(d2)
    return np.exp(-d2 / m) if m > 0 else np.ones(len(others))


SIGNED_UP = ("eda", "pupil")


class SignedLogistic:
    """decode.py's logistic regression (standardised inputs, L2 with C, balanced classes) whose
    coefficients of the columns `up` may not be negative (forty-first test)."""

    def __init__(self, up: Sequence[int], C: float = 1.0):
        self.up, self.C = list(up), C

    def fit(self, x: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "SignedLogistic":
        from scipy.optimize import minimize
        self.mean_, self.scale_ = x.mean(0), x.std(0)
        self.scale_[self.scale_ == 0] = 1.0
        z, y = (x - self.mean_) / self.scale_, np.asarray(y, float)
        n1 = y.sum()
        w = np.where(y == 1, len(y) / (2 * n1), len(y) / (2 * (len(y) - n1)))
        if sample_weight is not None:
            w = w * sample_weight
        s = 2 * y - 1

        def loss(theta):
            m = s * (z @ theta[:-1] + theta[-1])
            f = 0.5 * theta[:-1] @ theta[:-1] + self.C * (w * np.logaddexp(0, -m)).sum()
            g = -self.C * w * s / (1 + np.exp(m))
            return f, np.r_[theta[:-1] + z.T @ g, g.sum()]

        bounds = [(0, None) if j in self.up else (None, None) for j in range(z.shape[1])] + [(None, None)]
        self.theta_ = minimize(loss, np.zeros(z.shape[1] + 1), jac=True, method="L-BFGS-B", bounds=bounds,
                               options={"maxiter": 1000}).x
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        p = 1 / (1 + np.exp(-(((x - self.mean_) / self.scale_) @ self.theta_[:-1] + self.theta_[-1])))
        return np.column_stack([1 - p, p])


def fit_proba(kind: str, x: np.ndarray, y: np.ndarray, train: np.ndarray, test: np.ndarray,
              weight: np.ndarray | None = None, up: Sequence[int] = ()) -> np.ndarray:
    """Probability of the test rows from `kind` of decode.py fitted on the train rows, optionally weighted.
    `logistic_signed` and `boosting_signed` keep the columns `up` rising (forty-first test)."""
    if len(np.unique(y[train])) < 2 or np.ptp(x[train], axis=0).max() == 0:
        return np.full(len(test), 0.5)
    if kind == "logistic_signed":
        # Where decode.py's fit already has the signs, it is the bounded optimum: keep it exactly.
        model = decode._model("logistic")
        model.fit(x[train], y[train], **({"logisticregression__sample_weight": weight} if weight is not None else {}))
        if (model[-1].coef_[0][list(up)] >= 0).all():
            return model.predict_proba(x[test])[:, 1]
        return SignedLogistic(up).fit(x[train], y[train], weight).predict_proba(x[test])[:, 1]
    if kind == "boosting_signed":
        from sklearn.ensemble import HistGradientBoostingClassifier
        cst = [1 if j in up else 0 for j in range(x.shape[1])]
        model = HistGradientBoostingClassifier(random_state=0, class_weight="balanced", monotonic_cst=cst)
        model.fit(x[train], y[train], sample_weight=weight)
        return model.predict_proba(x[test])[:, 1]
    model = decode._model(kind)
    key = "logisticregression__sample_weight" if kind == "logistic" else "sample_weight"
    model.fit(x[train], y[train], **({key: weight} if weight is not None else {}))
    return model.predict_proba(x[test])[:, 1]


def phasic(eda: np.ndarray, pre: int = 5, fs: int = 4) -> np.ndarray:
    """Peak 1 to 6 s after the onset minus the mean of the last second before it (windows x samples)."""
    eda = np.asarray(eda, float).reshape(len(eda), -1)
    return eda[:, (pre + 1) * fs:(pre + 6) * fs].max(1) - eda[:, (pre - 1) * fs:pre * fs].mean(1)


def summarise(fusion: dict[int, dict], body: dict[int, dict], x: np.ndarray, n_boot: int = 2000,
              seed: int = 0, session: np.ndarray | None = None, weights: bool = False,
              logit: bool = False, ranked: bool = False, more: tuple[dict, dict] | None = None,
              weigh_trials: bool = False, scr: np.ndarray | None = None,
              session_centre: bool = False, position: np.ndarray | None = None,
              onset: np.ndarray | None = None, partial: bool = False, partial_shift: bool = False,
              shrink: bool = False, smooth: np.ndarray | None = None, keep: dict | None = None,
              fixed_smooth: bool = False, aux: np.ndarray | None = None, labelled: dict | None = None,
              similar: bool = False, pseudo: bool = False, signed: bool = False,
              jepa: dict | None = None) -> dict:
    """The members, the delivered blend and the stack (see the module docstring)."""
    assert sorted(fusion) == sorted(body), "not the same seeds"
    first = next(iter(fusion.values()))
    y, who = np.asarray(first["y"], float), first["who"]
    for k in fusion:
        for r in (fusion[k], body[k]):
            assert np.array_equal(r["y"], first["y"]) and np.array_equal(r["who"], who), "not the same trials"
            assert "fold" not in r or np.array_equal(r["fold"], fusion[k]["fold"]), "not the same groups"
    proba = {"fusion": np.mean([r[MODEL] for r in fusion.values()], axis=0),
             "body": np.mean([r[MODEL] for r in body.values()], axis=0)}
    for kind in ("logistic", "boosting"):
        proba[kind] = np.mean([out_of_fold(x, y, fusion[k]["fold"].astype(int), kind) for k in fusion], axis=0)
    proba["reference"] = (proba["fusion"] + proba["logistic"]) / 2
    proba["stack"] = (proba["fusion"] + proba["logistic"] + proba["boosting"] + proba["body"]) / 4
    if session is not None:
        proba["combined"] = shift(proba["stack"], session)
    chosen = None
    if weigh_trials:
        assert session is not None, "the trial weights are compared after the session shift"
        rating = np.asarray(first["rating"], float)
        out = {}
        from fusion import centre_rows
        alphas = {}
        if partial:
            assert position is not None, "the partial centring is added to the delivered model (with the place)"
            alphas = {"position": 0.0, "partial_25": 0.25, "partial_50": 0.5}
            cases = tuple((n, True, np.column_stack([x - a * (x - centre_rows(x, session)), position]))
                          for n, a in alphas.items())
        elif position is not None and labelled is not None:
            cases = (("position", True, np.column_stack([x, position])),
                     ("labelled_extra", True, np.column_stack([x, position])))
            xm_extra = np.column_stack([labelled["x"], labelled["position"]])
            w_extra = trial_weights(labelled["rating"], labelled["who"], np.arange(len(labelled["y"])))
        elif position is not None and jepa is not None:
            cases = (("position", True, np.column_stack([x, position])), ("jepa", True, np.column_stack([x, position])))
            for k in fusion:
                assert k in jepa and np.array_equal(jepa[k]["fold"], fusion[k]["fold"]), "not the groups of --fusion"
                assert np.array_equal(jepa[k]["y"], first["y"]) and np.array_equal(jepa[k]["who"], who), "not the same trials"
        elif position is not None and signed:
            cases = (("position", True, np.column_stack([x, position])), ("signed", True, np.column_stack([x, position])))
            up = [decode.SETS["all"].index(c) for c in SIGNED_UP if c in decode.SETS["all"]]   # no pupil since 25/11
        elif position is not None and pseudo:
            cases = (("position", True, np.column_stack([x, position])), ("pseudo", True, np.column_stack([x, position])))
        elif position is not None and similar:
            cases = (("position", True, np.column_stack([x, position])), ("similar", True, np.column_stack([x, position])))
            prof_ids, prof = profiles(x, who)
            prof_ix = np.searchsorted(prof_ids, who)
        elif position is not None and aux is not None:
            cases = (("position", True, np.column_stack([x, position])), ("auxiliary", True, np.column_stack([x, position])))
        elif position is not None:
            cases = (("trial_weighted", True, x), ("position", True, np.column_stack([x, position])))
        elif session_centre:
            cases = (("trial_weighted", True, x), ("session_centred", True, centre_rows(x, session)))
        else:
            cases = (("trial_weighted", True, x), ("scr", True, np.column_stack([x, scr]))) if scr is not None else             (("unweighted", False, x), ("trial_weighted", True, x))
        for name, weighted, xm in cases:
            def member(runs, emb):
                ps = []
                for r in runs.values():
                    p, fold = np.full(len(y), np.nan), r["fold"].astype(int)
                    for k in np.unique(fold):
                        train, test = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
                        xk = r["emb_" + MODEL][k].astype(float) if emb else xm
                        if emb and member.centre:
                            xk = centre_rows(xk, session)
                        if emb and member.alpha:
                            xk = xk - member.alpha * (xk - centre_rows(xk, session))
                        if emb and member.aux:
                            xk = np.column_stack([xk, auxiliary(xk, aux, who, train, test)])
                        w = trial_weights(rating, who, train) if weighted else None
                        if member.extra:
                            xe = r["emb_x_" + MODEL][k].astype(float) if emb else xm_extra
                            assert np.array_equal(r["x_y"] if emb else labelled["y"], labelled["y"]), "not the same extra trials"
                            xa = np.vstack([xk, xe])
                            ya = np.r_[y, labelled["y"]]
                            tr = np.r_[train, len(y) + np.arange(len(xe))]
                            p[test] = fit_proba(member.kind, xa, ya, tr, test, np.r_[w, w_extra] if weighted else None)
                            continue
                        if member.pseudo and emb:
                            p0 = fit_proba(member.kind, xk, y, train, test, w)
                            for q in np.unique(who[test]):
                                m = who[test] == q
                                tq = test[m]
                                rows, lab = pseudo_rows(p0[m])
                                xa = np.vstack([xk, xk[tq[rows]]])
                                ya = np.r_[y, lab]
                                tr = np.r_[train, len(y) + np.arange(len(rows))]
                                wa = np.r_[w, np.full(len(rows), PSEUDO_WEIGHT)]
                                p[tq] = fit_proba(member.kind, xa, ya, tr, tq, wa)
                            continue
                        if member.similar:
                            for q in np.unique(prof_ix[test]):
                                tq = test[prof_ix[test] == q]
                                s = similarity(prof, q, prof_ix[train]) * w
                                p[tq] = fit_proba(member.kind, xk, y, train, tq, s / s.mean())
                            continue
                        if member.signed and not emb:
                            p[test] = fit_proba(member.kind + "_signed", xk, y, train, test, w, up)
                            continue
                        p[test] = fit_proba(member.kind, xk, y, train, test, w)
                    ps.append(p)
                return np.mean(ps, axis=0)
            parts = []
            member.centre = name == "session_centred"
            member.alpha = alphas.get(name, 0.0)
            member.aux = name == "auxiliary"
            member.extra = name == "labelled_extra"
            member.similar = name == "similar"
            member.pseudo = name == "pseudo"
            member.signed = name == "signed"
            for runs, emb, kind in ((fusion, True, "logistic"), (body, True, "logistic"),
                                    (fusion, False, "logistic"), (fusion, False, "boosting"),
                                    *(((jepa, True, "logistic"),) if name == "jepa" else ())):
                member.kind = kind
                parts.append(member(runs, emb))
            if name == "jepa":
                out["jepa_member"], out["fusion_member"] = parts[4], parts[0]
            out[name] = shift(np.mean(parts, axis=0), session)
            if name == "trial_weighted" and onset is not None or name == "position" and (partial_shift or shrink or smooth is not None):
                raw = np.mean(parts, axis=0)
        proba.update(out)
        if smooth is not None:
            ids, codes = np.unique(who, return_inverse=True)
            group = fusion[min(fusion)]["fold"].astype(int)
            near = neighbours(raw, smooth, session, max_gap=120.0 if fixed_smooth else None)
            grid = [0.1] if fixed_smooth else [0.0, 0.1, 0.2, 0.3, 0.4]
            cands = np.vstack([np.clip(shift((1 - l) * raw + l * near, session), 0, 1) for l in grid])
            res, picked = np.full(len(y), np.nan), []
            for g in np.unique(group):
                tr = group != g
                score = [_balanced(_stats(y[tr], c[tr], codes[tr], len(ids)), np.unique(codes[tr])) for c in cands]
                b = int(np.nanargmax(score))
                res[~tr] = cands[b, ~tr]
                picked.append(grid[b])
            proba["smoothed"] = res
            chosen = np.array(picked)
        if partial_shift or shrink:
            ids, codes = np.unique(who, return_inverse=True)
            group = fusion[min(fusion)]["fold"].astype(int)
            m_part, m_sess = pd_median(raw, who), pd_median(raw, session)
            if shrink:
                import pandas as pd
                n_s = pd.Series(session).map(pd.Series(session).value_counts()).to_numpy(float)
                grid = [0, 4, 8, 16, 32]
                cands = np.vstack([np.clip(raw - (m_part - 0.5) - n_s / (n_s + k) * (m_sess - m_part), 0, 1)
                                   for k in grid])
            else:
                grid = [0.0, 0.25, 0.5, 0.75, 1.0]
                cands = np.vstack([np.clip(raw - (m_part - 0.5) - b * (m_sess - m_part), 0, 1) for b in grid])
            res, picked = np.full(len(y), np.nan), []
            for g in np.unique(group):
                tr = group != g
                score = [_balanced(_stats(y[tr], c[tr], codes[tr], len(ids)), np.unique(codes[tr])) for c in cands]
                b = int(np.nanargmax(score))
                res[~tr] = cands[b, ~tr]
                picked.append(grid[b])
            proba["shrunk" if shrink else "partial_shift"] = res
            chosen = np.array(picked)
        if partial:
            ids, codes = np.unique(who, return_inverse=True)
            group = fusion[min(fusion)]["fold"].astype(int)
            names = list(alphas)
            res, picked = np.full(len(y), np.nan), []
            for g in np.unique(group):
                tr = group != g
                score = [_balanced(_stats(y[tr], out[n][tr], codes[tr], len(ids)), np.unique(codes[tr])) for n in names]
                b = int(np.nanargmax(score))
                res[~tr] = out[names[b]][~tr]
                picked.append(alphas[names[b]])
            proba["partial"] = res
            chosen = np.array(picked)
        if onset is not None:
            prev = previous(raw, onset, session)
            centred = prev - pd_median(raw, session)
            ids, codes = np.unique(who, return_inverse=True)
            group = fusion[min(fusion)]["fold"].astype(int)
            grid = np.arange(-1, 1.01, 0.25)
            cands = np.vstack([np.clip(shift(raw - lam * centred, session), 0, 1) for lam in grid])
            res = np.full(len(y), np.nan)
            lams = []
            for g in np.unique(group):
                tr = group != g
                score = [_balanced(_stats(y[tr], c[tr], codes[tr], len(ids)), np.unique(codes[tr])) for c in cands]
                b = int(np.nanargmax(score))
                res[~tr] = cands[b, ~tr]
                lams.append(float(grid[b]))
            proba["contrast"] = res
            chosen = np.array(lams)
    if more is not None:
        assert session is not None, "more seeds are compared with the combined model"
        mf, mb = more
        for r in (*mf.values(), *mb.values()):
            assert np.array_equal(r["y"], first["y"]) and np.array_equal(r["who"], who), "not the same trials"
        ten = {"fusion": np.mean([r[MODEL] for r in (*fusion.values(), *mf.values())], axis=0),
               "body": np.mean([r[MODEL] for r in (*body.values(), *mb.values())], axis=0)}
        proba["more"] = shift((ten["fusion"] + proba["logistic"] + proba["boosting"] + ten["body"]) / 4, session)
    if ranked:
        assert session is not None, "the order of the ratings needs the session shift"
        from ranking import rank_scores
        rating = np.asarray(first["rating"], float)

        def order(runs):
            out = []
            for r in runs.values():
                p, fold = np.full(len(y), np.nan), r["fold"].astype(int)
                for k in range(len(r["emb_" + MODEL])):
                    train, test = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
                    p[test] = rank_scores(r["emb_" + MODEL][k].astype(float), rating, who, train, test)
                out.append(p)
            return np.mean(out, axis=0)

        def order_measures():
            out = []
            for r in fusion.values():
                p, fold = np.full(len(y), np.nan), r["fold"].astype(int)
                for k in np.unique(fold):
                    train, test = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
                    p[test] = rank_scores(x, rating, who, train, test)
                out.append(p)
            return np.mean(out, axis=0)
        proba["ranked"] = shift((order(fusion) + order(body) + order_measures() + proba["boosting"]) / 4, session)
    if logit:
        assert session is not None, "the logit mean needs the session shift"
        q = np.clip(np.vstack([proba[m] for m in ("fusion", "logistic", "boosting", "body")]), 1e-3, 1 - 1e-3)
        proba["logit"] = shift(1 / (1 + np.exp(-np.log(q / (1 - q)).mean(0))), session)
    if weights:
        assert session is not None, "the learned weights need the session shift"
        group = fusion[min(fusion)]["fold"].astype(int)
        proba["weighted"], chosen = learned(np.vstack([proba[m] for m in ("fusion", "logistic", "boosting", "body")]),
                                            y, who, session, group)
    ids, codes = np.unique(who, return_inverse=True)
    draws = np.random.default_rng(seed).integers(0, len(ids), (n_boot, len(ids)))
    models = {}
    for name, p in proba.items():
        s = _stats(y, p, codes, len(ids))
        models[name] = {"balanced_accuracy": float(_balanced(s, np.arange(len(ids)))),
                        "ci": [float(q) for q in np.nanpercentile(_balanced(s, draws), [2.5, 97.5])]}
    members = ("fusion", "logistic", "boosting", "body")
    cand = "jepa" if jepa is not None else "signed" if signed else "pseudo" if pseudo else "similar" if similar else "labelled_extra" if labelled is not None else "auxiliary" if aux is not None else "smoothed" if smooth is not None else "shrunk" if shrink else "partial_shift" if partial_shift else "partial" if partial else "contrast" if onset is not None else "position" if position is not None else "session_centred" if session_centre else "scr" if scr is not None else "trial_weighted" if weigh_trials else "more" if more is not None else "ranked" if ranked else "logit" if logit else "weighted" if weights else "combined" if session is not None else "stack"
    ref = ("position" if partial or partial_shift or shrink or smooth is not None or aux is not None or labelled is not None or similar or pseudo or signed or jepa is not None else
           "trial_weighted" if scr is not None or session_centre or position is not None or onset is not None else "unweighted" if weigh_trials else
           "combined" if weights or logit or ranked or more is not None else "reference")
    if keep is not None:
        keep.update(proba=proba, y=y, who=who)
    d = paired_difference(y, proba[cand], proba[ref], who, n_boot, seed)
    return {"seeds": sorted(fusion), "n_trials": int(len(y)), "n_participants": int(len(ids)), "models": models,
            "correlations": {f"{a}_{b}": float(np.corrcoef(proba[a], proba[b])[0, 1])
                             for i, a in enumerate(members) for b in members[i + 1:]},
            "candidate": cand, f"{cand}_minus_{ref}": d,
            **({"lambda_per_group": chosen.tolist()} if onset is not None else {}),
            **({"alpha_per_group": chosen.tolist()} if partial else {}),
            **({"b_per_group": chosen.tolist()} if partial_shift else {}),
            **({"k_per_group": chosen.tolist()} if shrink else {}),
            **({"l_per_group": chosen.tolist()} if smooth is not None else {}),
            **({"weights": {"members": list(members), "per_group": chosen.tolist(),
                            "mean": chosen.mean(0).tolist()}} if weights else {}),
            "rule": {"text": f"deliver the {cand} only if {cand} minus {ref} is positive and its interval "
                             "excludes zero, on seeds 1 to 5 and again on seeds 6 to 10",
                     "passes_on_these_seeds": bool(d["ci"][0] > 0)}}


def sessions_of(trials, sessions) -> np.ndarray:
    """The session of every scored trial, in the order of blend.scored_measures."""
    from blend import SCORED, SETS
    from fusion import DELIVERED, all_windows
    t, _, usable = all_windows(trials, sessions)
    scored = usable & t[[*SCORED, *DELIVERED, "y", "arousal_c"]].notna().all(axis=1).to_numpy()
    return t.session.to_numpy()[scored]


def scr_of(trials, sessions) -> np.ndarray:
    """The phasic skin response of every scored trial, centred within the participant (order of blend)."""
    from blend import SCORED, SETS, centre_rows
    from fusion import DELIVERED, all_windows
    t, win, usable = all_windows(trials, sessions)
    scored = usable & t[[*SCORED, *DELIVERED, "y", "arousal_c"]].notna().all(axis=1).to_numpy()
    who = t.participant_id.to_numpy()
    v = np.where(scored, phasic(win["eda"]), np.nan)[:, None]
    return centre_rows(v, who)[scored][:, 0]


def previous(p: np.ndarray, onset: np.ndarray, session: np.ndarray) -> np.ndarray:
    """p of the previous trial of the same session by onset; the first trial keeps its own p."""
    out = p.copy()
    for s_ in np.unique(session):
        idx = np.flatnonzero(session == s_)
        idx = idx[np.argsort(onset[idx], kind="stable")]
        out[idx[1:]] = p[idx[:-1]]
    return out


def auxiliary(x: np.ndarray, targets: np.ndarray, who: np.ndarray, train: np.ndarray, test: np.ndarray,
              alpha: float = 10.0, inner: int = 5) -> np.ndarray:
    """Ridge predictions of each target column (rows x targets) for every row: out of fold over `inner`
    groups of participants for `train`, from the fit on all of `train` for `test`; other rows stay 0."""
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    out = np.zeros((len(x), targets.shape[1]))
    ids = np.unique(who[train])
    part = dict(zip(np.random.default_rng(0).permutation(ids), np.arange(len(ids)) % inner))
    g = np.array([part[p] for p in who[train]])
    for j in range(targets.shape[1]):
        t = np.nan_to_num(targets[:, j])
        for k in range(inner):
            fit, pred = train[g != k], train[g == k]
            out[pred, j] = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(x[fit], t[fit]).predict(x[pred])
        out[test, j] = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(x[train], t[train]).predict(x[test])
    return out


def rating_of(trials, sessions) -> np.ndarray:
    """The arousal rating of every scored trial (order of blend.scored_measures)."""
    from blend import SCORED, SETS
    from fusion import DELIVERED, all_windows
    t, _, usable = all_windows(trials, sessions)
    scored = usable & t[[*SCORED, *DELIVERED, "y", "arousal_c"]].notna().all(axis=1).to_numpy()
    return t.arousal.to_numpy(float)[scored]


def aux_of(trials, sessions, labels: Path = ROOT / "data" / "labels_train.csv") -> np.ndarray:
    """Valence and dominance of every scored trial, centred within the participant (NaN when missing)."""
    import pandas as pd
    from blend import SCORED, SETS, centre_rows
    from fusion import DELIVERED, all_windows
    t, _, usable = all_windows(trials, sessions)
    scored = usable & t[[*SCORED, *DELIVERED, "y", "arousal_c"]].notna().all(axis=1).to_numpy()
    lab = pd.read_csv(labels, usecols=["participant_id", "day", "start_marker", "rating_dominance"])
    lab = lab.dropna(subset=["day", "start_marker"]).drop_duplicates(["participant_id", "day", "start_marker"])
    dom = t[["participant_id", "day", "marker"]].astype({"day": int, "marker": int}).merge(
        lab.rename(columns={"start_marker": "marker"}).astype({"day": int, "marker": int}),
        on=["participant_id", "day", "marker"], how="left").rating_dominance.to_numpy(float)
    v = np.column_stack([t.valence.to_numpy(float), dom])
    return centre_rows(np.where(scored[:, None], v, np.nan), t.participant_id.to_numpy())[scored]


def neighbours(p: np.ndarray, onset: np.ndarray, session: np.ndarray, max_gap: float | None = None) -> np.ndarray:
    """Mean p of the previous and next trial of the same session by onset (the one neighbour at an end;
    its own p if alone); with `max_gap`, a neighbour further away in seconds is not used."""
    out = p.copy()
    for s_ in np.unique(session):
        idx = np.flatnonzero(session == s_)
        idx = idx[np.argsort(onset[idx], kind="stable")]
        if len(idx) < 2:
            continue
        q = p[idx]
        prev, nxt = np.r_[np.nan, q[:-1]], np.r_[q[1:], np.nan]
        if max_gap is not None:
            gap = np.diff(onset[idx])
            prev[1:][gap > max_gap] = np.nan
            nxt[:-1][gap > max_gap] = np.nan
        both = np.vstack([prev, nxt])
        has = np.isfinite(both).any(0)
        out[idx[has]] = np.nanmean(both[:, has], 0)
    return out


def pd_median(p: np.ndarray, session: np.ndarray) -> np.ndarray:
    import pandas as pd
    return pd.Series(p).groupby(pd.Series(session)).transform("median").to_numpy()


def onsets_of(trials, sessions) -> np.ndarray:
    """The onset of every scored trial (order of blend.scored_measures)."""
    from blend import SCORED, SETS
    from fusion import DELIVERED, all_windows
    t, _, usable = all_windows(trials, sessions)
    scored = usable & t[[*SCORED, *DELIVERED, "y", "arousal_c"]].notna().all(axis=1).to_numpy()
    return t.onset.to_numpy(float)[scored]


def place(onset: np.ndarray, session: np.ndarray) -> np.ndarray:
    """Rank of each onset in its session divided by the number of trials minus one (0 first, 1 last)."""
    import pandas as pd
    r = pd.Series(onset).groupby(pd.Series(session)).rank(method="first").to_numpy() - 1
    n = pd.Series(onset).groupby(pd.Series(session)).transform("size").to_numpy()
    return np.where(n > 1, r / np.maximum(n - 1, 1), 0.5)


def position_of(trials, sessions) -> np.ndarray:
    """The place of every scored trial in its session (all its trials counted), centred within the participant."""
    from blend import SCORED, SETS, centre_rows
    from fusion import DELIVERED, all_windows
    t, _, usable = all_windows(trials, sessions)
    scored = usable & t[[*SCORED, *DELIVERED, "y", "arousal_c"]].notna().all(axis=1).to_numpy()
    v = place(t.onset.to_numpy(float), t.session.to_numpy())[:, None]
    return centre_rows(np.where(scored[:, None], v, np.nan), t.participant_id.to_numpy())[scored][:, 0]


LATE = ("dhr_late", "d_resp_rate_late", "d_resp_amp_late", "d_eda_late")


def late_measures(t, periph):
    """Per trial of `t` (with session and trial_ix): the four changes after the video (LATE, thirty-seventh
    test); NaN where a rule fails. `periph`: the peripheral tables (respiration.load_peripheral)."""
    from confirm import MAX_DHR, MIN_RR_VIDEO
    from respiration import RATE_RANGE
    cols = ["resp_rate_pre", "resp_rate_late", "resp_amp_pre", "resp_amp_late", "eda_tonic_pre", "eda_tonic_late", "eda_ok"]
    m = t[["session", "trial_ix"]].merge(periph[["session", "trial_ix", *cols]], on=["session", "trial_ix"],
                                         how="left", validate="one_to_one")
    heart = t.keep_hr.astype(bool).to_numpy() & t.ecg_ok.fillna(False).astype(bool).to_numpy()
    d = (t.hr_late - t.hr_pre).to_numpy(float)
    heart &= (np.abs(d) <= MAX_DHR) & (t.n_rr_late.to_numpy(float) >= MIN_RR_VIDEO)
    lo, hi = RATE_RANGE
    resp = (m.resp_rate_pre.between(lo, hi) & m.resp_rate_late.between(lo, hi)
            & (m.resp_amp_pre > 0) & (m.resp_amp_late > 0)).to_numpy()
    eda = m.eda_ok.fillna(False).astype(bool).to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.column_stack([np.where(heart, d, np.nan),
                                np.where(resp, (m.resp_rate_late - m.resp_rate_pre).to_numpy(float), np.nan),
                                np.where(resp, np.log(m.resp_amp_late / m.resp_amp_pre).to_numpy(float), np.nan),
                                np.where(eda, (m.eda_tonic_late - m.eda_tonic_pre).to_numpy(float), np.nan)])


def late_of(trials, sessions, folder) -> np.ndarray:
    """The four changes after the video of every scored trial, centred within the participant, a missing
    value set to 0 (order of blend.scored_measures)."""
    from blend import SCORED, SETS, centre_rows
    from fusion import DELIVERED, all_windows
    from respiration import load_peripheral
    t, _, usable = all_windows(trials, sessions)
    scored = usable & t[[*SCORED, *DELIVERED, "y", "arousal_c"]].notna().all(axis=1).to_numpy()
    v = late_measures(t, load_peripheral(Path(folder)))
    return np.nan_to_num(centre_rows(np.where(scored[:, None], v, np.nan), t.participant_id.to_numpy())[scored])


def onset_phases(onset: np.ndarray, t: np.ndarray, resp: np.ndarray, beats: np.ndarray) -> np.ndarray:
    """Per onset (s): cos and sin of the breathing phase, then of the cardiac phase (thirty-eighth test).
    `t`, `resp`: the respiration at BODY_FS Hz; `beats`: the beat times (s)."""
    from scipy.signal import butter, hilbert, sosfiltfilt
    from extraction.peripheral import RESP_BAND
    onset = np.asarray(onset, float)
    out = np.full((len(onset), 4), np.nan)
    r = np.asarray(resp, float)
    if np.isfinite(r).mean() > 0.9 and len(r) > 60:
        fs = 1 / np.median(np.diff(t))
        r = np.interp(np.arange(len(r)), np.flatnonzero(np.isfinite(r)), r[np.isfinite(r)])
        ph = np.angle(hilbert(sosfiltfilt(butter(2, RESP_BAND, "bandpass", fs=fs, output="sos"), r - r.mean())))
        k = np.clip(np.searchsorted(t, onset), 0, len(t) - 1)
        ok = np.abs(t[k] - onset) <= 1 / fs
        out[ok, 0], out[ok, 1] = np.cos(ph[k[ok]]), np.sin(ph[k[ok]])
    b = np.sort(np.asarray(beats, float))
    j = np.searchsorted(b, onset, side="right")
    inside = (j > 0) & (j < len(b))
    jj = np.clip(j, 1, max(len(b) - 1, 1))
    if len(b) > 1:
        rr = b[jj] - b[jj - 1]
        ok = inside & (rr >= 0.3) & (rr <= 2)
        a = 2 * np.pi * (onset - b[jj - 1]) / rr
        out[ok, 2], out[ok, 3] = np.cos(a[ok]), np.sin(a[ok])
    return out


def phase_of(trials, sessions, folder) -> np.ndarray:
    """The four onset phases of every scored trial, centred within the participant, a missing value set to
    0 (order of blend.scored_measures)."""
    import pandas as pd
    from blend import SCORED, SETS, centre_rows
    from fusion import DELIVERED, all_windows
    from respiration import load_peripheral
    folder = Path(folder)
    t, _, usable = all_windows(trials, sessions)
    scored = usable & t[[*SCORED, *DELIVERED, "y", "arousal_c"]].notna().all(axis=1).to_numpy()
    m = t[["session", "trial_ix"]].merge(load_peripheral(folder)[["session", "trial_ix", "onset"]],
                                         on=["session", "trial_ix"], how="left", validate="one_to_one")
    v = np.full((len(t), 4), np.nan)
    for s, rows in m.groupby("session").groups.items():
        body = pd.read_csv(folder / f"{s}.body.csv.gz")
        bf = folder / f"{s}.beats.npy"
        beats = np.load(bf) if bf.exists() else np.empty(0)
        idx = np.asarray(rows)
        v[idx] = onset_phases(m.onset.to_numpy(float)[idx], body.t.to_numpy(float), body.resp.to_numpy(float), beats)
    return np.nan_to_num(centre_rows(np.where(scored[:, None], v, np.nan), t.participant_id.to_numpy())[scored])


def pool_views(views: np.ndarray, shifts: np.ndarray, who: np.ndarray, end: float, w: float) -> np.ndarray:
    """w * (maximum over the windows moved by 0 .. `end` s) + (1 - w) * (the window moved by `end` s), each
    column then centred within the participant (thirty-sixth test). `views`: windows x trials x columns."""
    from fusion import centre_rows
    sel = (shifts >= 0) & (shifts <= end)
    last = int(np.flatnonzero(shifts == end)[0])
    return centre_rows(w * views[sel].max(axis=0) + (1 - w) * views[last], who)


def pooled(runs: dict[int, dict], end: float, w: float) -> dict[int, dict]:
    """The seed files with `emb_<MODEL>` replaced by the pooled views of every fold."""
    out = {}
    for k, r in runs.items():
        v, s = r["emb_views_" + MODEL], r["view_shifts"]
        out[k] = {**r, "emb_" + MODEL: np.stack([pool_views(v[f].astype(float), s, r["who"], end, w)
                                                for f in range(len(v))]).astype("float32")}
    return out


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--sessions", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--fusion", required=True)
    p.add_argument("--body", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--extra", default=str(ROOT / "out" / "exploration_v2"))
    p.add_argument("--session-shift", action="store_true", help="the combined candidate (see the docstring)")
    p.add_argument("--learned-weights", action="store_true", help="weights chosen in an inner loop (see the docstring)")
    p.add_argument("--logit-mean", action="store_true", help="the members averaged as logits (see the docstring)")
    p.add_argument("--ranked", action="store_true", help="the regressions learn the order of the ratings (see the docstring)")
    p.add_argument("--more-fusion", help="five more fusion seeds (see the docstring)")
    p.add_argument("--more-body", help="five more body seeds (see the docstring)")
    p.add_argument("--trial-weights", action="store_true", help="trials weighted by |rating - median| (see the docstring)")
    p.add_argument("--labelled-extra", action="store_true", help="with --trial-weights --position: rated exploration trials in training")
    p.add_argument("--extra-sessions", default=str(ROOT / "out" / "exploration_v2"))
    p.add_argument("--auxiliary", action="store_true", help="with --trial-weights --position: valence and dominance as auxiliary tasks")
    p.add_argument("--versus-fusion", help="with --versus-body: `position` of these seeds against that of --fusion/--body")
    p.add_argument("--versus-body")
    p.add_argument("--peak-variants", help="seed folder pair FUSION,BODY of pretrain_seeds.py --peak-views (thirty-sixth test)")
    p.add_argument("--pseudo", action="store_true", help="one round of self-training on the participant to predict (fortieth test)")
    p.add_argument("--jepa", help="seed folder of pretrain_seeds.py --jepa --embeddings: a fifth member (forty-second test)")
    p.add_argument("--signed", action="store_true", help="directions of eda and pupil fixed by the literature (forty-first test)")
    p.add_argument("--similar", action="store_true", help="weigh the training participants by their resemblance (thirty-ninth test)")
    p.add_argument("--phase", action="store_true", help="add the breathing and cardiac phases at the onset (thirty-eighth test)")
    p.add_argument("--late", action="store_true", help="add the four changes after the video (thirty-seventh test)")
    p.add_argument("--versus-name", default="shifted_windows", help="name of the --versus candidate")
    p.add_argument("--fixed-smooth", action="store_true", help="with --smooth: l = 0.1 fixed, neighbours within 120 s")
    p.add_argument("--smooth", action="store_true", help="with --trial-weights --position: smoothing between neighbours")
    p.add_argument("--shrink", action="store_true", help="with --trial-weights --position: session shift shrunk by its size")
    p.add_argument("--partial-shift", action="store_true", help="with --trial-weights --position: partial session shift")
    p.add_argument("--partial", action="store_true", help="with --trial-weights --position: partial centring in the session")
    p.add_argument("--contrast", action="store_true", help="with --trial-weights: contrast with the previous trial")
    p.add_argument("--position", action="store_true", help="with --trial-weights: the place of the trial in its session")
    p.add_argument("--session-centre", action="store_true", help="with --trial-weights: inputs centred within the session")
    p.add_argument("--scr", action="store_true", help="with --trial-weights: the phasic skin response added (see the docstring)")
    p.add_argument("--participants", default=str(ROOT / "data" / "participants_train.csv"))
    a = p.parse_args(argv)
    trials, sessions, _ = load_sessions(a.sessions, a.extra, a.split, a.participants)
    labelled = None
    if a.labelled_extra:
        import negatives
        tx, sx = negatives.labelled_extra(a.extra_sessions, a.split, a.participants)
        y_x, who_x, hand_x = scored_measures(tx, sx)
        labelled = {"x": hand_x["measures"], "y": y_x, "who": who_x, "position": position_of(tx, sx),
                    "rating": rating_of(tx, sx)}
    y, who, hand = scored_measures(trials, sessions)
    fusion, body = load(a.fusion), load(a.body)
    first = next(iter(fusion.values()))
    assert np.array_equal(y, first["y"]) and np.array_equal(who, first["who"]), "not the trials of the seed files"
    if labelled is not None:
        for r in (*fusion.values(), *body.values()):
            assert np.array_equal(r["x_who"], labelled["who"]) and np.array_equal(r["x_y"], labelled["y"]),                 "not the exploration trials of the seed files"
    results = {"code_version": confirm.code_version(), "status": "complete", "exploratory": True,
               **summarise(fusion, body, hand["measures"], session=sessions_of(trials, sessions) if a.session_shift else None,
                         weights=a.learned_weights, logit=a.logit_mean, ranked=a.ranked,
                         more=(load(a.more_fusion), load(a.more_body)) if a.more_fusion else None,
                         weigh_trials=a.trial_weights, scr=scr_of(trials, sessions) if a.scr else None,
                         session_centre=a.session_centre,
                         position=position_of(trials, sessions) if a.position else None,
                         onset=onsets_of(trials, sessions) if a.contrast else None, partial=a.partial,
                         partial_shift=a.partial_shift, shrink=a.shrink, smooth=onsets_of(trials, sessions) if a.smooth else None,
                         fixed_smooth=a.fixed_smooth, aux=aux_of(trials, sessions) if a.auxiliary else None,
                         labelled=labelled)}
    if a.versus_fusion:
        mine, theirs = {}, {}
        args = dict(session=sessions_of(trials, sessions), weigh_trials=True, position=position_of(trials, sessions))
        new = summarise(load(a.versus_fusion), load(a.versus_body), hand["measures"], keep=mine, **args)
        summarise(fusion, body, hand["measures"], keep=theirs, **args)
        assert np.array_equal(mine["y"], theirs["y"]) and np.array_equal(mine["who"], theirs["who"])
        d = paired_difference(y, mine["proba"]["position"], theirs["proba"]["position"], who, 2000, 0)
        v = a.versus_name
        results = {**results, "candidate": v, f"{v}_models": new["models"], f"{v}_minus_position": d,
                   "rule": {"text": f"deliver {v} only if {v} minus position is positive "
                                    "and its interval excludes zero, on seeds 1 to 5 and again on seeds 6 to 10",
                            "passes_on_these_seeds": bool(d["ci"][0] > 0)}}
    if a.pseudo:
        mine = {}
        got = summarise(fusion, body, hand["measures"], keep=mine, session=sessions_of(trials, sessions),
                        weigh_trials=True, position=position_of(trials, sessions), pseudo=True)
        d = paired_difference(y, mine["proba"]["pseudo"], mine["proba"]["position"], who, 2000, 0)
        results = {**results, "candidate": "pseudo", "pseudo_models": got["models"], "pseudo_minus_position": d,
                   "rule": {"text": "deliver pseudo only if pseudo minus position is positive and its interval "
                                    "excludes zero, on seeds 1 to 5 and again on seeds 6 to 10",
                            "passes_on_these_seeds": bool(d["ci"][0] > 0)}}
    if a.jepa:
        import jepa as jepa_module
        stats = [json.loads(f.read_text()) for f in sorted(Path(a.jepa).glob("seed*.collapse.json"))]
        assert len(stats) == len(fusion), "a seed of the JEPA has no collapse statistic"
        if any(s["collapsed"] for s in stats):
            raise SystemExit("the JEPA collapsed: rerun with --jepa-variance, once (rule of the forty-second test)")
        mine = {}
        got = summarise(fusion, body, hand["measures"], keep=mine, session=sessions_of(trials, sessions),
                        weigh_trials=True, position=position_of(trials, sessions), jepa=load(a.jepa))
        d = paired_difference(y, mine["proba"]["jepa"], mine["proba"]["position"], who, 2000, 0)
        alone = paired_difference(y, mine["proba"]["jepa_member"], mine["proba"]["fusion_member"], who, 2000, 0)
        results = {**results, "candidate": "jepa", "jepa_models": got["models"], "jepa_minus_position": d,
                   "jepa_alone_minus_fusion_alone": alone,
                   "min_spread": min(v for s in stats for f in s["spread_per_fold"] for v in f.values()),
                   "collapse_level": jepa_module.COLLAPSE_LEVEL,
                   "rule": {"text": "deliver jepa only if jepa minus position is positive and its interval "
                                    "excludes zero, on seeds 1 to 5 and again on seeds 6 to 10",
                            "passes_on_these_seeds": bool(d["ci"][0] > 0)}}
    if a.signed:
        mine = {}
        got = summarise(fusion, body, hand["measures"], keep=mine, session=sessions_of(trials, sessions),
                        weigh_trials=True, position=position_of(trials, sessions), signed=True)
        d = paired_difference(y, mine["proba"]["signed"], mine["proba"]["position"], who, 2000, 0)
        results = {**results, "candidate": "signed", "signed_models": got["models"], "signed_minus_position": d,
                   "rule": {"text": "deliver signed only if signed minus position is positive and its interval "
                                    "excludes zero, on seeds 1 to 5 and again on seeds 6 to 10",
                            "passes_on_these_seeds": bool(d["ci"][0] > 0)}}
    if a.similar:
        mine = {}
        got = summarise(fusion, body, hand["measures"], keep=mine, session=sessions_of(trials, sessions),
                        weigh_trials=True, position=position_of(trials, sessions), similar=True)
        d = paired_difference(y, mine["proba"]["similar"], mine["proba"]["position"], who, 2000, 0)
        results = {**results, "candidate": "similar", "similar_models": got["models"], "similar_minus_position": d,
                   "rule": {"text": "deliver similar only if similar minus position is positive and its interval "
                                    "excludes zero, on seeds 1 to 5 and again on seeds 6 to 10",
                            "passes_on_these_seeds": bool(d["ci"][0] > 0)}}
    if a.phase:
        args = dict(session=sessions_of(trials, sessions), weigh_trials=True)
        pos = position_of(trials, sessions)
        mine, theirs = {}, {}
        got = summarise(fusion, body, hand["measures"], keep=mine,
                        position=np.column_stack([pos, phase_of(trials, sessions, Path(a.sessions) / "sessions")]), **args)
        summarise(fusion, body, hand["measures"], keep=theirs, position=pos, **args)
        d = paired_difference(y, mine["proba"]["position"], theirs["proba"]["position"], who, 2000, 0)
        results = {**results, "candidate": "phase", "phase_models": got["models"], "phase_minus_position": d,
                   "rule": {"text": "deliver phase only if phase minus position is positive and its interval "
                                    "excludes zero, on seeds 1 to 5 and again on seeds 6 to 10",
                            "passes_on_these_seeds": bool(d["ci"][0] > 0)}}
    if a.late:
        args = dict(session=sessions_of(trials, sessions), weigh_trials=True)
        pos = position_of(trials, sessions)
        mine, theirs = {}, {}
        got = summarise(fusion, body, hand["measures"], keep=mine,
                        position=np.column_stack([pos, late_of(trials, sessions, Path(a.sessions) / "sessions")]), **args)
        summarise(fusion, body, hand["measures"], keep=theirs, position=pos, **args)
        d = paired_difference(y, mine["proba"]["position"], theirs["proba"]["position"], who, 2000, 0)
        results = {**results, "candidate": "late", "late_models": got["models"], "late_minus_position": d,
                   "rule": {"text": "deliver late only if late minus position is positive and its interval "
                                    "excludes zero, on seeds 1 to 5 and again on seeds 6 to 10",
                            "passes_on_these_seeds": bool(d["ci"][0] > 0)}}
    if a.peak_variants:
        args = dict(session=sessions_of(trials, sessions), weigh_trials=True, position=position_of(trials, sessions))
        theirs = {}
        summarise(fusion, body, hand["measures"], keep=theirs, **args)
        raw = [load(f) for f in a.peak_variants.split(",")]
        variants = {}
        for end in (4, 6):
            for w in (0, 0.25, 0.5, 0.75, 1):
                mine = {}
                got = summarise(*[pooled(r, end, w) for r in raw], hand["measures"], keep=mine, **args)
                assert np.array_equal(mine["y"], theirs["y"]) and np.array_equal(mine["who"], theirs["who"])
                d = paired_difference(y, mine["proba"]["position"], theirs["proba"]["position"], who, 2000, 0)
                variants[f"end{end}_peak{w}"] = {"balanced_accuracy": got["models"]["position"]["balanced_accuracy"],
                                                 "difference": d["difference"], "ci": d["ci"]}
        results = {**results, "peak_variants": variants}
    Path(a.out).write_text(json.dumps(confirm._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
