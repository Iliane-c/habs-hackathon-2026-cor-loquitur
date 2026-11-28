# Reproduce the main findings

**Question.** Can rated arousal be predicted, for people never seen, from the brain and the body alone
(EEG, heart, breathing, skin; never the eyes, never the video)? And if it stops at a modest score, why?

**Answer, in four findings** (every rule written before its first run; details in
[`docs/RESULTS.md`](../../docs/RESULTS.md), the model in [`model/MODEL_CARD.md`](../../model/MODEL_CARD.md)):

1. **Score.** The delivered model reaches a balanced accuracy of **0.567** (seeds 1–5) and **0.565**
   (seeds 6–10) on participants never seen in training; chance is 0.5. This is in line with
   cross-subject arousal in the literature. Findings 2 to 4 read the mean of its first four members
   (0.570 and 0.572): since the eye data was withdrawn (25 November 2026), the fifth, `jepa`, lowers the
   score (−0.003 [−0.008 ; +0.002] and −0.007 [−0.012 ; −0.002]); it is kept by decision (see the
   model card).
2. **Ceiling.** About half of a centred rating is reliable (two sibling videos of a theme correlate at
   0.53 across days); a perfect predictor of that part would reach about **0.75**. The video identity
   explains 34 % of the variance of a rating; the model 4 %.
3. **What the body reads.** The model's prediction correlates **0.26** with the clip's part of arousal,
   what a video gives everyone, and **0.06** with the person's part, their own deviation from it (0.25 and
   0.07 on seeds 6–10): the body reads mostly the clip's part (figure 4 below adds every signal).
4. **No stable "readability".** How closely a person's ratings follow the model is not stable from one
   day to the next (−0.18 [−0.42 ; +0.07], 57 participants; +0.44 [−0.07 ; +0.80] on 17 exploration
   participants); with a few dozen trials per session a modest stability can be neither shown nor
   excluded.

![Balanced accuracy of the delivered model and of its five members, between chance and the two references](figures/score.png)

*Figure 1. Each member and the delivered model (mean of five, then corrected per session), each averaged
over five training seeds. Dashed lines: chance, the video identity (a reference, never an
input) and the ceiling of a perfect predictor of the reliable part of a rating (grey band: its 95 %
interval).*

![Correlation of the model's prediction with the clip's part and the person's part of arousal](figures/shared_personal.png)

*Figure 2. The centred rating of each trial split into the clip's part (mean rating of the video among
the other participants) and the person's part, their deviation from it. The video only splits the
rating after the fact; it is never a model input.*

## The hypotheses H1 to H3

Frozen on 11 November 2026 and tested once on the 253 confirmation participants
(`analysis/hypotheses/confirm.py`); H1 then tested again, exploratory, on FACED (`analysis/hypotheses/faced.py`; Chen et al.
2023, *Scientific Data* 10, 740).

![H1 and its cardiac controls, the replication on FACED, and H3 against its null](figures/hypotheses.png)

*Figure 3. Left: within a person, a clip rated one point more intense goes with a slightly steeper EEG
spectrum, before and after the heart's electrical field is cleaned out, and with heart covariates.
Middle: the same effect in standardised units in HABS and in FACED, where it is absent. Right: the
slope of the EEG exponent on heart-rate change within each person (blue) against 200 pairings of one
person's brain with the heart of another who watched the same clip (grey): the coupling is personal,
not set by the clip.*

## The clip's part and the person's part

Each rating split into what the clip makes everyone feel and the person's own deviation from it, with one
shared function (`clip_part`, `stimulus/targets.py`). `two_parts.py` reruns Q3 of the stimulus module as
registered, passes the delivered model through the same regression, and measures the agreement of the
project's two definitions of the clip's part (r = 0.96 on 10 247 trials).

![Each signal and the delivered model on the clip's part and on the person's part of arousal](figures/two_parts.png)

*Figure 4. Slope of each reader on the two parts, within each person, with 95 % intervals resampling people
and videos together; filled when the reader follows that part by its rule. The model (descriptive, on the
10 247 trials it shares with Q3) reads the clip's part at +0.19 [+0.15 ; +0.23] and the person's part at
+0.04 [+0.02 ; +0.05]. The pupil stays as registered in Q3; the organisers reported the eye data
misaligned, so it is read with that reserve.*

## Run

```bash
python analysis/reproduce/model_findings.py     # the model, about one hour on a laptop CPU
python analysis/reproduce/hypotheses.py         # H1 to H3 and FACED, about half an hour
python analysis/reproduce/two_parts.py          # the clip's part and the person's part, after model_findings.py
python analysis/reproduce/figures.py            # the four figures, from out/reproduce/*.json
```

`hypotheses.py` reruns the confirmatory models with the frozen settings and 200 permutations (seed 0);
the replication needs the FACED tables of `python analysis/hypotheses/faced.py extract --data <BIDS copy of FACED>
--out out/faced`, and is skipped without them.

`model_findings.py` runs four analyses, each a documented file of `analysis/`:
`stack.py` (score, under `jepa_models`), `readability.py`, `ceiling.py` and `components.py`. It prints the two headline
numbers at the end. All outputs are aggregate values; no value of a single participant is written.
The changes tested against the delivered model, each with its rule, are in
[`analysis/archive/analysis/stack_variants.py`](../archive/analysis/stack_variants.py).

## Before: tables and seed files

The data are gated (HABS data use agreement) and never committed. Request access to
[HABSteam/multimodal-eeg-emotion](https://huggingface.co/datasets/HABSteam/multimodal-eeg-emotion),
then build, once and in this order (several hours, a GPU helps for the last two steps):

```bash
# 1. per-trial tables of the confirmation and exploration participants (extraction/)
python -m extraction.batch --split analysis/config/split_v1.json --subset confirmation --settings analysis/config/settings_v1.json \
    --clean-subset analysis/config/clean_subset_v1.json --batch 6 --out out/confirmation --data data --workers 3
python -m extraction.batch --split analysis/config/split_v1.json --subset exploration --batch 6 --out out/exploration_v2 \
    --data data --workers 3

# 2. the frozen pre-trained encoders: HuBERT-ECG (CC BY-NC 4.0) and Mantis (Apache-2.0)
hf download Edoardo-BS/hubert-ecg-base --local-dir out/hubert_ecg
hf download paris-noah/Mantis-8M --local-dir out/mantis
python analysis/representation/heart_raw.py --split analysis/config/split_v1.json --out out/ecg
python analysis/representation/heart_encoder.py embed --ecg out/ecg --weights out/hubert_ecg --out out/ecg_emb

# 3. the seed files: the model trained five times on groups of participants, keeping its out-of-fold
#    probabilities and embeddings (seeds 1-5, then 6-10 for the replication)
C="--sessions out/confirmation --extra out/exploration_v2 --split analysis/config/split_v1.json"
B="--heart-encoder out/ecg_emb --body-encoder out/mantis --cross-session"
python analysis/representation/pretrain_seeds.py $C --embeddings --seeds 1 2 3 4 5 --out out/confirmation/pretrain_seeds_gpu.json
python analysis/representation/pretrain_seeds.py $C --embeddings --seeds 6 7 8 9 10 --out out/confirmation/pretrain_seeds_gpu_new.json
python analysis/representation/pretrain_seeds.py $C $B --embeddings --seeds 1 2 3 4 5 --out out/confirmation/pretrain_seeds_combined_emb.json
python analysis/representation/pretrain_seeds.py $C $B --embeddings --seeds 6 7 8 9 10 --out out/confirmation/pretrain_seeds_combined_emb_new.json
# the fifth member: encoders trained by joint-embedding prediction, 160 epochs
python analysis/representation/pretrain_seeds.py $C --embeddings --jepa --epochs 160 --seeds 1 2 3 4 5 --out out/confirmation/pretrain_seeds_jepa160.json
python analysis/representation/pretrain_seeds.py $C --embeddings --jepa --epochs 160 --seeds 6 7 8 9 10 --out out/confirmation/pretrain_seeds_jepa160_new.json
# the fifth member as delivered since 27 November, the body read 6 s after the brain; the findings above
# were computed on 25 November with the JEPA without lag (model_findings.py --jepa/--jepa-new take either)
python analysis/representation/pretrain_seeds.py $C --embeddings --jepa --epochs 160 --jepa-lag 6 --seeds 1 2 3 4 5 --out out/confirmation/pretrain_seeds_jepa160_lag6.json
python analysis/representation/pretrain_seeds.py $C --embeddings --jepa --epochs 160 --jepa-lag 6 --seeds 6 7 8 9 10 --out out/confirmation/pretrain_seeds_jepa160_lag6_new.json
# the same, also embedding the exploration participants (replication of finding 4)
python analysis/representation/pretrain_seeds.py $C --embeddings --labelled-extra --seeds 1 2 3 4 5 --out out/confirmation/lab_fusion.json
python analysis/representation/pretrain_seeds.py $C $B --embeddings --labelled-extra --seeds 1 2 3 4 5 --out out/confirmation/lab_body.json
```

The figure's video reference is read from `out/confirmation/decode.json` (`python analysis/measures/decode.py
--sessions out/confirmation --split analysis/config/split_v1.json --out out/confirmation/decode.json`); without
that file, the documented value 0.697 is drawn.

## Environment

Python 3.12, the pinned packages of [`requirements.txt`](../../requirements.txt) and
[`requirements-dev.txt`](../../requirements-dev.txt) (torch, the encoders, matplotlib), and
[`requirements-mantis.txt`](../../requirements-mantis.txt) installed apart; the tests run with
`python -m pytest`.
