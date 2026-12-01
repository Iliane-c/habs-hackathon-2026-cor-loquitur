# Reproduce the main findings

Every rule was written before its first run; the numbers are in [`docs/RESULTS.md`](../../docs/RESULTS.md),
the model in [`model/MODEL_CARD.md`](../../model/MODEL_CARD.md).

1. **Score.** The model delivered now (six members, 1 December) reaches **0.574** [0.563 ; 0.585] (seeds 1–5)
   on participants never seen; chance is 0.5. On 28 November, with five members, it reached 0.572 on both
   seed series (test 54); on 25 November, before the `jepa` lag and the muscle measures, 0.567 and 0.565. Findings 2 to 4 read its first four members of
   25 November (0.570 and 0.572).
2. **Ceiling.** About half of a centred rating is reliable; a perfect predictor of that part would reach
   about **0.75**. The video identity explains 34 % of a rating's variance, the model 4 %.
3. **What the body reads.** The prediction correlates **0.26** with the clip's part of arousal and **0.06**
   with the person's part (0.25 and 0.07 on seeds 6–10).
4. **No stable readability.** How closely a person's ratings follow the model is not stable across days
   (−0.18 [−0.42 ; +0.07], 57 participants); a modest stability can be neither shown nor excluded.

![Correlation of the model's prediction with the clip's part and the person's part of arousal](figures/shared_personal.png)

*The centred rating split into the clip's part (the video's mean rating among the other participants) and
the person's part. The video only splits the rating after the fact; it is never an input.*
The other figures (`score.png`, `hypotheses.png`, `two_parts.png`) are in the main README.

## Run

```bash
python analysis/reproduce/model_findings.py   # score, ceiling, readability, the two parts of the model (~1 h, CPU)
python analysis/reproduce/hypotheses.py       # H1 to H3 and FACED (~30 min)
python analysis/reproduce/two_parts.py        # every signal on the two parts, after model_findings.py
python analysis/reproduce/figures.py          # the four figures, from out/reproduce/*.json
python analysis/reproduce/architecture.py     # the two diagrams of the model

# score.png and two_parts.png, for the model delivered now (six members, seed files of test 61; seeds 1-5, ~2 h)
python analysis/reproduce/delivered_figures.py
python analysis/reproduce/figures.py --results out/reproduce_delivered
```

The committed `score.png` and `two_parts.png` come from these last two lines: the delivered model reaches
0.574 [0.563 ; 0.585] and reads the clip's part at +0.20 [+0.15 ; +0.25], the person's part at
+0.04 [+0.02 ; +0.06]; it explains 5 % of the variance of centred ratings.

FACED (Chen et al. 2023) needs its tables first: `python analysis/hypotheses/faced.py extract --data <BIDS
copy> --out out/faced`; without them the replication is skipped. All outputs are aggregate values.

## Before: tables and seed files

The data are gated: request access to
[HABSteam/multimodal-eeg-emotion](https://huggingface.co/datasets/HABSteam/multimodal-eeg-emotion), then
`hf auth login`. Build once, in this order (several hours; a GPU helps for step 3):

```bash
# 1. per-trial tables (downloads, extracts and deletes in batches)
python -m extraction.batch --split analysis/config/split_v1.json --subset confirmation --settings analysis/config/settings_v1.json \
    --clean-subset analysis/config/clean_subset_v1.json --batch 6 --out out/confirmation --data data --workers 3
python -m extraction.batch --split analysis/config/split_v1.json --subset exploration --batch 6 --out out/exploration_v2 \
    --data data --workers 3

# 2. the frozen encoders: HuBERT-ECG (CC BY-NC 4.0) and Mantis (Apache-2.0)
hf download Edoardo-BS/hubert-ecg-base --local-dir out/hubert_ecg
hf download paris-noah/Mantis-8M --local-dir out/mantis
python analysis/representation/heart_raw.py --split analysis/config/split_v1.json --out out/ecg
python analysis/representation/heart_encoder.py --ecg out/ecg --weights out/hubert_ecg --out out/ecg_emb

# 3. the seed files: each member trained on groups of participants, out-of-fold outputs kept
#    (seeds 1-5; the same with --seeds 6 7 8 9 10 and *_new names for the replication)
C="--sessions out/confirmation --extra out/exploration_v2 --split analysis/config/split_v1.json --seeds 1 2 3 4 5"
B="--heart-encoder out/ecg_emb --body-encoder out/mantis --cross-session"
python analysis/representation/pretrain_seeds.py $C --embeddings --out out/confirmation/pretrain_seeds_gpu.json
python analysis/representation/pretrain_seeds.py $C $B --embeddings --out out/confirmation/pretrain_seeds_combined_emb.json
python analysis/representation/pretrain_seeds.py $C --embeddings --jepa --epochs 160 --out out/confirmation/pretrain_seeds_jepa160.json
python analysis/representation/pretrain_seeds.py $C --embeddings --jepa --epochs 160 --jepa-lag 6 --out out/confirmation/pretrain_seeds_jepa160_lag6.json
python analysis/representation/pretrain_seeds.py $C --embeddings --labelled-extra --out out/confirmation/lab_fusion.json
python analysis/representation/pretrain_seeds.py $C $B --embeddings --labelled-extra --out out/confirmation/lab_body.json
```

The JEPA with `--jepa-lag 6` is the member delivered since 27 November; the findings were computed on 25
November without the lag (`model_findings.py --jepa` takes either). The last two lines serve the replication
of finding 4. The figure's video reference comes from `analysis/measures/decode.py` (0.697 if absent).
Environment: Python 3.12, [`requirements.txt`](../../requirements.txt) (with `huggingface_hub`),
[`requirements-dev.txt`](../../requirements-dev.txt), and [`requirements-mantis.txt`](../../requirements-mantis.txt)
installed apart with `--no-deps`.
