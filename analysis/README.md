# Reproduce the main findings

Numbers in [`docs/RESULTS.md`](../docs/RESULTS.md); the model in [`model/MODEL_CARD.md`](../model/MODEL_CARD.md).

Each finding of the paper, with the command that gives it (below).

| Finding | Value | Command |
|---|---|---|
| H1, the exponent follows arousal | +0.0049 per point [+0.0014 ; +0.0084], p = 0.007; FACED −0.0004 | `reproduce.py hypotheses` |
| H2, not a cardiac artefact | +0.0134 [+0.0065 ; +0.0202] after cleaning | `reproduce.py hypotheses` |
| H3, brain and heart covary beyond the clip | +0.0050 per bpm [+0.0029 ; +0.0071], p = 3 × 10⁻⁶ | `reproduce.py hypotheses` |
| Balanced accuracy on people never seen (seeds 1–5) | **0.574** [0.563 ; 0.585], six members before smoothing and shrunk recentring, which change it by −0.003 (0.571 as delivered); chance 0.5 | `reproduce.py delivered_figures`, `readout.py postprocess_score` |
| References | video identity 0.697; ceiling of a perfect predictor of the reliable part of a rating about **0.75**; the video explains 34 % of the variance, the model 5 % | `reproduce.py model_findings` |
| Secondary, within each person | AUC 0.598 [0.582 ; 0.612]; accuracy 0.567, macro F1 0.561; above chance for 82 % | `reproduce.py secondary_metrics` |
| What the model reads | the clip's part +0.20 [+0.15 ; +0.25], the person's part +0.04 [+0.02 ; +0.06] | `readout.py two_parts` |

The ceiling and `shared_personal.png` were computed on 25 November, with the first four members (0.570).

![Correlation of the model's prediction with the clip's part and the person's part of arousal](figures/shared_personal.png)

## Where the code is

One file per part; each runs as `python analysis/<file>.py <command> [options]`, and each command gives its
question, its rule and its options in its docstring (`--help`).

| File | Commands |
|---|---|
| `hypotheses.py` | `confirm` (H1 to H3, run once), `faced` (replication) |
| `representation.py` | the learned members (`fusion`, `jepa`, `flow`, the frozen encoders of `body`) and their inputs; `align`, `heart_raw`, `heart_encoder`, `fusion`, `pretrain_seeds` (seed files), `stack` (scores) |
| `measures.py` | `decode` (per-trial measures, video reference, session shift), `respiration`, `multimodal`, `extras` (controls of H1 and H3) |
| `readout.py` | `ceiling`, `components` (clip's or person's part), `two_parts`, `postprocess_score` (the delivered score) |
| `reproduce.py` | reruns the findings and draws the figures (below) |
| `config/` | the frozen split and settings (do not edit) |

Removed work is at the git tags `archive-2026-11-28`, `archive-2026-11-29`, `archive-2026-12-01` and
`archive-2026-12-03` (the readability across days, the rejected blend and threshold rules, the bound on
duplicate IDs).

## Run

```bash
python analysis/reproduce.py hypotheses          # H1 to H3 and FACED (~30 min)
python analysis/reproduce.py model_findings      # ceiling, components (~1 h)
python analysis/reproduce.py delivered_figures   # score and two parts of the delivered model (~2 h)
python analysis/reproduce.py figures --results out/reproduce_delivered   # the figures
python analysis/reproduce.py secondary_metrics   # AUC, share of people above chance
python analysis/reproduce.py architecture        # the two diagrams
```

FACED needs its tables first (`python analysis/hypotheses.py faced extract --data <BIDS copy> --out out/faced`);
without them its replication is skipped.

## Before: tables and seed files (once, several hours, a GPU helps)

Request access to [HABSteam/multimodal-eeg-emotion](https://huggingface.co/datasets/HABSteam/multimodal-eeg-emotion),
then `hf auth login`.

```bash
# 1. per-trial tables
S="--split analysis/config/split_v1.json"
python -m extraction.extract batch $S --subset confirmation --settings analysis/config/settings_v1.json \
    --clean-subset analysis/config/clean_subset_v1.json --batch 6 --out out/confirmation --data data --workers 3
python -m extraction.extract batch $S --subset exploration --batch 6 --out out/exploration_v2 --data data --workers 3

# 2. frozen encoders: HuBERT-ECG (CC BY-NC 4.0), Mantis (Apache-2.0)
hf download Edoardo-BS/hubert-ecg-base --local-dir out/hubert_ecg
hf download paris-noah/Mantis-8M --local-dir out/mantis
python analysis/representation.py heart_raw $S --out out/ecg
python analysis/representation.py heart_encoder --ecg out/ecg --weights out/hubert_ecg --out out/ecg_emb

# 3. seed files (seeds 1-5; add --seeds 6 7 8 9 10 and *_new names for the replication)
C="--sessions out/confirmation --extra out/exploration_v2 $S"
B="--heart-encoder out/ecg_emb --body-encoder out/mantis --cross-session"
P="python analysis/representation.py pretrain_seeds $C --embeddings"
$P --out out/confirmation/pretrain_seeds_gpu.json
$P $B --out out/confirmation/pretrain_seeds_combined_emb.json
$P --jepa --epochs 160 --jepa-lag 6 --peak-end --out out/confirmation/pretrain_seeds_jepa160_lag6_pe.json
$P --flow --flow-contrast --epochs 160 --jepa-lag 6 --peak-end --out out/confirmation/pretrain_seeds_flowcon160_lag6_pe.json
$P --jepa --epochs 160 --out out/confirmation/pretrain_seeds_jepa160.json          # the findings of 25 November
```

Python 3.12 with [`requirements.txt`](../requirements.txt) and [`requirements-dev.txt`](../requirements-dev.txt);
[`requirements-mantis.txt`](../requirements-mantis.txt) installed apart with `--no-deps`.
