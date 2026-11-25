# analysis/: one file per question

Every script states its question, its rule (written before its first run) and its command in its own
docstring; `python analysis/<file>.py --help` lists its options. The results are in
[`docs/RESULTATS.md`](../docs/RESULTATS.md). Scripts of questions that were closed and that nothing
here needs any more are in [`analysis/archive/`](archive/README.md). The frozen split, settings and
cleaning subset, fixed before any result, are in `analysis/config/` (do not edit).

**Start with** [`analysis/reproduce/`](reproduce/README.md): one command reruns the four main findings on the
arousal model from the files below, and `two_parts.py` puts every signal and the model on the
clip's part and the person's part of arousal, the thread of the project.

## The four findings on the arousal model

| File | Question |
|---|---|
| `stack.py` | The score of the delivered model, a mean of five models of different kinds, and of each member (the changes tested against it: `analysis/archive/analysis/stack_variants.py`) |
| `ceiling.py` | How much of a rating can any model predict? |
| `components.py` | Does the body read the arousal everyone shares, or the person's own deviation? |
| `readability.py` | Is how well a person can be read a stable trait across days? |
| `crowd.py` | How many viewers' bodies does it take to rate a clip? (exploratory) |
| `coupling_personal.py` | Does the brain-heart co-movement carry the person's part of arousal? (exploratory) |
| `coupling_equivalence.py` | Is that link, if any, smaller than what the model reads? (exploratory equivalence test) |

## Hypotheses H1 to H3 (brain and heart aperiodic activity)

| File | Question |
|---|---|
| `confirm.py` | The confirmatory mixed models of H1 to H3, run once on the confirmation participants |
| `extras.py`, `respiration.py` | Do oscillations, eye movements or breathing explain the links of H1 and H3? |
| `multimodal.py` | Does the EEG exponent tell arousal apart beyond the body signals? |
| `levels.py` | At which level do the signals follow arousal: the video, or the person? |
| `faced.py` | Does H1 hold on an independent dataset (FACED, Chen et al. 2023)? |
| `multiplicity.py` | Every test run on the confirmation set, and how much to trust a small effect |
| `figures.py` | The figures of the article, drawn from the result files only |

## Building blocks of the delivered model

| File | Role |
|---|---|
| `inputs.py` | Windows of EEG, heart, breathing and skin around each trial |
| `align.py`, `fusion.py`, `pretrain.py` | The contrastive alignment of the signals and the regression on its embeddings |
| `pretrain_seeds.py` | Trains the alignment on several seeds and keeps the out-of-fold probabilities (the seed files) |
| `jepa.py` | The joint-embedding predictive objective of the fifth member |
| `heart_raw.py`, `heart_encoder.py`, `body_encoders.py` | The frozen pre-trained encoders: HuBERT-ECG for the heart, Mantis for breathing and skin |
| `decode.py` | Per-trial measures with every leak closed, and the video-identity reference (0.697) |

The other files (`blend.py`, `longer.py`, `negatives.py`, `ranking.py`, `threshold.py`, `variants.py`)
hold changes of the model that were tested and not kept, next to helpers the files above and `model/`
import (the seed-file loader, the session shift, the pairwise regression of the fallback model).
