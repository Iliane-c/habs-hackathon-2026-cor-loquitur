# analysis/: one file per question, grouped by role

Every script states its question, its rule (written before its first run) and its command in its own
docstring; `python analysis/<folder>/<file>.py --help` lists its options. The results are in
[`docs/RESULTS.md`](../docs/RESULTS.md).

**Start with** [`reproduce/`](reproduce/README.md): one command per finding reruns H1 to H3, the
model's score, what it reads, and `two_parts.py` puts every signal and the model on the clip's part and the
person's part of arousal, the thread of the project.

| Folder | What it holds |
|---|---|
| [`reproduce/`](reproduce/README.md) | the main findings and their figures, from the result files |
| `representation/` | the learned encoders of the delivered model |
| `measures/` | per-trial measures, the leak-free decoding and the session shift |
| `hypotheses/` | H1 to H3, their replication and the brain-heart coupling |
| `readout/` | what the model reads |
| `experiments/` | the last tests of the model, one file each |
| `config/` | the frozen split, settings and cleaning subset, fixed before any result (do not edit) |
| [`archive/`](archive/README.md) | closed questions that nothing needs any more, and the work notes |

The modules import each other by their bare name (`import stack`): a script puts `analysis/` on
`sys.path`, then `import analysis_paths` adds every role folder ([`analysis_paths.py`](analysis_paths.py)).

## `representation/`: the learned encoders of the delivered model

| File | Role |
|---|---|
| `inputs.py` | Windows of EEG, heart, breathing and skin around each trial, and the lagged body windows |
| `align.py`, `fusion.py`, `pretrain.py` | The contrastive alignment of the signals (inspired by CLIP) and the regression on its embeddings |
| `pretrain_seeds.py` | Trains the alignment on several seeds and keeps the out-of-fold probabilities (the seed files) |
| `jepa.py` | The predictive member (inspired by JEPA): each signal predicted from the others |
| `heart_raw.py`, `heart_encoder.py`, `body_encoders.py` | The frozen pre-trained encoders: HuBERT-ECG for the heart, Mantis for breathing and skin |
| `stack.py` | The score of the delivered model, a mean of five members, and of each member |
| `blend.py`, `negatives.py`, `ranking.py`, `variants.py` | Helpers of the training (pairwise regression, negatives, input variants), with changes tested and not kept |

## `measures/`: per-trial measures

| File | Role |
|---|---|
| `decode.py` | Per-trial measures with every leak closed, and the video-identity reference (0.697) |
| `multimodal.py` | Does the EEG exponent tell arousal apart beyond the body signals? The body signals of the model |
| `extras.py`, `respiration.py` | Oscillations, eye movements and breathing as controls of H1 and H3 |
| `threshold.py` | The session shift applied to the model's probabilities |

## `hypotheses/`: H1 to H3

| File | Question |
|---|---|
| `confirm.py` | The confirmatory mixed models of H1 to H3, run once on the confirmation participants |
| `faced.py` | Does H1 hold on an independent dataset (FACED, Chen et al. 2023)? |
| `multiplicity.py` | Every test run on the confirmation set, and how much to trust a small effect |
| `coupling_personal.py` | Does the brain-heart co-movement carry the person's part of arousal? (exploratory) |
| `coupling_equivalence.py` | Is that link, if any, smaller than what the model reads? (exploratory equivalence test) |

## `readout/`: what the model reads

| File | Question |
|---|---|
| `ceiling.py` | How much of a rating can any model predict? |
| `components.py` | Does the body read the arousal everyone shares, or the person's own deviation? |
| `readability.py` | Is how well a person can be read a stable trait across days? |
| `crowd.py` | How many viewers' bodies does it take to rate a clip? (exploratory) |
| `levels.py` | At which level do the signals follow arousal: the video, or the person? |

## `experiments/`: the last tests of the model

| File | Test (`docs/RESULTS.md`, section 8.2) |
|---|---|
| `jepa_lag.py`, `jepa_lag_long.py` | The predictive member with the body read 2 to 8 s after the brain (tests 45 to 49) |
| `fusion_c.py` | The regularisation C of the fusion chosen by inner validation (test 51) |
| `members_loo.py` | Each member removed in turn (test 53) |
| `longer.py` | A longer alignment |
| `article_figures.py` | Earlier figures of the article, drawn from the result files only |
