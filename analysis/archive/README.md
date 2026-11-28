# analysis/archive/: closed questions

Scripts of questions that were answered and that neither the delivered model, `analysis/reproduce/`, the
article nor `stimulus/` needs any more. They are kept as they ran, with their tests, so that every result of
[`docs/RESULTATS.md`](../../docs/RESULTATS.md) can still be traced to its code.

```bash
python analysis/archive/analysis/<file>.py --help      # each docstring states its question and its rule
python -m pytest analysis/archive/tests                # their tests (not in the default `python -m pytest`)
```

`journal/` holds the work notes written along the project (in French): the decisions as they were taken,
before `docs/RESULTATS.md` recorded them, and the full text of two parts that `docs/` now sums up:
the 44 tests of the model (`RESULTATS_MODELE_DETAIL.md`) and the literature behind them
(`ETAT_DE_L_ART_MODELE_DETAIL.md`).

| Files | What they answered |
|---|---|
| `explore.py`, `clean_check.py`, `data_overview.py`, `multimodal_explore.py`, `repeats.py` | Exploration before the frozen split: the EEG setting chosen blind, the cardiac cleaning, the dataset |
| `checks.py`, `counter.py`, `hep.py`, `heart_shape.py`, `exponents.py`, `coupling.py`, `sdg.py` | Further tests of H1 to H3 and of brain-heart coupling |
| `bbbd.py`, `pavlov.py`, `openneuro_fetch.py` | External recordings for the alignment (BBBD, Pavlov et al. 2022): tested, not kept |
| `ensemble.py`, `finetune.py`, `holdout.py`, `intersubject.py`, `scalp.py` | Changes of the multimodal model: tested, not kept |
| `video_features.py` | Low-level features of the clips (luminance, motion, colour) |
| `heart_tune.py`, `body_tune.py`, `lora.py` | The pre-trained encoders fine-tuned with the alignment (whole, or with LoRA): tested, not kept (`pretrain_seeds.py --heart-tuned` still reaches them here) |
| `stack_variants.py` | The fifteenth to the forty-fourth changes tested against the delivered model, each with its rule (`analysis/stack.py` before 25 November 2026; `analysis/stack.py` now keeps only the delivered model) |
| `jepa_reg.py`, `jepa_lag_body.py`, `fusion_nobrain.py` | Forty-sixth, forty-ninth and fifty-second tests (27 November 2026): regularisers against the collapse of the JEPA, one lag per body signal (withdrawn before any result), the fusion regression without the brain: none kept |
