"""The delivered model of rated arousal (model/MODEL_CARD.md); process.py calls model/predict.py.

  predict.py            predicts every trial of the held-out participants
  combined.py, body.py  the delivered model: the mean of five models, with the pre-trained body encoders
  fusion.py             the numpy side of its encoders (no torch needed to predict)
  train_combined.py     trains the model files of this folder (combined_model.npz, combined_boosting.pkl)
  third_party/mantis/   the Mantis architecture, copied (Feofanov et al. 2025, Apache-2.0)
The fallback models (the earlier multimodal model and the two-signal model, with their training scripts)
were removed on 29 November 2026; they are at the git tag archive-2026-11-29-fallbacks.
"""
