"""The delivered model of rated arousal (model/MODEL_CARD.md); process.py calls model/predict.py.

  predict.py            predicts every trial of the held-out participants, with the fallbacks below
  combined.py, body.py  the delivered model: the mean of five models, with the pre-trained body encoders
  fusion.py             first fallback: the earlier multimodal model
  model.py              last fallback: heart and skin only
  train.py, train_fusion.py, train_combined.py, reweight_combined.py
                        train the model files of this folder (*.json, *.npz, *.pkl)
  third_party/mantis/   the Mantis architecture, copied (Feofanov et al. 2025, Apache-2.0)
"""
