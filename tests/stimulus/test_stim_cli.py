"""End to end on the synthetic dataset, with a stand-in for the CLIP encoder."""
import json

import numpy as np

from stimulus import cli, semantic
from stimulus.config import Config


class FakeEncoder:
    """Encodes a frame by its mean colour: enough to separate the synthetic clips."""
    name = "fake"

    def encode(self, frames):
        return np.array([[f[..., 0].mean() + 1, f[..., 1].mean() + 1, f[..., 2].mean() + 1, 1.0] for f in frames])


def _write_config(tmp_path):
    path = tmp_path / "stimulus_test.json"
    path.write_text(json.dumps({"n_folds": 3, "n_repeats": 1, "n_perm": 20, "n_boot": 50, "min_raters": 3}))
    return path


def test_full_pipeline(dataset, tmp_path, monkeypatch):
    out, cfg_path = tmp_path / "out", _write_config(tmp_path)
    common = ["--data", str(dataset), "--out", str(out), "--config", str(cfg_path)]
    monkeypatch.setattr(semantic, "ClipEncoder", lambda model: FakeEncoder())

    for step in ("audit", "features", "embed", "expect"):
        cli.main([step, *common])
    cli.main(["predict", *common, "--split", str(tmp_path / "split.json")])
    cli.main(["plot", *common])

    for name in ("clip_presentation.csv", "clip_features.csv", "clip_embeddings.npz", "trial_expectation.csv",
                 "expectation.json", "stimulus_q1.json", "clip_predictions.csv", "predict.manifest.json", "stimulus_q1.png"):
        assert (out / name).exists(), name
    q1 = json.loads((out / "stimulus_q1.json").read_text())
    assert set(q1["feature_sets"]) == {"lowlevel", "semantic", "both"}
    assert q1["n_clips"] == 6 and q1["n_themes"] == 3
    assert q1["feature_sets"]["both"]["role"] == "primary" and "p_holm" in q1["feature_sets"]["lowlevel"]
    assert {"r_theme", "r_theme_plus_content", "ci", "supported"} <= set(q1["beyond_theme"])
    manifest = json.loads((out / "predict.manifest.json").read_text())
    assert manifest["config"]["n_perm"] == 20 and manifest["config_digest"]


def test_config_rejects_unknown_keys(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"n_fold": 3}))
    try:
        Config.load(bad)
    except ValueError as err:
        assert "n_fold" in str(err)
    else:
        raise AssertionError("an unknown key must be rejected")
