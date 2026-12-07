"""ADR-0015 G4 tests: CLAHE does what it says, only when asked, and identically for training and prediction.
Synthetic images only."""

import sys

import mlflow
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src import robust_select as rs
from src import train
from src.config import load_config
from src.data import inventory, split
from src.data.clahe import clahe_numpy
from src.data.dataset import make_dataset
from src.tracking import flatten
from tests.fixtures_data import isolated_workspace, make_tiny_dataset

TINY = ["data.image_size=[32,32]", "model.weights=null", "model.dense_units=8", "training.batch_size=8"]


@pytest.fixture
def image_df(tmp_path):
    """Low-contrast images (values 100-140): CLAHE has room to stretch them."""
    rng = np.random.default_rng(0)
    paths = []
    for i in range(8):
        grid = rng.integers(100, 140, size=(5, 6), dtype=np.uint8)
        path = tmp_path / f"{i}.jpeg"
        Image.fromarray(grid, mode="L").resize((48, 40), Image.Resampling.BICUBIC).save(path, quality=95)
        paths.append(str(path))
    return pd.DataFrame({"path": paths, "y": [0, 1] * 4})


def batch(df, cfg, training):
    x, _ = next(iter(make_dataset(df, cfg, training=training, seed=1)))
    return x.numpy()


def test_clahe_numpy_raises_local_contrast_and_keeps_shape():
    rng = np.random.default_rng(0)
    image = rng.integers(110, 130, size=(64, 64, 1), dtype=np.uint8)
    out = clahe_numpy(image, 2.0, (8, 8))
    assert out.shape == image.shape and out.dtype == np.uint8
    assert out.std() > image.std()
    with pytest.raises(ValueError, match="grayscale|H, W, 1"):
        clahe_numpy(np.zeros((8, 8, 3), np.uint8), 2.0, (8, 8))


def test_pipeline_unchanged_without_the_key_and_changed_with_it(image_df):
    base = load_config("configs/mobilenetv2.yaml", TINY)
    assert "clahe" not in base["data"]  # finished runs: the old pipeline exactly
    on = load_config("configs/robust/mobilenetv2_clahe.yaml", TINY)
    x_base, x_on = batch(image_df, base, False), batch(image_df, on, False)
    assert x_base.shape == x_on.shape == (8, 32, 32, 1)
    assert not np.allclose(x_base, x_on)
    assert x_on.std() > x_base.std()  # contrast stretched
    assert x_on.min() >= 0 and x_on.max() <= 1


def test_training_and_prediction_get_the_same_clahe(image_df):
    """No training/serving skew: without augmentation, train and eval batches are identical."""
    cfg = load_config("configs/robust/mobilenetv2_clahe.yaml", TINY + ["training.shuffle_buffer=1"])
    np.testing.assert_array_equal(batch(image_df, cfg, True), batch(image_df, cfg, False))


def test_clahe_configs_change_only_data_clahe():
    for model in ("densenet121", "mobilenetv2"):
        base = flatten(load_config(f"configs/{model}.yaml"))
        new = flatten(load_config(f"configs/robust/{model}_clahe.yaml"))
        changed = {k for k in base.keys() | new.keys() if base.get(k) != new.get(k)}
        assert changed == {"data.clahe.clip_limit", "data.clahe.tiles"}, sorted(changed)
        assert new["data.clahe.clip_limit"] == 2.0 and new["data.clahe.tiles"] == [8, 8]


def test_clahe_refuses_rgb_input():
    cfg = load_config("configs/robust/mobilenetv2_clahe.yaml", ["data.channels=3"])
    with pytest.raises(ValueError, match="channels"):
        make_dataset(pd.DataFrame({"path": ["x"], "y": [0]}), cfg, training=False, seed=0)


def test_smoke_training_with_clahe(tmp_path, monkeypatch):
    make_tiny_dataset(tmp_path / "data" / "raw")
    with isolated_workspace(tmp_path):
        for module in (inventory, split):
            monkeypatch.setattr(sys, "argv", [module.__name__])
            assert module.main() == 0
        args = ["--config", "configs/robust/mobilenetv2_clahe.yaml", "--smoke"]
        monkeypatch.setattr(sys, "argv", ["src.train", *args, *[a for kv in TINY for a in ("--set", kv)]])
        assert train.main() == 0
        run = mlflow.search_runs(experiment_names=["smoke-tests"], output_format="list")[0]
        assert run.data.params["data.clahe.clip_limit"] == "2.0"
    mlflow.set_tracking_uri(None)


def test_g4_stage_uses_the_g3_rule_with_its_own_variants_and_h13(monkeypatch):
    cfg = load_config("configs/generalisation.yaml")
    cfg["robust"].update(cfg["g4"])
    cfg["final_eval"]["bootstrap"]["replicates"] = 100
    assert [s for _, _, s in rs.config_stems(cfg)] == [
        "densenet121",
        "densenet121_clahe",
        "mobilenetv2",
        "mobilenetv2_clahe",
    ]
    rng = np.random.default_rng(2)
    n = 80
    sets = {
        s: pd.DataFrame(
            {"path": [f"{s}{i}" for i in range(n)], "y": np.tile([0, 1], n // 2), "patient_id": np.arange(n)}
        )
        for s in ("holdout", "target-dev")
    }
    noise = {s: rng.normal(0, 0.5, n) for s in sets}
    strength = {"densenet121_clahe": 3.0, "mobilenetv2_clahe": 3.0}  # both improve

    def fake_predict(net, df, rcfg):
        s = "holdout" if df["path"].iloc[0].startswith("holdout") else "target-dev"
        k = 6.0 if s == "holdout" else strength.get(net, 1.0)
        return 1 / (1 + np.exp(-(df["y"].to_numpy() * k - k / 2 + noise[s])))

    monkeypatch.setattr(rs, "eval_sets", lambda c: sets)
    monkeypatch.setattr(rs, "predict", fake_predict)
    predictors = {stem: (stem, None) for _, _, stem in rs.config_stems(cfg)}
    out, winner, verdict = rs.run_selection(cfg, predictors)
    assert verdict == {"H13": True} and winner in {"densenet121_clahe", "mobilenetv2_clahe"}
    text = rs.render_report(out, winner, verdict, cfg)
    assert text.startswith("# G4 (E3): CLAHE") and "**H13** `clahe`" in text
