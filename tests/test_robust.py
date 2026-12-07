"""ADR-0015 G3 tests: augmentation is really applied to training batches only (F35), each appearance change,
label smoothing, the sweep configs, a smoke run, and the target-dev selection rule. Synthetic images only."""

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
from src.data.augment import augment_batch, build_augmentation, jpeg_reencode
from src.data.dataset import make_dataset
from src.tracking import flatten
from tests.fixtures_data import isolated_workspace, make_tiny_dataset

AUG = "configs/robust/mobilenetv2_aug.yaml"
TINY = ["data.image_size=[32,32]", "model.weights=null", "model.dense_units=8", "training.batch_size=8"]


@pytest.fixture
def image_df(tmp_path):
    rng = np.random.default_rng(0)
    paths = []
    for i in range(8):
        grid = rng.integers(40, 220, size=(5, 6), dtype=np.uint8)
        path = tmp_path / f"{i}.jpeg"
        Image.fromarray(grid, mode="L").resize((48, 40), Image.Resampling.BICUBIC).save(path, quality=95)
        paths.append(str(path))
    return pd.DataFrame({"path": paths, "y": [0, 1] * 4})


def batch(df, cfg, training):
    x, _ = next(iter(make_dataset(df, cfg, training=training, seed=1)))
    return x.numpy()


def test_augmentation_changes_training_batches_only(image_df):
    on = load_config(AUG, TINY + ["training.shuffle_buffer=1"])
    off = load_config(AUG, TINY + ["training.shuffle_buffer=1", "data.augmentation.enabled=false"])
    x_eval_on, x_eval_off = batch(image_df, on, False), batch(image_df, off, False)
    np.testing.assert_array_equal(x_eval_on, x_eval_off)  # validation / hold-out / test never augmented
    x_train_on, x_train_off = batch(image_df, on, True), batch(image_df, off, True)
    assert x_train_on.shape == x_train_off.shape == (8, 32, 32, 1)
    assert not np.allclose(x_train_on, x_train_off)  # F35: it is really applied now
    assert x_train_on.min() >= 0 and x_train_on.max() <= 1


def test_each_appearance_change_does_something():
    import tensorflow as tf

    x = tf.random.uniform((4, 32, 32, 1), 0.2, 0.8, seed=0)
    for key, value in (("brightness", 0.3), ("gamma", 0.5), ("noise_std", 0.2)):
        out = augment_batch(x, None, {key: value}, channels=1).numpy()
        assert not np.allclose(out, x.numpy()), key
    blurred = augment_batch(x, None, {"blur_prob": 1.0, "blur_sigma": 1.5}, channels=1).numpy()
    assert blurred.std() < x.numpy().std()  # blur smooths the random pixels
    image = tf.cast(x[0] * 255, tf.uint8)
    out = jpeg_reencode(image, {"jpeg_quality": [60, 95]}, seed=0)
    assert out.dtype == tf.uint8 and out.shape == image.shape


def test_augmentation_layers_have_no_flip_and_skip_switched_off_ones():
    cfg = load_config(AUG)
    names = [type(layer).__name__ for layer in build_augmentation(cfg, seed=0).layers]
    assert names == ["RandomRotation", "RandomZoom", "RandomContrast"]  # translate 0: skipped; never a flip
    cfg["data"]["augmentation"].update(rotation_deg=0, zoom=0, contrast=0)
    assert build_augmentation(cfg, seed=0) is None


def test_label_smoothing_only_when_asked():
    import keras

    from src.models.custom_cnn import compile_model

    def loss_of(cfg):
        model = keras.Sequential([keras.Input((2,)), keras.layers.Dense(1, activation="sigmoid")])
        return compile_model(model, cfg).loss

    assert (
        loss_of(load_config("configs/mobilenetv2.yaml")) == "binary_crossentropy"
    )  # finished runs: unchanged
    loss = loss_of(load_config("configs/robust/mobilenetv2_aug_reg.yaml"))
    assert loss.get_config()["label_smoothing"] == pytest.approx(0.1)


ALLOWED = {
    "aug": lambda k: k.startswith("data.augmentation."),
    "aug_reg": lambda k: k.startswith("data.augmentation.")
    or k in {"model.dropout", "training.label_smoothing"},
    "aug_reg_long": lambda k: k.startswith("data.augmentation.")
    or k in {"model.dropout", "training.label_smoothing", "training.epochs", "training.fine_tune.epochs"},
}


@pytest.mark.parametrize("model", ["densenet121", "mobilenetv2"])
@pytest.mark.parametrize("variant", list(ALLOWED))
def test_sweep_configs_change_only_their_declared_settings(model, variant):
    base = flatten(load_config(f"configs/{model}.yaml"))
    new = flatten(load_config(f"configs/robust/{model}_{variant}.yaml"))
    changed = {k for k in base.keys() | new.keys() if base.get(k) != new.get(k)}
    assert changed and all(ALLOWED[variant](k) for k in changed), sorted(changed)
    assert "label_smoothing" not in load_config("configs/base.yaml")["training"]  # base.yaml untouched


def test_smoke_training_with_augmentation_and_label_smoothing(tmp_path, monkeypatch):
    make_tiny_dataset(tmp_path / "data" / "raw")
    with isolated_workspace(tmp_path):
        for module in (inventory, split):
            monkeypatch.setattr(sys, "argv", [module.__name__])
            assert module.main() == 0
        args = ["--config", "configs/robust/mobilenetv2_aug_reg.yaml", "--smoke"]
        monkeypatch.setattr(sys, "argv", ["src.train", *args, *[a for kv in TINY for a in ("--set", kv)]])
        assert train.main() == 0
        run = mlflow.search_runs(experiment_names=["smoke-tests"], output_format="list")[0]
        assert run.data.params["training.label_smoothing"] == "0.1"
        assert run.data.params["data.augmentation.enabled"] == "True"
    mlflow.set_tracking_uri(None)


# ------------------------------------------------------------------------------------- selection rule
def table(rows):
    return pd.DataFrame(
        rows, columns=["model", "variant", "stem", "holdout_auc", "dev_auc", "dev_diff", "dev_diff_ci_low"]
    )


def test_decide_keeps_only_guarded_significant_gains_and_picks_the_best():
    t = table(
        [
            ("d", "base", "d", 0.998, 0.960, 0.0, 0.0),
            ("d", "aug", "d_aug", 0.997, 0.975, 0.015, 0.004),  # replaces base
            ("d", "aug_reg", "d_aug_reg", 0.985, 0.990, 0.030, 0.010),  # guard fails (hold-out < 0.99)
            ("m", "base", "m", 0.998, 0.965, 0.0, 0.0),
            ("m", "aug", "m_aug", 0.998, 0.980, 0.015, -0.002),  # CI includes 0
        ]
    )
    out, winner = rs.decide(t, 0.99)
    assert winner == "d_aug"
    assert list(out["replaces_base"]) == [False, True, False, False, False]
    assert rs.decide(t.assign(dev_diff_ci_low=-0.01), 0.99)[1] is None  # nothing significant: G4 next


def test_find_run_ignores_superseded_runs_and_refuses_duplicates():
    from types import SimpleNamespace as NS

    def run(seed, superseded=False):
        tags = {"reproducible": "True", **({"superseded": "true"} if superseded else {})}
        return NS(data=NS(params={"seed": str(seed)}, tags=tags))

    class Client:
        def __init__(self, runs):
            self.runs = runs

        def get_experiment_by_name(self, name):
            return NS(experiment_id="1")

        def search_runs(self, ids, filter_string):
            return self.runs

    cfg = load_config("configs/generalisation.yaml")
    kept = run(42)
    assert rs.find_run(Client([run(42, superseded=True), kept, run(43)]), cfg, "x") is kept
    with pytest.raises(RuntimeError, match="exactly one"):
        rs.find_run(Client([run(42), run(42)]), cfg, "x")


def test_auc_diff_ci_detects_a_real_gain():
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1], 100)
    groups = np.arange(200).astype(str)
    base = y * 0.3 + rng.normal(0, 0.3, 200)
    better = y * 1.0 + rng.normal(0, 0.3, 200)
    d, lo, hi = rs.auc_diff_ci(y, groups, better, base, replicates=300, seed=0, level=0.95)
    assert d > 0 and lo > 0 and lo <= d <= hi


def test_run_selection_end_to_end_with_fake_models(monkeypatch):
    cfg = load_config("configs/generalisation.yaml")
    cfg["final_eval"]["bootstrap"]["replicates"] = 100
    rng = np.random.default_rng(1)
    n = 80
    sets = {
        s: pd.DataFrame(
            {
                "path": [f"{s}{i}" for i in range(n)],
                "y": np.tile([0, 1], n // 2),
                "patient_id": [f"{s}p{i}" for i in range(n)],
            }
        )
        for s in ("holdout", "target-dev")
    }
    strength = {"densenet121": 1.0, "densenet121_aug": 3.0, "mobilenetv2": 1.0}  # only densenet121_aug helps
    noise = {s: rng.normal(0, 0.5, n) for s in sets}

    def fake_predict(net, df, rcfg):
        s = "holdout" if df["path"].iloc[0].startswith("holdout") else "target-dev"
        k = 6.0 if s == "holdout" else strength.get(net, 1.0)
        return 1 / (1 + np.exp(-(df["y"].to_numpy() * k - k / 2 + noise[s])))

    monkeypatch.setattr(rs, "eval_sets", lambda c: sets)
    monkeypatch.setattr(rs, "predict", fake_predict)
    predictors = {stem: (stem, None) for _, _, stem in rs.config_stems(cfg)}
    out, winner, verdict = rs.run_selection(cfg, predictors)
    assert winner == "densenet121_aug" and not verdict["H12"]  # mobilenetv2_aug did not improve
    text = rs.render_report(out, winner, verdict, cfg)
    assert "`densenet121_aug`" in text and "| mobilenetv2 | aug_reg_long |" in text
