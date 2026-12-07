"""Step 2.2 tests: one change per fix config, augmentation safety, class weights, stability, smoke runs."""

import sys
from pathlib import Path

import mlflow
import numpy as np
import pytest

from src import compare_runs, train
from src.config import load_config
from src.data import inventory, split
from src.data.augment import build_augmentation
from src.tracking import flatten
from tests.fixtures_data import isolated_workspace, make_tiny_dataset

FIXES = sorted(Path("configs/fixes").glob("*.yaml"))
TINY = ["data.image_size=[32,32]", "model.filters=[4,8]", "model.dense_units=8", "training.batch_size=8"]


@pytest.mark.parametrize("path", FIXES, ids=[p.stem for p in FIXES])
def test_each_fix_changes_exactly_one_setting(path):
    """Rule 1 of step 2.2: compare ONE change at a time against the baseline."""
    base = flatten(load_config("configs/custom_cnn.yaml"))
    fix = flatten(load_config(path))
    changed = sorted(k for k in base.keys() | fix.keys() if base.get(k) != fix.get(k))
    assert len(changed) == 1, f"{path.name} changes {changed}"


def test_augmentation_has_no_flip_and_keeps_shape():
    cfg = load_config("configs/fixes/augment.yaml")
    aug = build_augmentation(cfg, seed=1)
    names = [type(layer).__name__ for layer in aug.layers]
    assert not any("Flip" in n for n in names), names  # anatomy: heart on the left
    import tensorflow as tf

    x = tf.random.uniform((4, 32, 32, 1))
    y = aug(x, training=True)
    assert y.shape == x.shape
    assert not np.allclose(y.numpy(), x.numpy())  # it really changes the images
    assert build_augmentation(load_config("configs/custom_cnn.yaml"), seed=1) is None  # off by default


def test_balanced_class_weights():
    w = train.class_weights([1, 1, 1, 0], "balanced")
    assert w == pytest.approx({0: 2.0, 1: 4 / 6})
    assert train.class_weights([1, 0], "none") is None
    with pytest.raises(ValueError):
        train.class_weights([1, 0], "heavy")


def test_stability_metrics():
    history = [{"val_auc": a, "val_loss": loss} for a, loss in ((0.5, 5.0), (0.95, 0.2), (0.97, 0.1))]
    s = train.stability_metrics(history)
    assert s["stability.bad_epochs"] == 1 and s["stability.val_auc_last"] == 0.97
    assert s["stability.early_dead"] == 1  # pre-registered measure (ADR-0009 addendum 1)
    assert train.stability_metrics([]) == {}


def test_bn_momentum_comes_from_config_with_the_baseline_default():
    from src.models.custom_cnn import KERAS_DEFAULT_BN_MOMENTUM, build_custom_cnn

    def momenta(path):
        cfg = load_config(path, ["data.image_size=[32,32]", "model.filters=[4]"])
        model = build_custom_cnn(cfg)
        return {layer.momentum for layer in model.layers if type(layer).__name__ == "BatchNormalization"}

    assert momenta("configs/custom_cnn.yaml") == {KERAS_DEFAULT_BN_MOMENTUM} == {0.99}
    assert momenta("configs/fixes/bn_momentum.yaml") == {0.9}
    assert momenta("configs/custom_cnn_v2.yaml") == {0.9}


@pytest.mark.parametrize(
    ("config", "expected_hash"),
    [
        ("configs/fixes/lr_plateau.yaml", "f5a3f74e"),
        ("configs/fixes/class_weights.yaml", "7d76d71f"),
        ("configs/fixes/augment.yaml", "5192e6e3"),
        ("configs/fixes/pad_resize.yaml", "6316ae4f"),
    ],
)
def test_finished_official_runs_keep_their_keys(config, expected_hash):
    """Their checkpoints on Drive are found by this hash: if it changes, a rerun would retrain them."""
    assert train.config_hash(load_config(config)) == expected_hash


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    root = tmp_path_factory.mktemp("fixes")
    make_tiny_dataset(root / "data" / "raw")
    with isolated_workspace(root), pytest.MonkeyPatch.context() as mp:
        for module in (inventory, split):
            mp.setattr(sys, "argv", [module.__name__])
            assert module.main() == 0
        yield root
    mlflow.set_tracking_uri(None)


@pytest.mark.parametrize("path", FIXES, ids=[p.stem for p in FIXES])
def test_every_fix_config_trains(workspace, monkeypatch, path):
    args = ["--config", str(path), "--smoke"] + [a for kv in TINY for a in ("--set", kv)]
    monkeypatch.setattr(sys, "argv", ["src.train", *args])
    assert train.main() == 0
    run = mlflow.search_runs(
        experiment_names=["smoke-tests"],
        filter_string=f"tags.config_stem = '{path.stem}'",
        output_format="list",
    )[0]
    assert "lr" in run.data.metrics and "stability.bad_epochs" in run.data.metrics
    if path.stem == "class_weights":
        assert {"class_weight.0", "class_weight.1"} <= run.data.params.keys()


def test_comparison_table_from_mlflow(workspace, monkeypatch, capsys):
    monkeypatch.setattr(
        sys, "argv", ["src.compare_runs", "--experiment", "smoke-tests", "--run-type", "smoke"]
    )
    assert compare_runs.main() == 0
    out = capsys.readouterr().out
    for path in FIXES:
        assert f"| {path.stem} |" in out
    assert (workspace / "artifacts" / "reports" / "smoke-tests_comparison.md").is_file()
