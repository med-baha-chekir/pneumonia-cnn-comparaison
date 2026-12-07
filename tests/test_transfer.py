"""Step 2.3 tests (ADR-0010): transfer models, channel replication, ImageNet scaling, freezing, two stages.

CI-safe: models are built with weights=None (no ImageNet download), tiny images, CPU.
The real ImageNet weights are checked by `test_imagenet_weights_load_into_our_graph`, which only runs when
ALLOW_IMAGENET_DOWNLOAD=1 (Colab launcher cell 12, before training).
"""

import json
import os
import sys

import mlflow
import numpy as np
import pytest

from src import train
from src.config import load_config
from src.data import inventory, split
from src.models.transfer import build_transfer, trainable_params, unfreeze_from
from tests.fixtures_data import isolated_workspace, make_tiny_dataset

CONFIGS = ["configs/mobilenetv2.yaml", "configs/densenet121.yaml"]
IDS = ["mobilenetv2", "densenet121"]
LAST_BASE_LAYER = {"mobilenetv2": "out_relu", "densenet121": "relu"}
TINY = ["data.image_size=[32,32]", "model.weights=null", "model.dense_units=8", "training.batch_size=8"]
HEAD = {"gap", "head_drop1", "head_dense", "head_drop2", "pneumonia_prob"}


def tiny_model(path, extra=()):
    cfg = load_config(path, TINY + list(extra))
    return cfg, build_transfer(cfg)


def submodel(model, layer_name):
    import keras

    return keras.Model(model.input, model.get_layer(layer_name).output)


def is_bn(layer):
    return type(layer).__name__ == "BatchNormalization"


@pytest.fixture(params=CONFIGS, ids=IDS)
def built(request):
    """A fresh tiny model per test (some tests change trainable flags)."""
    return tiny_model(request.param)


def test_one_channel_input_is_copied_to_three(built):
    _, model = built
    assert model.input.shape[1:] == (32, 32, 1)  # the API sends grayscale images, like training
    x = np.random.default_rng(0).random((2, 32, 32, 1), dtype=np.float32)
    rgb = submodel(model, "gray_to_rgb")(x).numpy()
    assert rgb.shape == (2, 32, 32, 3)
    np.testing.assert_array_equal(rgb, np.repeat(x, 3, axis=-1))


def test_imagenet_scaling_matches_keras_preprocess_input(built):
    """Our in-model scaling of [0, 1] pixels == the official preprocess_input on [0, 255] pixels."""
    from keras.applications import densenet, mobilenet_v2

    cfg, model = built
    official = {"mobilenetv2": mobilenet_v2, "densenet121": densenet}[cfg["model"]["name"]].preprocess_input
    x = np.random.default_rng(1).random((2, 32, 32, 1), dtype=np.float32)
    ours = submodel(model, "imagenet_scale")(x).numpy()
    expected = official(np.repeat(x, 3, axis=-1) * 255.0)
    np.testing.assert_allclose(ours, expected, atol=1e-5)


def test_stage_fe_freezes_the_whole_base(built):
    _, model = built
    for layer in model.layers:
        assert layer.trainable == (layer.name in HEAD), layer.name
    head_params = sum(int(np.prod(w.shape)) for n in HEAD for w in model.get_layer(n).weights)
    assert trainable_params(model) == head_params < model.count_params()


def test_stage_ft_unfreezes_from_the_named_layer_but_never_batchnorm(built):
    cfg, model = built
    X = unfreeze_from(model, cfg["model"]["unfreeze_from"])
    assert model.layers[X].name == cfg["model"]["unfreeze_from"]
    assert not any(layer.trainable for layer in model.layers[:X])
    assert all(layer.trainable != is_bn(layer) for layer in model.layers[X:])
    assert not any(layer.trainable for layer in model.layers if is_bn(layer))  # F22
    assert any(type(layer).__name__ == "Conv2D" and layer.trainable for layer in model.layers[X:])


def test_unknown_unfreeze_layer_is_refused(built):
    _, model = built
    with pytest.raises(ValueError, match="no layer named"):
        unfreeze_from(model, "block_99_typo")


def test_frozen_batchnorm_ignores_the_training_flag():
    """The Keras behaviour ADR-0010 relies on: trainable=False BatchNorm uses its moving statistics."""
    from keras import layers

    bn = layers.BatchNormalization()
    x = np.random.default_rng(2).random((16, 4), dtype=np.float32) * 5
    bn(x, training=True)
    assert not np.allclose(bn(x, training=True), bn(x, training=False))  # trainable: batch statistics
    bn.trainable = False
    np.testing.assert_allclose(bn(x, training=True), bn(x, training=False))


def test_our_graph_equals_the_stock_base_on_preprocessed_rgb(built):
    """Same weights: our model (1-channel in) == stock base fed with preprocess_input(RGB)."""
    from keras import applications

    cfg, model = built
    name = cfg["model"]["name"]
    stock_cls = {"mobilenetv2": applications.MobileNetV2, "densenet121": applications.DenseNet121}[name]
    module = {"mobilenetv2": applications.mobilenet_v2, "densenet121": applications.densenet}[name]
    stock = stock_cls(weights=None, include_top=False, input_shape=(32, 32, 3))
    stock.set_weights(model.get_weights()[: len(stock.weights)])  # base weights come first, same order
    x = np.random.default_rng(3).random((2, 32, 32, 1), dtype=np.float32)
    ours = submodel(model, LAST_BASE_LAYER[name])(x).numpy()
    theirs = stock(module.preprocess_input(np.repeat(x, 3, axis=-1) * 255.0)).numpy()
    np.testing.assert_allclose(ours, theirs, atol=1e-4)


def test_fine_tune_model_survives_save_and_load(built, tmp_path):
    """Resume after a disconnection reloads last.keras: trainable flags and the scaling layer must survive."""
    import keras

    cfg, model = built
    model = train.start_fine_tuning(model, cfg)
    path = tmp_path / "m.keras"
    model.save(path)
    loaded = keras.models.load_model(path)

    def flags(m):  # layers without weights (e.g. InputLayer) do not matter: Keras resets their flag on load
        return {layer.name: layer.trainable for layer in m.layers if layer.weights}

    assert flags(loaded) == flags(model)
    assert trainable_params(loaded) == trainable_params(model)
    lr = float(keras.ops.convert_to_numpy(loaded.optimizer.learning_rate))
    assert lr == pytest.approx(cfg["training"]["fine_tune"]["learning_rate"])
    x = np.random.default_rng(4).random((2, 32, 32, 1), dtype=np.float32)
    np.testing.assert_allclose(loaded.predict(x, verbose=0), model.predict(x, verbose=0), atol=1e-6)


@pytest.mark.parametrize("path", CONFIGS, ids=IDS)
def test_configs_only_add_keys_to_base(path):
    """base.yaml is untouched, so the fingerprints of finished custom-CNN runs cannot change."""
    cfg = load_config(path)
    assert cfg["model"]["weights"] == "imagenet" and cfg["training"]["fine_tune"]["learning_rate"] < 1e-4
    assert "fine_tune" not in load_config("configs/base.yaml")["training"]


@pytest.mark.skipif(
    os.environ.get("ALLOW_IMAGENET_DOWNLOAD") != "1", reason="downloads ImageNet weights (Colab cell 12 only)"
)
@pytest.mark.parametrize("path", CONFIGS, ids=IDS)
def test_imagenet_weights_load_into_our_graph(path):
    """Real weights: our 224x224 model == the stock ImageNet base on preprocessed RGB."""
    from keras import applications

    cfg = load_config(path)
    model = build_transfer(cfg)
    name = cfg["model"]["name"]
    stock_cls = {"mobilenetv2": applications.MobileNetV2, "densenet121": applications.DenseNet121}[name]
    module = {"mobilenetv2": applications.mobilenet_v2, "densenet121": applications.densenet}[name]
    stock = stock_cls(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
    x = np.random.default_rng(5).random((2, 224, 224, 1), dtype=np.float32)
    ours = submodel(model, LAST_BASE_LAYER[name])(x).numpy()
    theirs = stock(module.preprocess_input(np.repeat(x, 3, axis=-1) * 255.0)).numpy()
    np.testing.assert_allclose(ours, theirs, atol=1e-3)


def test_choose_stage_rule():
    fe = {"val_loss": 0.10, "recall": 0.99, "specificity": 0.95}
    assert train.choose_stage(fe, {"val_loss": 0.08, "recall": 0.98, "specificity": 0.94}) == "ft"  # -1 pt ok
    assert train.choose_stage(fe, {"val_loss": 0.11, "recall": 1.00, "specificity": 1.00}) == "fe"  # loss
    assert train.choose_stage(fe, {"val_loss": 0.08, "recall": 0.97, "specificity": 0.99}) == "fe"  # recall
    assert train.choose_stage(fe, {"val_loss": 0.08, "recall": 0.99, "specificity": 0.93}) == "fe"  # spec


# ------------------------------------------------------------------ two-stage training (smoke, CPU)
@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    root = tmp_path_factory.mktemp("transfer")
    make_tiny_dataset(root / "data" / "raw")
    with isolated_workspace(root), pytest.MonkeyPatch.context() as mp:
        for module in (inventory, split):
            mp.setattr(sys, "argv", [module.__name__])
            assert module.main() == 0
        yield root
    mlflow.set_tracking_uri(None)


def smoke(monkeypatch, path, extra=()):
    """Run a --smoke training and return (checkpoint folder, state.json) exactly as train.py names them."""
    from pathlib import Path

    sets = TINY + list(extra)
    argv = ["src.train", "--config", path, "--smoke", *[a for kv in sets for a in ("--set", kv)]]
    monkeypatch.setattr(sys, "argv", argv)
    assert train.main() == 0
    cfg = load_config(path, train.SMOKE_OVERRIDES + train.SMOKE_FINE_TUNE_OVERRIDES + sets)
    key = f"{cfg['model']['name']}-{Path(path).stem}-seed42-{train.config_hash(cfg)}-smoke"
    ckpt = Path(cfg["paths"]["artifact_dir"]) / "checkpoints" / key
    return ckpt, json.loads((ckpt / "state.json").read_text())


@pytest.mark.parametrize("path", CONFIGS, ids=IDS)
def test_two_stage_smoke_run(workspace, monkeypatch, path):
    ckpt, state = smoke(monkeypatch, path)
    assert state["finished"] and state["stage"] == "ft" and state["ft_start"] == 1
    assert [h["stage"] for h in state["history"]] == ["fe", "ft"]
    assert {"best_fe.keras", "best_ft.keras", "best.keras"} <= {p.name for p in ckpt.iterdir()}
    run = mlflow.get_run(state["run_id"])
    m = run.data.metrics
    for key in ("fe.val.recall", "ft.val.recall", "fe.best_val_loss", "ft.best_val_loss", "val.recall"):
        assert key in m, key
    assert 0 < m["params_trainable_fe"] < m["params_trainable_ft"] < m["params_total"]
    assert run.data.tags["final_stage"] in ("fe", "ft")
    final = run.data.tags["final_stage"]
    assert m["val.recall"] == m[f"{final}.val.recall"]


def test_interrupted_fine_tuning_resumes_in_stage_ft(workspace, monkeypatch):
    path = CONFIGS[0]
    extra = ["training.fine_tune.epochs=2", "training.early_stopping_patience=5"]
    ckpt, state = smoke(monkeypatch, path, extra)
    run_id = state["run_id"]
    assert [h["stage"] for h in state["history"]] == ["fe", "ft", "ft"]

    # simulate a Colab disconnection right after the first fine-tuning epoch
    state.update(next_epoch=2, finished=False, history=state["history"][:2])
    (ckpt / "state.json").write_text(json.dumps(state))
    _, resumed = smoke(monkeypatch, path, extra)
    assert resumed["run_id"] == run_id and resumed["finished"]
    assert [(h["epoch"], h["stage"]) for h in resumed["history"]] == [(0, "fe"), (1, "ft"), (2, "ft")]
