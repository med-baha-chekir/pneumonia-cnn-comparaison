"""Step 2.5 tests (ADR-0014): Grad-CAM sanity (known location, scrambled weights), target layers, region
masks, groups, border difference, and an end-to-end run with a toy model. Synthetic images only."""

import sys

import mlflow
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src import gradcam as gc
from src.config import load_config
from tests.fixtures_data import isolated_workspace

TINY = ["data.image_size=[32,32]", "model.weights=null", "model.dense_units=8", "training.batch_size=8"]


def toy_data(n=400, seed=0):
    """Class 1 = a bright 8x8 square somewhere in the TOP-LEFT quadrant; class 0 = noise only.
    The evidence for class 1 is therefore always top-left (learnable despite global pooling)."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 0.2, size=(n, 32, 32, 1)).astype("float32")
    y = (np.arange(n) % 2).astype("float32")
    for i in range(n):
        if y[i] == 1:
            r, c = rng.integers(0, 9, size=2)
            x[i, r : r + 8, c : c + 8, 0] = 1.0
    return x, y


@pytest.fixture(scope="module")
def toy_model():
    import keras

    keras.utils.set_random_seed(0)
    inputs = keras.Input((32, 32, 1))  # functional, like our real models (Grad-CAM needs layer outputs)
    h = keras.layers.Conv2D(8, 3, padding="same", activation="relu", name="c1")(inputs)
    h = keras.layers.Conv2D(8, 3, padding="same", activation="relu", name="c2")(h)
    h = keras.layers.GlobalAveragePooling2D(name="gap")(h)
    model = keras.Model(inputs, keras.layers.Dense(1, activation="sigmoid", name="out")(h))
    model.compile(optimizer=keras.optimizers.Adam(0.01), loss="binary_crossentropy")
    x, y = toy_data()
    model.fit(x, y, epochs=15, batch_size=32, verbose=0)
    return model


def test_gradcam_finds_the_known_evidence(toy_model):
    x, y = toy_data(n=60, seed=1)
    pos = x[y == 1]
    assert toy_model.predict(pos, verbose=0).mean() > 0.9  # the toy model has learned the task
    cams = gc.gradcam(toy_model, pos)
    assert cams.shape == (len(pos), 32, 32) and np.allclose(cams.sum(axis=(1, 2)), 1, atol=1e-5)
    top_left = cams[:, :16, :16].sum(axis=(1, 2))
    assert top_left.mean() > 0.6  # a uniform map would give 0.25


def test_gradcam_changes_when_weights_are_scrambled(toy_model):
    import keras

    x, y = toy_data(n=20, seed=2)
    trained = gc.gradcam(toy_model, x[y == 1])
    scrambled = keras.models.clone_model(toy_model)
    rng = np.random.default_rng(0)
    scrambled.set_weights([rng.normal(0, 0.5, w.shape).astype("float32") for w in toy_model.get_weights()])
    random_maps = gc.gradcam(scrambled, x[y == 1])
    corr = np.corrcoef(trained.ravel(), random_maps.ravel())[0, 1]
    assert not np.isfinite(corr) or corr < 0.9  # the explanation depends on what the model learned


def test_target_layer_for_our_three_architectures():
    from src.models.custom_cnn import build_custom_cnn
    from src.models.transfer import build_transfer

    cnn = build_custom_cnn(load_config("configs/custom_cnn_v2.yaml", ["data.image_size=[32,32]"]))
    name = gc.target_layer(cnn)
    assert (
        "relu" in name and type(cnn.get_layer(name)).__name__ == "ReLU"
    )  # last block activation, not the pool
    assert gc.target_layer(build_transfer(load_config("configs/mobilenetv2.yaml", TINY))) == "out_relu"
    assert gc.target_layer(build_transfer(load_config("configs/densenet121.yaml", TINY))) == "relu"


def test_region_masks_and_heat_shares():
    masks = gc.region_masks(100, 100, border=0.10, corner=0.20, centre=0.50)
    uniform = np.full((1, 100, 100), 1 / 10_000)
    shares = gc.heat_shares(uniform, masks).iloc[0]
    assert shares["border"] == pytest.approx(1 - 0.8 * 0.8)
    assert shares["corners"] == pytest.approx(4 * 0.2 * 0.2)
    assert shares["centre"] == pytest.approx(0.5 * 0.5)
    corner_dot = np.zeros((1, 100, 100))
    corner_dot[0, 2, 97] = 1.0
    assert gc.heat_shares(corner_dot, masks).iloc[0].to_dict() == {
        "border": 1.0,
        "corners": 1.0,
        "centre": 0.0,
    }


def test_groups_and_border_difference():
    y = np.array([0, 0, 1, 1])
    assert list(gc.assign_groups(y, np.array([0.9, 0.1, 0.9, 0.1]), 0.5)) == [
        "false_alarm",
        "correct_normal",
        "correct_pneumonia",
        "missed_pneumonia",
    ]
    shares = pd.DataFrame(
        {
            "group": ["false_alarm"] * 4 + ["correct_normal"] * 4,
            "patient_id": [f"p{i}" for i in range(8)],
            "border": [0.5, 0.6, 0.55, 0.65, 0.2, 0.25, 0.3, 0.2],
        }
    )
    d = gc.border_difference(shares, replicates=200, seed=0, level=0.95)
    assert d["diff"] == pytest.approx(0.575 - 0.2375) and d["ci_low"] > 0


def test_end_to_end_with_a_toy_model(tmp_path, monkeypatch, toy_model, capsys):
    x, y = toy_data(n=24, seed=3)
    rows = []
    for i in range(24):
        rel = f"test/{'PNEUMONIA' if y[i] else 'NORMAL'}/img{i}.jpeg"
        path = tmp_path / "data" / "raw" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray((x[i, :, :, 0] * 255).astype(np.uint8), mode="L").save(path, quality=95)
        rows.append(
            {
                "rel_path": rel,
                "filename": path.name,
                "official_split": "test",
                "label": "PNEUMONIA" if y[i] else "NORMAL",
                "md5": rel,
                "patient_id": f"p{i // 2}",
                "split": "test",
                "reason": "",
            }
        )
    pd.DataFrame(rows).to_csv(tmp_path / "data" / "splits.csv", index=False)
    with isolated_workspace(tmp_path):
        rcfg = load_config("configs/custom_cnn.yaml", ["data.image_size=[32,32]", "training.batch_size=8"])
        fake = [
            {"model": m, "net": toy_model, "rcfg": rcfg, "threshold": t}
            for m, t in (("custom_cnn_v2", 0.5), ("mobilenetv2", 0.3), ("densenet121", 0.7))
        ]
        monkeypatch.setattr(gc, "load_models", lambda cfg, seed: fake)
        monkeypatch.setattr(sys, "argv", ["src.gradcam"])
        assert gc.main() == 0
        out = capsys.readouterr().out
        assert "**H9**" in out and "**H10**" in out and "| custom_cnn_v2 | correct_pneumonia |" in out
        overlays = list((tmp_path / "artifacts" / "gradcam").rglob("*.png"))
        assert overlays  # written locally ...
        run = mlflow.search_runs(experiment_names=["pneumonia-eval"], output_format="list")[0]
        logged = [a.path for a in mlflow.MlflowClient().list_artifacts(run.info.run_id)]
        assert logged == ["config", "gradcam.md", "gradcam_shares.csv"]  # ... but no image is logged
        shares = pd.read_csv(tmp_path / "artifacts" / "reports" / "gradcam_shares.csv")
        assert set(shares["model"]) == {"custom_cnn_v2", "mobilenetv2", "densenet121"} and "y" not in shares
    mlflow.set_tracking_uri(None)
