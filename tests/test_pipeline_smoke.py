"""END-TO-END SMOKE TEST on a tiny generated dataset (brief: "CI validates a tiny smoke run").

Runs the real entry points, in order, exactly as the pipeline does:
    inventory -> split -> eda -> exploration (--smoke: 1 epoch, CPU allowed)
on ~90 small synthetic JPEGs with realistic file names. No real X-ray, no network, no GPU.
MLflow logs to a temporary local SQLite store (MLFLOW_TRACKING_URI is not http).
"""

import json
import sys

import pandas as pd
import pytest

from src.data import eda, inventory, split
from tests.fixtures_data import isolated_workspace, make_tiny_dataset


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    root = tmp_path_factory.mktemp("smoke")
    make_tiny_dataset(root / "data" / "raw")
    with isolated_workspace(root):
        yield root


def run_main(module, monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", [module.__name__, *args])
    return module.main()


def test_1_inventory(workspace, monkeypatch):
    assert run_main(inventory, monkeypatch) == 0
    inv = pd.read_csv(workspace / "data" / "interim" / "inventory.csv")
    assert inv["is_macos_junk"].sum() == 1
    assert set(inv["copy"]) == {"chest_xray", "chest_xray/chest_xray", "chest_xray/__MACOSX"}
    assert (inv["mode"] == "RGB").sum() == 20  # one RGB image per pneumonia patient


def test_2_split(workspace, monkeypatch):
    assert run_main(split, monkeypatch) == 0
    splits = pd.read_csv(workspace / "data" / "splits.csv")
    kept = splits[splits["split"] != "excluded"]
    assert (kept.groupby("patient_id")["split"].nunique() == 1).all()  # no patient leakage
    assert set(kept["split"]) == {"train", "val", "holdout", "test"}
    meta = json.loads((workspace / "data" / "splits_meta.json").read_text())
    assert meta["unparsed_patient_ids"] == 0 and len(meta["raw_data_hash"]) == 32


def test_3_eda(workspace, monkeypatch):
    assert run_main(eda, monkeypatch) == 0
    out = workspace / "artifacts" / "eda"
    for name in ("class_counts.png", "samples.png", "sizes.png", "intensity.png", "eda_summary.md"):
        assert (out / name).is_file(), name
    assert "not a medical device" in (out / "eda_summary.md").read_text()


def test_4_exploration_smoke_run_is_logged(workspace, monkeypatch):
    from src import explore

    assert run_main(explore, monkeypatch, "--smoke") == 0
    results = json.loads((workspace / "artifacts" / "exploration" / "smoke_results.json").read_text())
    assert results["smoke"] is True and results["label"] == "EXPLORATION, NOT AN OFFICIAL RUN"
    assert 0.0 <= results["accuracy"] <= 1.0

    import mlflow

    runs = mlflow.search_runs(experiment_names=["smoke-tests"], output_format="list")
    assert runs, "smoke run not logged"
    tags, metrics = runs[0].data.tags, runs[0].data.metrics
    assert tags["run_type"] == "smoke" and tags["tracking.fallback"] == "True"
    assert "train_loss" in metrics and "accuracy" in metrics
    mlflow.set_tracking_uri(None)


def test_5_exploration_refuses_to_train_without_gpu(workspace, monkeypatch):
    import tensorflow as tf

    from src import explore

    if tf.config.list_physical_devices("GPU"):
        pytest.skip("a GPU is present here")
    assert run_main(explore, monkeypatch) == 1  # the laptop never trains
