"""Training script tests on the tiny generated dataset (CI-safe, CPU, seconds).

Proves: end-to-end training + logging, only train/val images used, resume after an interruption
in the same MLflow run, refusal to resume with different code, refusal to train without a GPU.
"""

import json
import sys

import mlflow
import pandas as pd
import pytest

from src import train
from src.config import load_config
from src.data import inventory, split
from src.evaluate import binary_report
from tests.fixtures_data import isolated_workspace, make_tiny_dataset

TINY = [
    "--set", "data.image_size=[32,32]",
    "--set", "model.filters=[4,8]",
    "--set", "model.dense_units=8",
    "--set", "training.batch_size=8",
]  # fmt: skip


def run(module, monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", [module.__name__, *args])
    return module.main()


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    root = tmp_path_factory.mktemp("train")
    make_tiny_dataset(root / "data" / "raw")
    with isolated_workspace(root), pytest.MonkeyPatch.context() as mp:
        for module in (inventory, split):
            mp.setattr(sys, "argv", [module.__name__])
            assert module.main() == 0
        yield root
    mlflow.set_tracking_uri(None)


def ckpt_dir(root, extra=()):
    """Exactly the folder train.py uses for these command-line arguments."""
    sets = (TINY + list(extra))[1::2]  # arguments come as "--set", value pairs
    cfg = load_config("configs/custom_cnn.yaml", train.SMOKE_OVERRIDES + sets)
    return root / "artifacts" / "checkpoints" / f"custom_cnn-custom_cnn-seed42-{train.config_hash(cfg)}-smoke"


def test_smoke_training_runs_and_logs(workspace, monkeypatch):
    assert run(train, monkeypatch, "--smoke", *TINY) == 0
    ckpt = ckpt_dir(workspace)
    state = json.loads((ckpt / "state.json").read_text())
    assert state["finished"] and (ckpt / "best.keras").is_file()

    run_info = mlflow.get_run(state["run_id"])
    assert run_info.data.tags["run_type"] == "smoke"
    for key in ("val.recall", "val.specificity", "val.roc_auc", "params_total", "model_size_mb"):
        assert key in run_info.data.metrics, key
    artifacts = {a.path for a in mlflow.artifacts.list_artifacts(run_id=state["run_id"])}
    assert {"training_curves.png", "val_predictions.csv", "val_report.json"} <= artifacts


def test_only_train_and_val_images_are_used(workspace):
    out = next((workspace / "artifacts" / "runs").glob("custom_cnn-custom_cnn-seed42-*-smoke"))
    preds = pd.read_csv(out / "val_predictions.csv")
    splits = pd.read_csv(workspace / "data" / "splits.csv").set_index("rel_path")
    assert set(splits.loc[preds["rel_path"], "split"]) == {"val"}  # never holdout or test


def test_second_call_on_a_finished_run_does_nothing(workspace, monkeypatch):
    ckpt = ckpt_dir(workspace)
    before = (ckpt / "state.json").read_text()
    assert run(train, monkeypatch, "--smoke", *TINY) == 0
    assert (ckpt / "state.json").read_text() == before


def test_interrupted_run_resumes_in_the_same_mlflow_run(workspace, monkeypatch):
    args = ["--smoke", *TINY, "--set", "training.epochs=2", "--set", "training.early_stopping_patience=5"]
    assert run(train, monkeypatch, *args) == 0
    ckpt = ckpt_dir(workspace, args[len(TINY) + 1 :])
    state = json.loads((ckpt / "state.json").read_text())
    run_id = state["run_id"]

    # simulate a Colab disconnection right after epoch 1
    state.update(next_epoch=1, finished=False, history=state["history"][:1])
    (ckpt / "state.json").write_text(json.dumps(state))
    assert run(train, monkeypatch, *args) == 0

    resumed = json.loads((ckpt / "state.json").read_text())
    assert resumed["run_id"] == run_id and resumed["finished"]
    assert [h["epoch"] for h in resumed["history"]] == [0, 1]
    assert mlflow.get_run(run_id).data.tags["resumed"] == "True"


def test_finished_run_is_skipped_even_after_a_new_commit(workspace, monkeypatch):
    """A finished run needs no resume: rerunning a list of configs after a code fix must skip it."""
    ckpt = ckpt_dir(workspace)
    state = json.loads((ckpt / "state.json").read_text())
    state.update(git_commit="0" * 40, finished=True)
    (ckpt / "state.json").write_text(json.dumps(state))
    before = (ckpt / "state.json").read_text()
    assert run(train, monkeypatch, "--smoke", *TINY) == 0
    assert (ckpt / "state.json").read_text() == before


def test_finished_run_in_mlflow_is_skipped_without_a_checkpoint(workspace, monkeypatch):
    """F37: a new Colab session without the old checkpoint folder must not train a finished run again."""
    import shutil

    def count():
        return len(mlflow.search_runs(experiment_names=["smoke-tests"], output_format="list"))

    ckpt = ckpt_dir(workspace)
    run_id = json.loads((ckpt / "state.json").read_text())["run_id"]
    shutil.rmtree(ckpt)
    before = count()
    assert run(train, monkeypatch, "--smoke", *TINY) == 0
    assert count() == before and not (ckpt / "state.json").exists()  # skipped: nothing trained

    mlflow.MlflowClient().set_tag(run_id, "superseded", "true")  # a superseded run does not count
    assert run(train, monkeypatch, "--smoke", *TINY) == 0
    assert count() == before + 1


def test_resume_with_different_code_is_refused(workspace, monkeypatch):
    ckpt = ckpt_dir(workspace)
    state = json.loads((ckpt / "state.json").read_text())
    state.update(git_commit="0" * 40, finished=False)
    (ckpt / "state.json").write_text(json.dumps(state))
    assert run(train, monkeypatch, "--smoke", *TINY) == 1


def test_training_without_gpu_is_refused(workspace, monkeypatch):
    import tensorflow as tf

    if tf.config.list_physical_devices("GPU"):
        pytest.skip("a GPU is present here")
    assert run(train, monkeypatch, *TINY) == 1


def test_binary_report_numbers():
    r = binary_report([1, 1, 1, 0, 0], [0.9, 0.8, 0.2, 0.7, 0.1], threshold=0.5)
    assert (r["tp"], r["fn"], r["tn"], r["fp"]) == (2, 1, 1, 1)
    assert r["recall"] == pytest.approx(2 / 3, abs=1e-3)
    assert r["specificity"] == 0.5
    assert r["roc_auc"] == pytest.approx(5 / 6, abs=1e-3)
