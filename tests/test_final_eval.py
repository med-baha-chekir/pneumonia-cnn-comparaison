"""Step 2.4a tests (ADR-0011): threshold rule, patient bootstrap, served-model rule, order and once guards.

The protocol tests use a local MLflow store with FAKE training runs and fake models (no image, no network).
One test reloads a real smoke-trained model from MLflow and checks it re-predicts its logged val probs.
"""

import hashlib
import math
import sys

import mlflow
import numpy as np
import pandas as pd
import pytest

from src import final_eval, train
from src.config import load_config
from src.data import inventory, split
from src.evaluate import (
    choose_threshold,
    evaluate_models,
    metrics_at,
    patient_bootstrap_indices,
    select_served_model,
)
from tests.fixtures_data import isolated_workspace, make_tiny_dataset

REAL_REQUIRE_CLEAN_CODE = final_eval.require_clean_code
CANDIDATES = ["custom_cnn_v2", "mobilenetv2", "densenet121"]
SEEDS = [42, 43, 44]


# ------------------------------------------------------------------------------------- threshold rule
def test_threshold_is_the_highest_one_that_keeps_the_recall_target():
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(50), np.zeros(30)].astype(int)
    prob = np.r_[rng.uniform(0.3, 1, 50), rng.uniform(0, 0.7, 30)]
    t = choose_threshold(y, prob, 0.98)  # 0.98 * 50 = 49 positives must be caught
    assert metrics_at(y, prob, t)["recall"] >= 0.98
    higher = np.unique(prob[prob > t])
    assert metrics_at(y, prob, higher.min())["recall"] < 0.98  # any higher threshold breaks the target
    assert t == np.sort(prob[y == 1])[::-1][48]  # the 49th largest positive probability


@pytest.mark.parametrize("target, k", [(0.95, 48), (0.96, 48), (0.97, 49), (1.0, 50)])  # ceil(target * 50)
def test_threshold_rounds_the_number_of_caught_positives_up(target, k):
    y = np.ones(50, dtype=int)
    prob = np.linspace(1.0, 0.51, 50)  # distinct, descending
    t = choose_threshold(y, prob, target)
    assert t == pytest.approx(prob[k - 1]) and int((prob >= t).sum()) == k


def test_threshold_needs_positives_and_a_valid_target():
    with pytest.raises(ValueError, match="no positive"):
        choose_threshold([0, 0], [0.1, 0.2], 0.98)
    with pytest.raises(ValueError, match="min_recall"):
        choose_threshold([1, 0], [0.9, 0.2], 1.5)


# ------------------------------------------------------------------------------------- patient bootstrap
def test_bootstrap_draws_whole_patients_and_is_reproducible():
    groups = np.array(["a", "a", "a", "b", "c", "c"])
    for idx in patient_bootstrap_indices(groups, replicates=50, seed=1):
        drawn = pd.Series(groups[idx]).value_counts()
        size = {"a": 3, "b": 1, "c": 2}
        assert all(n % size[p] == 0 for p, n in drawn.items())  # never a partial patient
        assert sum(n // size[p] for p, n in drawn.items()) == 3  # as many patients as the original
    first = [i.tolist() for i in patient_bootstrap_indices(groups, 5, seed=7)]
    assert first == [i.tolist() for i in patient_bootstrap_indices(groups, 5, seed=7)]


def fake_set(n_patients=60, seed=0):
    rng = np.random.default_rng(seed)
    groups = np.repeat([f"p{i}" for i in range(n_patients)], 2)
    y = np.repeat(rng.integers(0, 2, n_patients), 2)
    return y, groups, rng


def test_seed_mean_ci_contains_the_point_and_identical_models_differ_by_zero():
    y, groups, rng = fake_set()
    probs = [np.clip(y * 0.6 + rng.uniform(0, 0.5, len(y)), 0, 1) for _ in range(3)]
    runs = {"a": [(p, 0.5) for p in probs], "b": [(p, 0.5) for p in probs]}
    out = evaluate_models(y, groups, runs, replicates=200, seed=3)
    for k, r in out["models"]["a"].items():
        assert r["ci_low"] <= r["mean"] <= r["ci_high"], k
        assert r["mean"] == pytest.approx(np.mean(r["per_seed"]))
    d = out["diffs"]["a-b"]["recall"]
    assert d["mean"] == 0 and d["ci_low"] == 0 and d["ci_high"] == 0  # paired: same patients every replicate


def test_a_clearly_better_model_gives_a_difference_ci_above_zero():
    y, groups, rng = fake_set(n_patients=200)
    good = [(np.where(y == 1, 0.9, 0.1) + rng.normal(0, 0.05, len(y)), 0.5) for _ in range(3)]
    poor = [(np.where(y == 1, 0.6, 0.4) + rng.normal(0, 0.2, len(y)), 0.5) for _ in range(3)]
    out = evaluate_models(y, groups, {"good": good, "poor": poor}, replicates=300, seed=4)
    assert out["diffs"]["good-poor"]["specificity"]["ci_low"] > 0


# ------------------------------------------------------------------------------------- served-model rule
def result(recall_low, spec):
    return {"recall": {"ci_low": recall_low}, "specificity": {"mean": spec}}


def test_served_model_rule():
    sizes = {"a": 14.6, "b": 24.9, "c": 48.3}
    r = {"models": {"a": result(0.96, 0.90), "b": result(0.97, 0.95), "c": result(0.94, 0.99)}}
    assert select_served_model(r, sizes, 0.95, 0.005)[0] == "b"  # c fails R1 confidence
    r = {"models": {"a": result(0.96, 0.951), "b": result(0.97, 0.953), "c": result(0.94, 0.99)}}
    assert select_served_model(r, sizes, 0.95, 0.005)[0] == "a"  # tie on specificity: smaller file
    r = {"models": {"a": result(0.90, 0.9), "b": result(0.93, 0.9), "c": result(0.92, 0.9)}}
    model, reason = select_served_model(r, sizes, 0.95, 0.005)
    assert model == "b" and "no candidate" in reason


# ------------------------------------------------------------------------------------- protocol (fake runs)
def fake_splits(root):
    rows = []
    for name, n in (("train", 4), ("val", 20), ("holdout", 20), ("test", 20)):
        for p in range(n):
            for k in range(2):  # 2 images per patient
                label = "PNEUMONIA" if p % 3 else "NORMAL"
                rows.append(
                    {
                        "rel_path": f"{name}/{label}/p{p}_{k}.jpeg",
                        "filename": f"p{p}_{k}.jpeg",
                        "official_split": "train",
                        "label": label,
                        "md5": f"{name}{p}{k}",
                        "patient_id": f"{name}-p{p}",
                        "split": name,
                        "reason": "",
                    }
                )
    path = root / "data" / "splits.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return pd.DataFrame(rows)


def fake_prob(rel_path, model_key):
    """Deterministic 'model output': informative but imperfect, different per model and seed."""
    pos = "PNEUMONIA" in rel_path
    noise = int(hashlib.md5(f"{rel_path}|{model_key}".encode()).hexdigest(), 16) % 1000 / 1000  # stable
    return float(np.clip((0.55 if pos else 0.2) + 0.45 * noise, 0, 1))


@pytest.fixture
def protocol(tmp_path, monkeypatch):
    """Local MLflow with 3 candidates x 3 seeds of FAKE official runs; models replaced by lookup tables."""
    with isolated_workspace(tmp_path):
        df = fake_splits(tmp_path)
        cfg = load_config("configs/final_eval.yaml")
        final_eval.configure(cfg)
        mlflow.set_experiment(cfg["tracking"]["experiment"])
        val = df[df["split"] == "val"]
        for stem in CANDIDATES:
            for seed in SEEDS:
                with mlflow.start_run() as run:
                    mlflow.set_tags({"config_stem": stem, "run_type": "official", "reproducible": "True"})
                    mlflow.log_param("seed", seed)
                    mlflow.log_metric(
                        "model_size_mb", {"custom_cnn_v2": 14.6, "mobilenetv2": 24.9}.get(stem, 48.3)
                    )
                    preds = val[["rel_path", "patient_id"]].assign(
                        y=(val["label"] == "PNEUMONIA").astype(int),
                        prob=[fake_prob(r, f"{stem}{seed}") for r in val["rel_path"]],
                    )
                    folder = tmp_path / run.info.run_id
                    folder.mkdir()
                    preds.to_csv(folder / "val_predictions.csv", index=False)
                    mlflow.log_artifact(str(folder / "val_predictions.csv"))

        def stem_seed(run):
            return f"{run.data.tags['config_stem']}{run.data.params['seed']}"

        monkeypatch.setattr(final_eval, "load_run_model", lambda client, run: stem_seed(run))
        monkeypatch.setattr(final_eval, "run_config", lambda client, run, local: local)
        monkeypatch.setattr(
            final_eval,
            "predict",
            lambda model, d, rcfg: np.array([fake_prob(r, model) for r in d["rel_path"]]),
        )
        monkeypatch.setattr(final_eval, "require_clean_code", lambda cfg: None)
        cfg["final_eval"]["bootstrap"]["replicates"] = 100  # fast; the real value stays in the YAML
        yield cfg
    mlflow.set_tracking_uri(None)


def training_runs():
    return mlflow.search_runs(
        experiment_names=["pneumonia-cnn"], filter_string="tags.run_type = 'official'", output_format="list"
    )


def test_holdout_then_test_writes_reports_tags_and_frozen_thresholds(protocol):
    text = final_eval.evaluate_split(protocol, "configs/final_eval.yaml", "holdout")
    assert "Final evaluation on `holdout`" in text and "Model that would be served" in text
    for stem in CANDIDATES:
        assert f"| {stem} |" in text
    runs = training_runs()
    assert all(r.data.tags["eval.holdout.done"] == "True" for r in runs)
    for r in runs:  # the frozen threshold is the rule applied to that run's own val predictions
        val = final_eval.download_csv(mlflow.MlflowClient(), r.info.run_id, "val_predictions.csv")
        assert float(r.data.tags["threshold.frozen"]) == choose_threshold(val["y"], val["prob"], 0.98)

    text = final_eval.evaluate_split(protocol, "configs/final_eval.yaml", "test")
    holdout = mlflow.search_runs(
        experiment_names=["pneumonia-eval"], filter_string="tags.split = 'holdout'", output_format="list"
    )[0]
    assert f"`{holdout.data.tags['selected_model']}`" in text  # the test never changes the choice
    assert all(r.data.tags["eval.test.done"] == "True" for r in training_runs())
    report = protocol["paths"]["artifact_dir"] + "/reports/final_eval_test.md"
    assert open(report).read() == text


def test_test_before_holdout_is_refused(protocol):
    with pytest.raises(final_eval.ProtocolError, match="hold-out phase first"):
        final_eval.evaluate_split(protocol, "configs/final_eval.yaml", "test")


def test_each_split_is_evaluated_only_once(protocol):
    final_eval.evaluate_split(protocol, "configs/final_eval.yaml", "holdout")
    with pytest.raises(final_eval.ProtocolError, match="already evaluated"):
        final_eval.evaluate_split(protocol, "configs/final_eval.yaml", "holdout")


def test_a_missing_seed_is_refused(protocol):
    run = [r for r in training_runs() if r.data.tags["config_stem"] == "densenet121"][0]
    mlflow.MlflowClient().set_tag(run.info.run_id, "run_type", "smoke")
    with pytest.raises(final_eval.ProtocolError, match="densenet121: need exactly one official run per seed"):
        final_eval.evaluate_split(protocol, "configs/final_eval.yaml", "holdout")


def test_a_changed_frozen_threshold_is_refused(protocol):
    run = training_runs()[0]
    mlflow.MlflowClient().set_tag(run.info.run_id, "threshold.frozen", "0.123")
    with pytest.raises(final_eval.ProtocolError, match="frozen threshold"):
        final_eval.evaluate_split(protocol, "configs/final_eval.yaml", "holdout")


def test_a_model_that_does_not_reproduce_its_val_predictions_is_refused(protocol, monkeypatch):
    monkeypatch.setattr(final_eval, "predict", lambda model, d, rcfg: np.full(len(d), 0.5))
    with pytest.raises(final_eval.ProtocolError, match="re-predicted val differs"):
        final_eval.evaluate_split(protocol, "configs/final_eval.yaml", "holdout")
    assert not any("eval.holdout.done" in r.data.tags for r in training_runs())  # nothing counted as used


def test_dirty_code_is_refused(protocol, monkeypatch):
    monkeypatch.setattr(final_eval, "require_clean_code", REAL_REQUIRE_CLEAN_CODE)  # the real check ...
    monkeypatch.setattr(
        final_eval, "provenance", lambda cfg: {"reproducible": "False"}
    )  # ... on a dirty tree
    with pytest.raises(final_eval.ProtocolError, match="not reproducible"):
        final_eval.evaluate_split(protocol, "configs/final_eval.yaml", "holdout")


def test_cli_returns_1_on_a_protocol_breach(protocol, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["src.final_eval", "--split", "test"])
    assert final_eval.main() == 1


# ------------------------------------------------------------------------------------- real model path
def test_a_logged_smoke_model_reloads_and_repredicts_its_val_probabilities(tmp_path, monkeypatch):
    """The real load path: MLflow logged model + the run's own resolved config + the shared data pipeline."""
    make_tiny_dataset(tmp_path / "data" / "raw")
    with isolated_workspace(tmp_path):
        for module in (inventory, split):
            monkeypatch.setattr(sys, "argv", [module.__name__])
            assert module.main() == 0
        tiny = [
            "data.image_size=[32,32]",
            "model.filters=[4,8]",
            "model.dense_units=8",
            "training.batch_size=8",
        ]
        argv = [
            "src.train",
            "--config",
            "configs/custom_cnn.yaml",
            "--smoke",
            *[a for kv in tiny for a in ("--set", kv)],
        ]
        monkeypatch.setattr(sys, "argv", argv)
        assert train.main() == 0
        cfg = load_config("configs/final_eval.yaml")
        final_eval.configure(cfg)
        client = mlflow.MlflowClient()
        run = mlflow.search_runs(experiment_names=["smoke-tests"], output_format="list")[0]
        val = final_eval.download_csv(client, run.info.run_id, "val_predictions.csv")
        splits = final_eval_splits(cfg).set_index("rel_path").loc[val["rel_path"]].reset_index()
        model, rcfg = final_eval.load_run_model(client, run), final_eval.run_config(client, run, cfg)
        assert rcfg["data"]["image_size"] == [32, 32] and rcfg["paths"] == cfg["paths"]
        prob = final_eval.predict(model, splits, rcfg)
        assert np.max(np.abs(prob - val["prob"].to_numpy())) < 1e-5
        assert math.isfinite(choose_threshold(val["y"], val["prob"], 0.98))
    mlflow.set_tracking_uri(None)


def final_eval_splits(cfg):
    from src.data.dataset import load_splits

    return load_splits(cfg)
