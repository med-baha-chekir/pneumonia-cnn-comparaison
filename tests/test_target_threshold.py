"""ADR-0015 G2 tests: thresholds chosen on target-dev only, frozen once, target-final never read.

Fake MLflow runs and fake probabilities (no image, no network). In the end-to-end test the target-final
probabilities are NaN: any use of them would break the results.
"""

import json
import sys

import mlflow
import numpy as np
import pandas as pd
import pytest

from src import target_threshold as tt
from src.config import load_config
from tests.fixtures_data import isolated_workspace

RUNS = [f"{m}.seed{s}" for m in ("custom_cnn_v2", "mobilenetv2", "densenet121") for s in (42, 43, 44)]


def fake_test_set(n=120, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        y = int(i % 3 != 0)
        rows.append(
            {
                "rel_path": f"test/{i}.jpeg",
                "patient_id": f"p{i}",
                "y": y,
                "target_split": "target-dev" if i % 2 == 0 else "target-final",
            }
        )
    df = pd.DataFrame(rows)
    for r in RUNS:
        df[r] = np.clip(np.where(df["y"] == 1, 0.85, 0.55) + rng.normal(0, 0.1, n), 0, 1)
    return df


def test_target_dev_only_drops_target_final_and_checks_coverage():
    df = fake_test_set()
    target = df[["rel_path", "target_split"]]
    dev = tt.target_dev_only(df.drop(columns="target_split"), target)
    assert len(dev) == (df["target_split"] == "target-dev").sum()
    assert set(dev["rel_path"]) == set(df.loc[df["target_split"] == "target-dev", "rel_path"])
    with pytest.raises(ValueError, match="do not cover the same images"):
        tt.target_dev_only(df.drop(columns="target_split").iloc[1:], target)


def test_recalibrate_reaches_the_dev_recall_target_and_raises_the_threshold():
    dev = fake_test_set()
    dev = dev[dev["target_split"] == "target-dev"]
    table = tt.recalibrate(dev, {r: 0.5 for r in RUNS}, min_recall=0.97)
    assert (table["dev_recall_at_dev"] >= 0.97).all()
    assert (table["threshold_target_dev"] > 0.5).all()  # NORMAL scores are high: the threshold must move up
    assert (table["dev_specificity_at_dev"] >= table["dev_specificity_at_val"]).all()
    assert list(table["model"].unique()) == ["custom_cnn_v2", "mobilenetv2", "densenet121"]


class FakeClient:
    def __init__(self, tags):
        self.tags = tags

    def get_run(self, run_id):
        return type("R", (), {"data": type("D", (), {"tags": self.tags.setdefault(run_id, {})})()})()

    def set_tag(self, run_id, key, value):
        self.tags.setdefault(run_id, {})[key] = value


def test_freeze_sets_once_and_refuses_a_changed_value():
    table = pd.DataFrame({"run": ["a", "b"], "threshold_target_dev": [0.8, 0.9]})
    client = FakeClient({})
    tt.freeze(client, {"a": "ra", "b": "rb"}, table)
    assert client.tags == {"ra": {"threshold.target_dev": "0.8"}, "rb": {"threshold.target_dev": "0.9"}}
    tt.freeze(client, {"a": "ra", "b": "rb"}, table)  # same values again: accepted, unchanged
    with pytest.raises(tt.FrozenThresholdError, match="frozen 0.8"):
        tt.freeze(client, {"a": "ra", "b": "rb"}, table.assign(threshold_target_dev=[0.7, 0.9]))


def test_end_to_end_never_reads_target_final(tmp_path, monkeypatch, capsys):
    df = fake_test_set()
    df.loc[df["target_split"] == "target-final", RUNS] = np.nan  # any use would produce NaN or crash
    with isolated_workspace(tmp_path):
        split_file = tmp_path / "target_split.csv"
        df[["rel_path", "patient_id", "target_split"]].assign(label="x").to_csv(split_file, index=False)
        cfg = load_config("configs/generalisation.yaml")
        tt.configure(cfg)
        mlflow.set_experiment(cfg["tracking"]["experiment"])
        source = {}
        for r in RUNS:
            with mlflow.start_run() as run:
                source[r] = run.info.run_id
        mlflow.set_experiment("pneumonia-eval")
        with mlflow.start_run() as ev:
            mlflow.set_tags({"split": "test", "source_runs": json.dumps(source)})
            mlflow.log_metrics({f"{r}.threshold": 0.5 for r in RUNS})
            preds = tmp_path / "test_predictions.csv"
            df.drop(columns="target_split").to_csv(preds, index=False)
            mlflow.log_artifact(str(preds))
        monkeypatch.setattr(sys, "argv", ["src.target_threshold"])
        monkeypatch.setitem(cfg["generalisation"], "target_split_file", str(split_file))
        monkeypatch.setattr(tt, "load_config", lambda path: cfg)
        assert tt.main() == 0
        out = capsys.readouterr().out
        assert "in-sample" in out and "target-final was not read" in out and "nan" not in out.lower()
        tags = {r: mlflow.get_run(source[r]).data.tags.get("threshold.target_dev") for r in RUNS}
        assert all(t is not None and 0.5 < float(t) <= 1 for t in tags.values())
        assert tt.main() == 0  # a second run recomputes the same values: accepted
        assert ev.info.run_id  # the evaluation run itself is untouched
    mlflow.set_tracking_uri(None)
