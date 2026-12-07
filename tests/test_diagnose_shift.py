"""ADR-0012 tests: JPEG quality estimate, dHash, near-duplicates, AUC helpers, false alarms, end-to-end run.

Synthetic images only (no X-ray), local MLflow, no network.
"""

import sys

import mlflow
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src import diagnose_shift as ds
from src.data import inventory, split
from tests.fixtures_data import isolated_workspace, make_tiny_dataset


def smooth_image(seed=0, size=(96, 80)):
    """A smooth random grey texture (a 6x5 random grid, upscaled): each seed gives another picture."""
    grid = np.random.default_rng(seed).integers(30, 225, size=(5, 6), dtype=np.uint8)
    return Image.fromarray(grid, mode="L").resize(size, Image.Resampling.BICUBIC)


@pytest.mark.parametrize("quality", [30, 75, 95])
def test_jpeg_quality_estimate_matches_the_saving_quality(tmp_path, quality):
    path = tmp_path / f"q{quality}.jpeg"
    smooth_image().save(path, quality=quality)
    with Image.open(path) as img:
        assert ds.jpeg_quality(img) == pytest.approx(quality, abs=3)


def test_jpeg_quality_is_nan_for_png(tmp_path):
    smooth_image().save(tmp_path / "a.png")
    with Image.open(tmp_path / "a.png") as img:
        assert np.isnan(ds.jpeg_quality(img))


def test_dhash_survives_recompression_but_separates_different_images(tmp_path):
    a = smooth_image(seed=1)
    a.save(tmp_path / "a.jpeg", quality=95)
    a.save(tmp_path / "b.jpeg", quality=40)  # same picture, other compression
    f = {n: ds.image_features(tmp_path / f"{n}.jpeg") for n in ("a", "b")}
    other = ds.dhash(smooth_image(seed=7))  # another picture
    assert bin(f["a"]["dhash"] ^ f["b"]["dhash"]).count("1") <= 4
    assert bin(f["a"]["dhash"] ^ other).count("1") > 10
    assert f["a"]["bytes"] > f["b"]["bytes"] and f["a"]["jpeg_quality"] > f["b"]["jpeg_quality"]


def test_near_duplicates_only_across_different_patients():
    feats = pd.DataFrame(
        {
            "rel_path": ["a", "b", "c", "d"],
            "patient_id": ["p1", "p1", "p2", "p3"],
            "split": ["train", "train", "test", "val"],
            "dhash": [0b1111, 0b1110, 0b1111, (1 << 40) - 1],  # a~b same patient, a~c and b~c cross-split
        }
    )
    dups = ds.near_duplicates(feats, max_distance=4)
    assert set(zip(dups["rel_path_a"], dups["rel_path_b"], strict=True)) == {("a", "c"), ("b", "c")}
    assert dups["cross_split"].all()


def test_correlation_finds_a_recompressed_half_size_copy_but_not_another_picture(tmp_path):
    original = smooth_image(seed=3, size=(192, 160))
    original.save(tmp_path / "a.jpeg", quality=95)
    original.resize((96, 80)).save(tmp_path / "b.jpeg", quality=40)  # another patient's file, same picture
    smooth_image(seed=4, size=(192, 160)).save(tmp_path / "c.jpeg", quality=95)
    feats = pd.DataFrame(
        {
            "rel_path": ["a", "b", "c"],
            "patient_id": ["p1", "p2", "p3"],
            "split": ["train", "test", "test"],
            "thumb32": [ds.image_features(tmp_path / f"{n}.jpeg")["thumb32"] for n in "abc"],
        }
    )
    dups = ds.near_duplicates_corr(feats, min_corr=0.99)
    assert list(zip(dups["rel_path_a"], dups["rel_path_b"], strict=True)) == [("a", "b")]
    assert dups["corr"].iloc[0] > 0.99 and dups["cross_split"].iloc[0]
    stats = ds.pair_stats(dups, n_images=3)
    assert stats["images_in_cross_split_pairs"] == 2 and stats["share_images_cross_split"] == pytest.approx(
        2 / 3
    )


def test_separation_auc_is_orientation_free_and_nan_when_undefined():
    y = [0, 0, 1, 1]
    assert ds.separation_auc(y, [1, 2, 3, 4]) == 1.0
    assert ds.separation_auc(y, [4, 3, 2, 1]) == 1.0  # smaller = positive is still full information
    assert np.isnan(ds.separation_auc(y, [5, 5, 5, 5]))
    assert np.isnan(ds.separation_auc([1, 1], [1, 2]))


def test_false_alarm_is_a_majority_of_runs():
    test = pd.DataFrame({"rel_path": ["n1", "n2", "p1"], "y": [0, 0, 1], "bytes": [1, 2, 3]})
    preds = pd.DataFrame(
        {"rel_path": ["n1", "n2", "p1"], "r1": [0.9, 0.1, 0.9], "r2": [0.9, 0.9, 0.9], "r3": [0.1, 0.1, 0.9]}
    )
    fa = ds.false_alarms(test, preds, {"r1": 0.5, "r2": 0.5, "r3": 0.5}, majority=2)
    assert list(fa["rel_path"]) == ["n1", "n2"]  # PNEUMONIA images are not candidates
    assert list(fa["n_flagged"]) == [2, 1] and list(fa["false_alarm"]) == [True, False]


def test_domain_auc_sees_a_shift_only_where_there_is_one():
    rng = np.random.default_rng(0)
    rows = []
    for split_name, shift in (("train", 0.0), ("test", 3.0)):
        for i in range(60):
            rows.append(
                {
                    "split": split_name,
                    "label": "NORMAL",
                    "patient_id": f"{split_name}n{i}",
                    "f": rng.normal(shift, 1),
                }
            )
            rows.append(
                {
                    "split": split_name,
                    "label": "PNEUMONIA",
                    "patient_id": f"{split_name}p{i}",
                    "f": rng.normal(0, 1),
                }
            )
    feats = pd.DataFrame(rows)
    assert ds.domain_auc(feats, "NORMAL", ["f"], folds=5, seed=0) > 0.9
    assert ds.domain_auc(feats, "PNEUMONIA", ["f"], folds=5, seed=0) < 0.7


def test_end_to_end_report_and_mlflow_run(tmp_path, monkeypatch, capsys):
    make_tiny_dataset(tmp_path / "data" / "raw")
    with isolated_workspace(tmp_path):
        for module in (inventory, split):
            monkeypatch.setattr(sys, "argv", [module.__name__])
            assert module.main() == 0
        splits = pd.read_csv(tmp_path / "data" / "splits.csv")
        test = splits[splits["split"] == "test"]
        runs = [f"{s}.seed{x}" for s in ("custom_cnn_v2", "mobilenetv2", "densenet121") for x in (42, 43, 44)]
        preds = test[["rel_path", "patient_id"]].assign(y=(test["label"] == "PNEUMONIA").astype(int))
        for r in runs:
            preds[r] = np.where(preds["y"] == 1, 0.9, 0.6)  # every NORMAL is a false alarm at 0.5
        monkeypatch.setattr(ds, "load_test_predictions", lambda cfg: (preds, {r: 0.5 for r in runs}))
        monkeypatch.setattr(sys, "argv", ["src.diagnose_shift"])
        assert ds.main() == 0
        out = capsys.readouterr().out
        assert "## Predictions (written before the analysis)" in out and "**P4**" in out
        report = tmp_path / "artifacts" / "reports"
        assert {"shift_diagnosis.md", "shift_features.csv", "shift_metadata_distributions.png"} <= {
            p.name for p in report.iterdir()
        }
        feats = pd.read_csv(report / "shift_features.csv")
        assert "dhash" not in feats.columns and len(feats) == (splits["split"] != "excluded").sum()
        run = mlflow.search_runs(experiment_names=["pneumonia-eval"], output_format="list")[0]
        assert run.data.tags["run_type"] == "analysis"
        assert run.data.metrics["errors.n_false_alarm"] == run.data.metrics["errors.n_normal"]
    mlflow.set_tracking_uri(None)
