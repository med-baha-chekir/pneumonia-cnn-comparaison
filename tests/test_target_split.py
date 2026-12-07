"""ADR-0015 G1 tests: the official test is split by patient into target-dev / target-final.

Unit tests on synthetic rows, plus LEAKAGE tests on the real data/target_split.csv, which is versioned in Git
(file names and labels only), so they also run in CI.
"""

from pathlib import Path

import pandas as pd
import pytest

from src.config import load_config
from src.data.target_split import HALVES, make_target_split

CFG = load_config("configs/target_split.yaml")
REAL = Path("data/target_split.csv")
SPLITS = Path(CFG["paths"]["data_dir"]) / "splits.csv"
POSITIVE = CFG["data"]["positive_class"]


def synthetic(n_patients=200):
    rows = []
    for p in range(n_patients):
        label = "PNEUMONIA" if p % 3 else "NORMAL"
        for k in range(1 + p % 3):  # 1 to 3 images per patient
            rows.append(
                {"rel_path": f"t/{p}_{k}.jpeg", "patient_id": f"p{p}", "label": label, "split": "test"}
            )
    rows.append({"rel_path": "train/x.jpeg", "patient_id": "q", "label": "NORMAL", "split": "train"})
    return pd.DataFrame(rows)


def test_split_is_by_patient_uses_only_test_rows_and_is_reproducible():
    df = synthetic()
    out = make_target_split(df, seed=2027)
    assert set(out["target_split"]) == set(HALVES)
    assert "train/x.jpeg" not in set(out["rel_path"]) and len(out) == (df["split"] == "test").sum()
    assert (out.groupby("patient_id")["target_split"].nunique() == 1).all()
    assert out.equals(make_target_split(df, seed=2027))
    assert not out["target_split"].equals(make_target_split(df, seed=7)["target_split"])


def test_split_refuses_a_file_without_test_rows():
    with pytest.raises(ValueError, match="no official test rows"):
        make_target_split(synthetic().assign(split="train"), seed=2027)


@pytest.fixture(scope="module")
def real():
    return pd.read_csv(REAL)


def test_real_split_no_patient_in_both_halves(real):
    assert (real.groupby("patient_id")["target_split"].nunique() == 1).all()


def test_real_split_class_shares_within_tolerance(real):
    overall = (real["label"] == POSITIVE).mean()
    for half, part in real.groupby("target_split"):
        share = (part["label"] == POSITIVE).mean()
        assert abs(share - overall) <= CFG["target_split"]["ratio_tolerance"], (half, share, overall)


def test_real_split_counts(real):
    assert len(real) == 618 and real["patient_id"].nunique() == 426  # the official test after ADR-0004
    assert real["label"].value_counts().to_dict() == {"PNEUMONIA": 387, "NORMAL": 231}
    assert real["target_split"].value_counts().to_dict() == {"target-dev": 311, "target-final": 307}


def test_real_split_matches_splits_csv_and_its_recipe(real):
    if not SPLITS.is_file():
        pytest.skip("no splits.csv here (expected in CI)")
    splits = pd.read_csv(SPLITS)
    assert sorted(real["rel_path"]) == sorted(splits.loc[splits["split"] == "test", "rel_path"])
    ts = CFG["target_split"]
    assert make_target_split(splits, ts["seed"], ts["n_splits"]).equals(real)  # regenerated identically


def test_training_code_never_reads_the_target_halves():
    for path in ("src/train.py", "src/data/dataset.py", "src/models/custom_cnn.py", "src/models/transfer.py"):
        assert "target_split" not in Path(path).read_text(), path
