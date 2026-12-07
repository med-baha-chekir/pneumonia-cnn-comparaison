"""Unit tests for the patient-grouped split, on a SYNTHETIC inventory (no real data needed, CI-safe).

The synthetic data mimics the real problems: several images per patient, ~3:1 imbalance,
exact duplicates, and patients shared between the official train and test folders.
"""

import numpy as np
import pandas as pd
import pytest

from src.data.split import SPLIT_NAMES, make_splits, raw_data_hash

POSITIVE = "PNEUMONIA"
SPLIT_CFG = {
    "seed": 42,
    "holdout_fraction": 0.15,
    "val_fraction": 0.15,
    "drop_exact_duplicates": True,
    "exclude_patients_in_official_test": True,
    "ratio_tolerance": 0.03,
}


def synthetic_inventory(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows, counter = [], 0

    def add(split, label, filename):
        nonlocal counter
        counter += 1
        rows.append(
            {
                "rel_path": f"chest_xray/{split}/{label}/{filename}",
                "filename": filename,
                "split": split,
                "label": label,
                "md5": f"md5-{counter}",
            }
        )

    for p in range(1, 301):  # 300 pneumonia patients, 1-5 images each
        for _ in range(rng.integers(1, 6)):
            add("train", POSITIVE, f"person{p}_bacteria_{counter + 1}.jpeg")
    for p in range(1, 301):  # 300 normal patients, mostly 1 image
        for _ in range(rng.integers(1, 3)):
            add("train", "NORMAL", f"IM-{p:04d}-0001-{counter + 1:04d}.jpeg")
    for p in range(1, 21):  # official test: 10 patients that also exist in train + 10 new ones
        pid = p if p <= 10 else 1000 + p
        add("test", POSITIVE, f"person{pid}_virus_{counter + 1}.jpeg")
    for p in range(900, 910):
        add("test", "NORMAL", f"IM-{p:04d}-0001-{counter + 1:04d}.jpeg")
    df = pd.DataFrame(rows)
    # 5 exact duplicates: same content as the patient's first image, different file name
    for i in range(5):
        src = df[df["filename"].str.startswith(f"person{50 + i}_")].iloc[0].copy()
        src["filename"] = src["filename"].replace(".jpeg", "_copy.jpeg")
        src["rel_path"] = src["rel_path"].replace(".jpeg", "_copy.jpeg")
        df = pd.concat([df, src.to_frame().T], ignore_index=True)
    return df


@pytest.fixture(scope="module")
def splits() -> pd.DataFrame:
    return make_splits(synthetic_inventory(), SPLIT_CFG, POSITIVE)


def test_every_image_gets_exactly_one_split(splits):
    assert len(splits) == len(synthetic_inventory())
    assert splits["split"].notna().all()
    assert set(splits["split"]) <= set(SPLIT_NAMES) | {"excluded"}


def test_no_patient_in_two_splits(splits):
    kept = splits[splits["split"] != "excluded"]
    splits_per_patient = kept.groupby("patient_id")["split"].nunique()
    assert (splits_per_patient == 1).all(), splits_per_patient[splits_per_patient > 1]


def test_patients_of_official_test_are_removed_from_the_pool(splits):
    test_patients = set(splits.loc[splits["split"] == "test", "patient_id"])
    pool = splits[splits["split"].isin(["train", "val", "holdout"])]
    assert not test_patients & set(pool["patient_id"])
    excluded = splits[splits["reason"] == "patient_in_official_test"]
    assert set(excluded["patient_id"]) == {f"person{p}" for p in range(1, 11)}


def test_exact_duplicates_are_dropped_once(splits):
    assert (splits["reason"] == "duplicate").sum() == 5
    kept = splits[splits["split"] != "excluded"]
    assert not kept["md5"].duplicated().any()


def test_official_test_keeps_its_own_images(splits):
    assert (splits["split"] == "test").sum() == 30
    assert (splits.loc[splits["split"] == "test", "official_split"] == "test").all()


def test_class_ratio_is_preserved(splits):
    pool = splits[splits["split"].isin(["train", "val", "holdout"])]
    pool_share = (pool["label"] == POSITIVE).mean()
    for name in ("train", "val", "holdout"):
        part = splits[splits["split"] == name]
        assert abs((part["label"] == POSITIVE).mean() - pool_share) <= 0.05, name  # small data: wider band


def test_split_sizes_are_roughly_as_configured(splits):
    pool = splits[splits["split"].isin(["train", "val", "holdout"])]
    for name, target in (("holdout", 0.15), ("val", 0.15)):
        share = (pool["split"] == name).mean()
        assert abs(share - target) < 0.05, (name, share)


def test_same_seed_same_split_and_other_seed_differs():
    inv = synthetic_inventory()
    a = make_splits(inv, SPLIT_CFG, POSITIVE)
    b = make_splits(inv, SPLIT_CFG, POSITIVE)
    c = make_splits(inv, {**SPLIT_CFG, "seed": 7}, POSITIVE)
    assert a["split"].tolist() == b["split"].tolist()
    assert a["split"].tolist() != c["split"].tolist()


def test_unparseable_names_become_their_own_group():
    inv = synthetic_inventory()
    inv.loc[0, "filename"] = "mystery.jpeg"
    out = make_splits(inv, SPLIT_CFG, POSITIVE)
    assert "unparsed:mystery.jpeg" in set(out["patient_id"])


def test_raw_data_hash_changes_when_any_file_changes():
    inv = synthetic_inventory()
    changed = inv.copy()
    changed.loc[3, "md5"] = "something-else"
    assert raw_data_hash(inv) == raw_data_hash(inv.sample(frac=1, random_state=1))  # order-independent
    assert raw_data_hash(inv) != raw_data_hash(changed)
