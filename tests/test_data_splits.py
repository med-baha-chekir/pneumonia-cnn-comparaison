"""DATA tests on the real splits.csv (leakage tests of the brief, Section 5).

They run where the real data exists (laptop, Colab) and are SKIPPED elsewhere (CI has no data).
"""

import hashlib
import json

import pandas as pd
import pytest

from src.config import load_config

CFG = load_config("configs/base.yaml")
DATA_DIR = CFG["paths"]["data_dir"]
SPLITS = f"{DATA_DIR}/splits.csv"
META = f"{DATA_DIR}/splits_meta.json"
INVENTORY = f"{DATA_DIR}/interim/inventory.csv"
POSITIVE = CFG["data"]["positive_class"]


@pytest.fixture(scope="module")
def splits():
    try:
        return pd.read_csv(SPLITS)
    except FileNotFoundError:
        pytest.skip("no splits.csv here (expected in CI): run python -m src.data.split")


def test_no_patient_appears_in_more_than_one_split(splits):
    kept = splits[splits["split"] != "excluded"]
    per_patient = kept.groupby("patient_id")["split"].nunique()
    leaking = per_patient[per_patient > 1]
    assert leaking.empty, f"{len(leaking)} patients in several splits, e.g. {list(leaking.index[:5])}"


def test_no_identical_image_in_two_kept_rows(splits):
    kept = splits[splits["split"] != "excluded"]
    assert not kept["md5"].duplicated().any()


def test_class_ratios_within_tolerance(splits):
    tol = CFG["split"]["ratio_tolerance"]
    pool = splits[splits["split"].isin(["train", "val", "holdout"])]
    pool_share = (pool["label"] == POSITIVE).mean()
    for name in ("train", "val", "holdout"):
        share = (splits.loc[splits["split"] == name, "label"] == POSITIVE).mean()
        assert abs(share - pool_share) <= tol, f"{name}: {share:.3f} vs pool {pool_share:.3f}"


def test_counts_reconcile_with_the_inventory(splits):
    inv = pd.read_csv(INVENTORY)
    images = inv[(~inv["is_macos_junk"]) & (inv["copy"] == CFG["data"]["raw_copy"]) & inv["width"].notna()]
    assert len(splits) == len(images)
    assert set(splits["rel_path"]) == set(images["rel_path"])
    excluded = splits[splits["split"] == "excluded"]
    assert set(excluded["reason"]) <= {"duplicate", "patient_in_official_test"}


def test_no_unparsed_patient_ids(splits):
    assert not splits["patient_id"].str.startswith("unparsed:").any()


def test_splits_file_matches_its_recorded_fingerprint():
    try:
        meta = json.loads(open(META).read())
        digest = hashlib.md5(open(SPLITS, "rb").read()).hexdigest()
    except FileNotFoundError:
        pytest.skip("no splits here (expected in CI)")
    assert digest == meta["splits_csv_md5"], "splits.csv was changed after it was generated"
