"""Patient-grouped, stratified split (step 1.5, ADR-0004).

From the inventory of the chosen raw copy:
    1. Parse patient IDs from file names (unparseable files become their own group, and are counted).
    2. Drop exact duplicates (same MD5), keeping the first file (finding F2).
    3. Pool = official train + val. Official test stays apart as the EXTERNAL test set.
    4. Exclude from the pool every patient who also appears in the official test (finding F9).
    5. Split the pool by patient, stratified by class: hold-out, then val, the rest is train.

Every input image gets exactly one row in splits.csv, with `split` in
{train, val, holdout, test, excluded} and a `reason` for excluded rows, so counts always reconcile.

Usage:
    python -m src.data.inventory   # if data/interim/inventory.csv is missing
    python -m src.data.split [--config configs/base.yaml]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.config import load_config
from src.data.patients import parse_patient_id
from src.utils.logging_setup import setup_logging

log = logging.getLogger(__name__)

SPLIT_NAMES = ("train", "val", "holdout", "test")


def raw_data_hash(images: pd.DataFrame) -> str:
    """One fingerprint for the whole raw copy: MD5 over the sorted (path, file MD5) list.

    Any added, removed, renamed or modified image changes it.
    """
    lines = sorted(f"{p}\t{m}" for p, m in zip(images["rel_path"], images["md5"]))
    return hashlib.md5("\n".join(lines).encode()).hexdigest()


def _group_fold(df: pd.DataFrame, fraction: float, seed: int, positive: str) -> np.ndarray:
    """Boolean mask of one patient-grouped, stratified fold of about `fraction` of df."""
    n_splits = max(2, round(1 / fraction))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    y = (df["label"] == positive).to_numpy()
    _, fold_idx = next(sgkf.split(np.zeros(len(df)), y, groups=df["patient_id"].to_numpy()))
    mask = np.zeros(len(df), dtype=bool)
    mask[fold_idx] = True
    return mask


def make_splits(images: pd.DataFrame, split_cfg: dict, positive: str) -> pd.DataFrame:
    """Assign every image to a split. `images` needs: rel_path, filename, split (official), label, md5."""
    df = (
        images[["rel_path", "filename", "split", "label", "md5"]]
        .rename(columns={"split": "official_split"})
        .sort_values("rel_path")
        .reset_index(drop=True)
    )
    df["patient_id"] = df["filename"].map(parse_patient_id)
    unparsed = df["patient_id"].isna()
    df.loc[unparsed, "patient_id"] = "unparsed:" + df.loc[unparsed, "filename"]  # own group each
    df["split"] = None
    df["reason"] = ""

    if split_cfg["drop_exact_duplicates"]:
        dup = df.duplicated("md5", keep="first")
        df.loc[dup, ["split", "reason"]] = ["excluded", "duplicate"]

    alive = df["split"].isna()
    df.loc[alive & (df["official_split"] == "test"), "split"] = "test"

    pool = alive & df["official_split"].isin(["train", "val"])
    if split_cfg["exclude_patients_in_official_test"]:
        test_patients = set(df.loc[df["split"] == "test", "patient_id"])
        leak = pool & df["patient_id"].isin(test_patients)
        df.loc[leak, ["split", "reason"]] = ["excluded", "patient_in_official_test"]
        pool &= ~leak

    seed = split_cfg["seed"]
    pool_df = df[pool]
    hold = _group_fold(pool_df, split_cfg["holdout_fraction"], seed, positive)
    df.loc[pool_df.index[hold], "split"] = "holdout"

    rest = pool_df[~hold]
    # val_fraction is a share of the whole pool: rescale to the remaining part
    val_share = split_cfg["val_fraction"] / (1 - hold.mean())
    val = _group_fold(rest, val_share, seed, positive)
    df.loc[rest.index[val], "split"] = "val"
    df.loc[rest.index[~val], "split"] = "train"
    return df


def summary_table(df: pd.DataFrame, positive: str) -> pd.DataFrame:
    kept = df[df["split"].isin(SPLIT_NAMES)]
    table = kept.pivot_table(index="split", columns="label", values="md5", aggfunc="count", fill_value=0)
    table = table.reindex(list(SPLIT_NAMES))
    table["patients"] = kept.groupby("split")["patient_id"].nunique()
    table["images"] = table.drop(columns="patients").sum(axis=1)
    table["positive_share"] = (table[positive] / table["images"]).round(3)
    table["share_of_pool"] = (table["images"] / table.loc[["train", "val", "holdout"], "images"].sum()).round(
        3
    )
    table.loc["test", "share_of_pool"] = np.nan
    return table


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    setup_logging(cfg["logging"]["level"])
    data_dir = Path(cfg["paths"]["data_dir"])
    inv_path = data_dir / "interim" / "inventory.csv"
    if not inv_path.is_file():
        log.error("%s not found: run `python -m src.data.inventory` first.", inv_path)
        return 1

    inv = pd.read_csv(inv_path)
    images = inv[(~inv["is_macos_junk"]) & (inv["copy"] == cfg["data"]["raw_copy"]) & inv["width"].notna()]
    positive = cfg["data"]["positive_class"]
    df = make_splits(images, cfg["split"], positive)

    out = data_dir / "splits.csv"
    df.to_csv(out, index=False)
    meta = {
        "raw_data_hash": raw_data_hash(images),
        "raw_copy": cfg["data"]["raw_copy"],
        "split_config": cfg["split"],
        "scikit_learn": version("scikit-learn"),
        "n_rows": len(df),
        "unparsed_patient_ids": int(df["patient_id"].str.startswith("unparsed:").sum()),
        "excluded": df.loc[df["split"] == "excluded", "reason"].value_counts().to_dict(),
        "splits_csv_md5": hashlib.md5(out.read_bytes()).hexdigest(),
    }
    (data_dir / "splits_meta.json").write_text(json.dumps(meta, indent=2))

    print(summary_table(df, positive).to_string())
    print(
        "\n"
        + json.dumps(
            {k: meta[k] for k in ("raw_data_hash", "unparsed_patient_ids", "excluded", "splits_csv_md5")},
            indent=2,
        )
    )
    log.info("Wrote %s and %s", out, data_dir / "splits_meta.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
