"""Split the official test set into target-dev and target-final (ADR-0015, G1).

The official test images (`split == test` in splits.csv) are divided BY PATIENT, stratified by class, into two
halves: target-dev (allowed for choices: thresholds, configurations) and target-final (used once, for the
reported numbers). Training code never reads either half.

Usage:
    python -m src.data.target_split [--config configs/target_split.yaml]
Writes data/target_split.csv (rel_path, patient_id, label, target_split): file names and labels only.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.config import load_config
from src.utils.logging_setup import setup_logging

log = logging.getLogger(__name__)

HALVES = ("target-dev", "target-final")


def make_target_split(splits: pd.DataFrame, seed: int, n_splits: int = 2) -> pd.DataFrame:
    """target-dev = fold 0 of a patient-grouped, class-stratified K-fold of the official test rows."""
    test = splits[splits["split"] == "test"].sort_values("rel_path").reset_index(drop=True)
    if test.empty:
        raise ValueError("splits.csv has no official test rows")
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    _, dev_idx = next(sgkf.split(np.zeros(len(test)), test["label"], groups=test["patient_id"]))
    out = test[["rel_path", "patient_id", "label"]].copy()
    out["target_split"] = HALVES[1]
    out.loc[dev_idx, "target_split"] = HALVES[0]
    return out


def summary(df: pd.DataFrame, positive: str) -> pd.DataFrame:
    return df.groupby("target_split").agg(
        images=("rel_path", "size"),
        patients=("patient_id", "nunique"),
        positive_share=("label", lambda s: round(float((s == positive).mean()), 3)),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/target_split.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    setup_logging(cfg["logging"]["level"])
    data_dir = Path(cfg["paths"]["data_dir"])
    splits_path = data_dir / "splits.csv"
    if not splits_path.is_file():
        log.error("%s not found: run src.data.inventory then src.data.split first.", splits_path)
        return 1
    ts = cfg["target_split"]
    df = make_target_split(pd.read_csv(splits_path), ts["seed"], ts["n_splits"])
    out = data_dir / "target_split.csv"
    df.to_csv(out, index=False)
    log.info("Wrote %s\n%s", out, summary(df, cfg["data"]["positive_class"]).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
