"""Download the Kaggle chest X-ray dataset into the config's `paths.raw_dir`.

Credentials are read by the kaggle package from the environment variable
KAGGLE_API_TOKEN (new single-token format), or from the legacy pair
KAGGLE_USERNAME + KAGGLE_KEY (set from Colab Secrets or a local .env).
They are never printed or written to disk by this script.

Usage:
    DATA_DIR=/content/data python -m src.data.download [--config configs/base.yaml]

Then: python -m src.data.inventory && python -m src.data.split (the split is checked against
data/splits.md5, the fingerprint of the split used for every reported result).
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from src.config import load_config
from src.utils.logging_setup import setup_logging

log = logging.getLogger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(description="Download the Kaggle dataset.")
    parser.add_argument("--config", default="configs/base.yaml", help="YAML config to read paths from")
    args = parser.parse_args()

    cfg = load_config(args.config)
    setup_logging(cfg["logging"]["level"])
    raw_dir = Path(cfg["paths"]["raw_dir"])
    dataset = cfg["data"]["kaggle_dataset"]

    if raw_dir.exists() and any(raw_dir.iterdir()):
        log.info("Data already present in %s, skipping download.", raw_dir)
        return 0

    has_new_token = bool(os.environ.get("KAGGLE_API_TOKEN"))
    has_legacy_pair = bool(os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))
    if not (has_new_token or has_legacy_pair):
        log.error(
            "Missing Kaggle credentials: set KAGGLE_API_TOKEN "
            "(or the legacy KAGGLE_USERNAME + KAGGLE_KEY). See README."
        )
        return 1

    # Imported here: the kaggle package tries to authenticate at import time.
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    raw_dir.mkdir(parents=True, exist_ok=True)
    log.info("Downloading %s to %s ...", dataset, raw_dir)
    api.dataset_download_files(dataset, path=str(raw_dir), unzip=True, quiet=False)

    n_images = sum(1 for _ in raw_dir.rglob("*.jpeg"))
    log.info("Done: %d .jpeg files under %s", n_images, raw_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
