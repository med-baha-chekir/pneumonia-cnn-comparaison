"""Inventory of every file under the raw data folder: one row per file.

For each file we record where it is (copy, split, label), what it is (size, width, height,
colour mode) and a content fingerprint (MD5). Two files with the same MD5 have identical bytes,
whatever their names or folders: that is how duplicates are detected, not by trusting folder names.

Usage:
    python -m src.data.inventory [--config configs/base.yaml]

Writes <data_dir>/interim/inventory.csv and prints a summary.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

from src.config import load_config
from src.utils.logging_setup import setup_logging

log = logging.getLogger(__name__)

SPLITS = ("train", "val", "test")
IMAGE_SUFFIXES = {".jpeg", ".jpg", ".png"}


def _md5(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def describe_file(path: Path, raw_dir: Path, labels: list[str]) -> dict:
    """Return one inventory row for a file."""
    rel = path.relative_to(raw_dir)
    parts = rel.parts
    split = next((p for p in parts if p in SPLITS), None)
    label = next((p for p in parts if p in labels), None)
    # "copy" = the folder prefix before the split, e.g. "chest_xray" or "chest_xray/chest_xray"
    copy = "/".join(parts[: parts.index(split)]) if split else "/".join(parts[:-1])
    is_macos_junk = "__MACOSX" in parts or path.name.startswith("._")

    row = {
        "rel_path": rel.as_posix(),
        "copy": copy,
        "split": split,
        "label": label,
        "filename": path.name,
        "bytes": path.stat().st_size,
        "md5": _md5(path),
        "is_macos_junk": is_macos_junk,
        "width": None,
        "height": None,
        "mode": None,
    }
    if not is_macos_junk and path.suffix.lower() in IMAGE_SUFFIXES:
        try:
            with Image.open(path) as img:  # reads the header only, not all pixels
                row["width"], row["height"] = img.size
                row["mode"] = img.mode
        except OSError as err:
            log.warning("Unreadable image %s (%s)", rel, err)
            row["mode"] = "UNREADABLE"
    return row


def build_inventory(raw_dir: Path, labels: list[str]) -> pd.DataFrame:
    files = sorted(p for p in raw_dir.rglob("*") if p.is_file())
    log.info("Scanning %d files under %s ...", len(files), raw_dir)
    return pd.DataFrame([describe_file(p, raw_dir, labels) for p in files])


def summarize(inv: pd.DataFrame) -> None:
    """Print what the inventory reveals about copies and duplicates."""
    print("\n=== Files per copy (junk = macOS metadata, not images) ===")
    print(inv.groupby(["copy", "is_macos_junk"]).size().to_string())

    images = inv[~inv["is_macos_junk"]]
    print("\n=== Real images per copy / split / label ===")
    print(
        images.pivot_table(
            index=["copy", "split"], columns="label", values="md5", aggfunc="count", fill_value=0
        ).to_string()
    )

    copies = sorted(images["copy"].unique())
    if len(copies) > 1:
        print("\n=== Are the copies identical? (compared by content, not by name) ===")
        base = images[images["copy"] == copies[0]]
        for other in copies[1:]:
            oth = images[images["copy"] == other]
            same_content = len(set(base["md5"]) & set(oth["md5"]))
            key = ["split", "label", "filename", "md5"]
            exact = len(base[key].merge(oth[key], on=key))
            print(
                f"{copies[0]!r} vs {other!r}: {len(base)} vs {len(oth)} images, "
                f"{same_content} shared contents, {exact} identical in place+name+content"
            )

    one_copy = images[images["copy"] == copies[0]]
    dup = one_copy[one_copy.duplicated("md5", keep=False)]
    print(f"\n=== Exact duplicates INSIDE one copy ({copies[0]!r}) ===")
    print(
        f"{len(dup)} files share their content with another file "
        f"({dup['md5'].nunique()} distinct contents)"
    )
    if len(dup):
        cross = dup.groupby("md5")["split"].nunique()
        print(f"of which {int((cross > 1).sum())} contents appear in MORE THAN ONE split (leakage risk)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    setup_logging(cfg["logging"]["level"])
    raw_dir = Path(cfg["paths"]["raw_dir"])
    if not raw_dir.is_dir():
        log.error("No raw data in %s: run `python -m src.data.download` first.", raw_dir)
        return 1

    inv = build_inventory(raw_dir, cfg["data"]["class_names"])
    out = Path(cfg["paths"]["data_dir"]) / "interim" / "inventory.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    inv.to_csv(out, index=False)
    log.info("Wrote %s (%d rows)", out, len(inv))
    summarize(inv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
