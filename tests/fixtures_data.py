"""Shared tiny synthetic dataset for smoke tests (no real X-ray, CI-safe)."""

import contextlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image


def _write_image(path: Path, rng: np.random.Generator, rgb: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = rng.integers(0, 255, size=(40, 48, 3) if rgb else (40, 48), dtype=np.uint8)
    Image.fromarray(pixels).save(path, format="JPEG")


def make_tiny_dataset(raw: Path) -> None:
    """Same layout and naming patterns as the Kaggle archive (incl. a duplicated nested copy and junk)."""
    rng = np.random.default_rng(0)
    base = raw / "chest_xray"
    counter = 0
    for split_name, n_patients in (("train", 14), ("val", 2), ("test", 4)):
        for p in range(n_patients):
            pid = p + {"train": 0, "val": 100, "test": 200}[split_name]
            for k in range(2):  # pneumonia: 2 images per patient
                counter += 1
                _write_image(
                    base / split_name / "PNEUMONIA" / f"person{pid}_bacteria_{counter}.jpeg",
                    rng,
                    rgb=(k == 1),
                )
            _write_image(base / split_name / "NORMAL" / f"IM-{pid:04d}-0001.jpeg", rng)
    # the archive quirks: a nested duplicate copy and macOS junk
    nested = base / "chest_xray" / "train" / "NORMAL"
    nested.mkdir(parents=True)
    (nested / "IM-0000-0001.jpeg").write_bytes((base / "train/NORMAL/IM-0000-0001.jpeg").read_bytes())
    (base / "__MACOSX").mkdir()
    (base / "__MACOSX" / "._IM-0000-0001.jpeg").write_bytes(b"\x00\x05\x16\x07junk")


@contextlib.contextmanager
def isolated_workspace(root: Path):
    """Point every path and MLflow at `root` (local SQLite store, no network)."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("DATA_DIR", str(root / "data"))
        mp.setenv("ARTIFACT_DIR", str(root / "artifacts"))
        mp.setenv("MLRUNS_DIR", str(root / "mlruns"))
        mp.setenv("MLFLOW_TRACKING_URI", "local-only")  # not http -> local SQLite store
        mp.setenv("TF_CPP_MIN_LOG_LEVEL", "3")
        yield root
