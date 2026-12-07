"""Check that the running environment matches the pinned versions (requirement R9).

Usage (from the repo root, on Colab or on the laptop):
    python -m src.env_check            # versions only
    python -m src.env_check --gpu      # also list GPUs seen by TensorFlow

Exit code 0 = everything matches, 1 = at least one mismatch.
"""

from __future__ import annotations

import argparse
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Packages whose IMPORTED module is checked too (F38): two distributions can ship the same module, and
# the package list then shows one version while Python imports another.
IMPORTED = {"opencv-python-headless": "cv2"}


def read_pins(requirements: Path) -> dict[str, str]:
    """Return {package: version} for every 'name==version' line."""
    pins = {}
    for line in requirements.read_text().splitlines():
        line = line.split("#", 1)[0].strip()  # drop comments
        if "==" in line:
            name, ver = line.split("==", 1)
            pins[name.strip()] = ver.strip()
    return pins


def imported_mismatches(pins: dict[str, str]) -> dict[str, tuple[str, str]]:
    """{package: (pinned, imported)} where the imported module's version differs from the pin."""
    import importlib

    out = {}
    for name, module in IMPORTED.items():
        if name not in pins:
            continue
        try:
            got = getattr(importlib.import_module(module), "__version__", "unknown")
        except ImportError:
            got = "MISSING"
        # the module version has 3 parts (4.14.0), the package pin may have 4 (4.14.0.94)
        if got != pins[name] and not pins[name].startswith(got + "."):
            out[name] = (pins[name], got)
    return out


def check(requirements: Path, python_version_file: Path) -> list[str]:
    """Compare installed versions with the pins. Return a list of problems."""
    problems = []

    expected_py = python_version_file.read_text().strip()  # e.g. "3.13"
    actual_py = f"{sys.version_info.major}.{sys.version_info.minor}"
    status = "OK " if actual_py == expected_py else "BAD"
    print(f"[{status}] python      expected {expected_py:<10} got {sys.version.split()[0]}")
    if actual_py != expected_py:
        problems.append(f"python {actual_py} != {expected_py}")

    pins = read_pins(requirements)
    for name, expected in pins.items():
        try:
            actual = version(name)
        except PackageNotFoundError:
            actual = "MISSING"
        status = "OK " if actual == expected else "BAD"
        print(f"[{status}] {name:<11} expected {expected:<10} got {actual}")
        if actual != expected:
            problems.append(f"{name} {actual} != {expected}")

    for name, (expected, got) in imported_mismatches(pins).items():
        print(f"[BAD] {IMPORTED[name]:<11} (imported module) expected {expected} got {got}")
        problems.append(f"imported {IMPORTED[name]} {got} != {expected}")

    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gpu", action="store_true", help="also list GPUs")
    args = parser.parse_args()

    problems = check(REPO_ROOT / "requirements.txt", REPO_ROOT / ".python-version")

    if args.gpu:
        import tensorflow as tf  # imported late: slow, and only needed here

        gpus = tf.config.list_physical_devices("GPU")
        print(f"GPUs seen by TensorFlow: {gpus or 'none'}")

    if problems:
        print("\nEnvironment does NOT match the pins:", *problems, sep="\n  - ")
        print("Fix: pip install -r requirements.txt (then restart the runtime on Colab).")
        return 1
    print("\nEnvironment matches the pins.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
