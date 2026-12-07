"""Unit tests: version check (R9), logging setup, seeds, and the download script's offline paths."""

import logging
import random
import sys

import numpy as np
import pytest

from src import env_check
from src.data import download
from src.utils.logging_setup import setup_logging
from src.utils.seed import set_seed


def test_read_pins_ignores_comments_and_unpinned(tmp_path):
    req = tmp_path / "r.txt"
    req.write_text("# comment\nfoo==1.2.3  # why\n\n-r other.txt\nbar>=2\nbaz==0.1\n")
    assert env_check.read_pins(req) == {"foo": "1.2.3", "baz": "0.1"}


def test_check_reports_mismatch_and_missing(tmp_path):
    req = tmp_path / "r.txt"
    req.write_text("pytest==0.0.1\ndefinitely-not-installed-pkg==1.0\n")
    pyver = tmp_path / ".python-version"
    pyver.write_text("2.7\n")
    problems = env_check.check(req, pyver)
    assert len(problems) == 3  # python, pytest version, missing package
    assert any("MISSING" in p for p in problems)


def test_all_requirements_are_exactly_pinned():
    """R9: every runtime dependency uses '==' (no ranges), so Colab and the laptop match."""
    for line in open("requirements.txt"):
        line = line.split("#", 1)[0].strip()
        if line:
            assert "==" in line, f"not pinned: {line}"


def test_env_check_cli_matches_this_environment(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["src.env_check"])
    assert env_check.main() == 0


def test_logging_setup_levels_and_file(tmp_path):
    log_file = tmp_path / "logs" / "run.log"
    setup_logging("warning", log_file=log_file)
    logging.getLogger("x").warning("hello file")
    assert "hello file" in log_file.read_text()
    with pytest.raises(ValueError):
        setup_logging("LOUD")
    setup_logging("INFO")  # restore


def test_same_seed_same_numbers():
    import tensorflow as tf

    def draw():
        return random.random(), float(np.random.rand()), float(tf.random.uniform(()))

    set_seed(7)
    first = draw()
    set_seed(7)
    assert draw() == first
    set_seed(8)
    assert draw() != first


def test_download_skips_when_data_present(tmp_path, monkeypatch):
    (tmp_path / "raw" / "x").mkdir(parents=True)
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["src.data.download"])
    assert download.main() == 0


def test_download_refuses_without_credentials(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "empty"))
    monkeypatch.setattr(sys, "argv", ["src.data.download"])
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)  # ignore a local .env
    for var in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY"):
        monkeypatch.delenv(var, raising=False)
    assert download.main() == 1


def test_imported_module_version_is_checked_not_only_the_package_list(monkeypatch):
    """F38: Colab listed opencv-python-headless 5.1.0 but imported cv2 4.14.0 from another package."""
    import importlib
    import types

    fake = types.SimpleNamespace(__version__="4.14.0")
    monkeypatch.setattr(importlib, "import_module", lambda name: fake)
    pins = {"opencv-python-headless": "5.1.0.95"}
    assert env_check.imported_mismatches(pins) == {"opencv-python-headless": ("5.1.0.95", "4.14.0")}
    assert env_check.imported_mismatches({"opencv-python-headless": "4.14.0.94"}) == {}  # 3 vs 4 parts: same
    assert env_check.imported_mismatches({"numpy": "2.4.6"}) == {}  # only listed modules are imported


def test_provenance_marks_an_imported_mismatch_as_not_reproducible(monkeypatch):
    from src import tracking
    from src.config import load_config

    monkeypatch.setattr(tracking, "imported_mismatches", lambda pins: {"opencv-python-headless": ("5", "4")})
    tags = tracking.provenance(load_config("configs/custom_cnn.yaml"))
    assert tags["env.pins_ok"] == "False" and tags["reproducible"] == "False"
    assert tags["env.imported_mismatch.opencv-python-headless"] == "4 != 5"
