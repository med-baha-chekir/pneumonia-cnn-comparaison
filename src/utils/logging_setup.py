"""One place to configure logging for every script.

Why not print()? A log line has a time, a level (DEBUG < INFO < WARNING < ERROR) and the module
that wrote it. You can turn detail up or down from the config without editing code, and later
send the same lines to a file or to MLflow.

Usage (once, at the start of a script):
    from src.utils.logging_setup import setup_logging
    setup_logging(cfg["logging"]["level"])

In every module:
    import logging
    log = logging.getLogger(__name__)
    log.info("Loaded %d images", n)
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def setup_logging(level: str = "INFO", log_file: str | Path | None = None) -> None:
    """Send log lines to the console (and optionally a file). Safe to call more than once."""
    numeric_level = logging.getLevelName(level.upper())
    if not isinstance(numeric_level, int):
        raise ValueError(f"Unknown log level '{level}' (use DEBUG, INFO, WARNING or ERROR)")

    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file is not None:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))

    # force=True replaces earlier handlers: rerunning a Colab cell does not duplicate lines.
    logging.basicConfig(
        level=numeric_level, format=FORMAT, datefmt=DATE_FORMAT, handlers=handlers, force=True
    )
