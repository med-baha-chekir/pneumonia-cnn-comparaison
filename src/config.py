"""Load a YAML config: follow `extends`, merge, resolve ${ENV_VARS}, apply --set overrides.

Usage:
    python -m src.config configs/custom_cnn.yaml
    python -m src.config configs/custom_cnn.yaml --set training.batch_size=16 --set seed=7

In code:
    from src.config import load_config
    cfg = load_config("configs/custom_cnn.yaml")
    cfg["training"]["batch_size"]
"""

from __future__ import annotations

import argparse
import copy
import os
import re
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]

# ${NAME} or ${NAME:-default}
_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


class ConfigError(ValueError):
    """Raised when a config file is invalid or cannot be resolved."""


def _deep_merge(base: dict, override: dict) -> dict:
    """Return base updated with override; nested dicts are merged, not replaced."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _read_with_extends(path: Path, seen: tuple[Path, ...] = ()) -> dict:
    """Read one YAML file and, recursively, the file it extends."""
    path = path.resolve()
    if path in seen:
        raise ConfigError(f"Circular 'extends': {' -> '.join(str(p) for p in (*seen, path))}")
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")

    data = yaml.safe_load(path.read_text()) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a YAML mapping at the top level")

    parent = data.pop("extends", None)
    if parent is None:
        return data
    return _deep_merge(_read_with_extends(path.parent / parent, (*seen, path)), data)


def _resolve_env(value: Any, where: str = "") -> Any:
    """Replace ${NAME} / ${NAME:-default} in every string, recursively."""
    if isinstance(value, dict):
        return {k: _resolve_env(v, f"{where}.{k}" if where else k) for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve_env(v, f"{where}[{i}]") for i, v in enumerate(value)]
    if not isinstance(value, str):
        return value

    def replace(match: re.Match) -> str:
        name, default = match.group(1), match.group(2)
        resolved = os.environ.get(name, default)
        if resolved is None:
            raise ConfigError(f"'{where}' needs environment variable {name}, which is not set")
        return resolved

    return _ENV_PATTERN.sub(replace, value)


def _apply_override(cfg: dict, assignment: str) -> None:
    """Apply one 'dotted.key=value' override in place. The value is parsed as YAML (16 -> int)."""
    if "=" not in assignment:
        raise ConfigError(f"Override must look like key=value, got '{assignment}'")
    dotted, raw = assignment.split("=", 1)
    keys = dotted.strip().split(".")
    node = cfg
    for key in keys[:-1]:
        if not isinstance(node.get(key), dict):
            raise ConfigError(f"Override '{dotted}': '{key}' is not a section of the config")
        node = node[key]
    if keys[-1] not in node:
        raise ConfigError(f"Override '{dotted}': unknown key (typo?)")
    node[keys[-1]] = yaml.safe_load(raw)


def _anchor_paths(cfg: dict) -> None:
    """Make relative entries of `paths` absolute, relative to the repo root (not the current folder).

    Without this, "data/raw" would point to notebooks/data/raw when run from notebooks/.
    """
    for key, value in cfg.get("paths", {}).items():
        path = Path(value)
        cfg["paths"][key] = str(path if path.is_absolute() else REPO_ROOT / path)


def _validate(cfg: dict) -> None:
    """Fail early on values that would only break much later, in the middle of training."""
    for section in ("paths", "data", "training"):
        if not isinstance(cfg.get(section), dict):
            raise ConfigError(f"Missing section '{section}'")
    if not isinstance(cfg.get("seed"), int):
        raise ConfigError("'seed' must be an integer")
    size = cfg["data"].get("image_size")
    if not (isinstance(size, list) and len(size) == 2 and all(isinstance(s, int) and s > 0 for s in size)):
        raise ConfigError("'data.image_size' must be [height, width] with positive integers")
    batch = cfg["training"].get("batch_size")
    if not (isinstance(batch, int) and batch > 0):
        raise ConfigError("'training.batch_size' must be a positive integer")
    lr = cfg["training"].get("learning_rate")
    if not (isinstance(lr, (int, float)) and lr > 0):
        raise ConfigError("'training.learning_rate' must be a positive number")


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    """Load, merge, resolve and validate a config. Returns a plain nested dict."""
    try:
        from dotenv import load_dotenv  # laptop: read .env if present; real env vars win

        load_dotenv(REPO_ROOT / ".env", override=False)
    except ImportError:
        pass

    cfg = _read_with_extends(Path(path))
    for assignment in overrides or []:
        _apply_override(cfg, assignment)
    cfg = _resolve_env(cfg)
    _validate(cfg)
    _anchor_paths(cfg)
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="Print a fully resolved config.")
    parser.add_argument("config", help="path to a YAML config, e.g. configs/custom_cnn.yaml")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a value, e.g. --set training.batch_size=16 (repeatable)",
    )
    args = parser.parse_args()
    print(yaml.safe_dump(load_config(args.config, args.set), sort_keys=False), end="")


if __name__ == "__main__":
    main()
