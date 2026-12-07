"""Experiment tracking with MLflow (step 1.7, ADR-0006).

Every run records WHAT was run (params, metrics, files) and WHERE IT CAME FROM (provenance):
git commit, uncommitted changes, data fingerprint, library versions, machine.
A run is tagged `reproducible=true` only if code is committed, pins match, and splits.csv matches the
reference fingerprint committed in data/splits.md5 (the split used for every reported result).

Usage in code:
    from src.tracking import tracked_run
    with tracked_run(cfg, config_path, run_type="exploration", run_name="tiny-cnn") as run:
        mlflow.log_metric("recall", 0.97)

Connectivity check (logs a tiny probe run, no TensorFlow):
    python -m src.tracking
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import logging
import os
import platform
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import yaml

from src.config import REPO_ROOT, load_config
from src.env_check import imported_mismatches, read_pins
from src.utils.logging_setup import setup_logging

log = logging.getLogger(__name__)

RUN_TYPES = ("official", "exploration", "smoke", "probe", "evaluation", "analysis")  # 2.4a, ADR-0012


# ---------------------------------------------------------------- provenance helpers


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True, timeout=10)
        return out.stdout.strip() if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def _md5(path: Path) -> str | None:
    if not path.is_file():
        return None
    return hashlib.md5(path.read_bytes()).hexdigest()


def _reference_md5(path: Path) -> str | None:
    """md5 of the reference split, committed as the first word of data/splits.md5."""
    if not path.is_file():
        return None
    words = path.read_text().split()
    return words[0] if words else None


def _running_on_colab() -> bool:
    return "COLAB_RELEASE_TAG" in os.environ or "google.colab" in sys.modules


def provenance(cfg: dict) -> dict[str, str]:
    """Tags that let anyone trace a run back to its exact code, data and environment."""
    commit = _git("rev-parse", "HEAD")
    dirty = _git("status", "--porcelain", "--untracked-files=no")
    splits_file = Path(cfg["paths"]["data_dir"]) / "splits.csv"
    splits_md5 = _md5(splits_file)
    splits_ref = _reference_md5(REPO_ROOT / "data" / "splits.md5")

    pins = read_pins(REPO_ROOT / "requirements.txt")
    installed = {}
    for name in pins:
        try:
            installed[name] = version(name)
        except PackageNotFoundError:
            installed[name] = "MISSING"
    imported_bad = imported_mismatches(pins)  # F38: the module really imported must match too
    pins_ok = all(installed[n] == v for n, v in pins.items()) and not imported_bad

    tags = {
        "git.commit": commit or "unknown",
        "git.branch": _git("rev-parse", "--abbrev-ref", "HEAD") or "unknown",
        "git.dirty": str(bool(dirty)) if dirty is not None else "unknown",
        "data.splits_md5": splits_md5 or "missing",
        "data.splits_matches_reference": str(splits_md5 is not None and splits_md5 == splits_ref),
        "env.python": platform.python_version(),
        "env.pins_ok": str(pins_ok),
        **{f"env.imported_mismatch.{n}": f"{got} != {exp}" for n, (exp, got) in imported_bad.items()},
        "env.host": "colab" if _running_on_colab() else platform.node() or "unknown",
        **{
            f"env.{name}": installed[name]
            for name in ("tensorflow", "keras", "numpy", "scikit-learn", "mlflow")
            if name in installed
        },
    }
    tags["reproducible"] = str(
        tags["git.dirty"] == "False" and pins_ok and tags["data.splits_matches_reference"] == "True"
    )
    return tags


def flatten(d: dict, prefix: str = "") -> dict[str, Any]:
    """{'training': {'batch_size': 32}} -> {'training.batch_size': 32} (MLflow params are flat)."""
    flat = {}
    for key, value in d.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(flatten(value, f"{name}."))
        else:
            flat[name] = value
    return flat


# ---------------------------------------------------------------- connection


@contextlib.contextmanager
def _temporary_env(**values: str) -> Iterator[None]:
    """Set environment variables for the duration of a block, then restore the previous state."""
    previous = {name: os.environ.get(name) for name in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for name, old in previous.items():
            if old is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = old


def configure(cfg: dict) -> str:
    """Point MLflow at the local store (default) or at a remote server given in tracking.uri.

    Returns the tracking URI actually used. Never logs or prints the token.
    """
    import mlflow

    tcfg = cfg["tracking"]
    # MLflow 3.18 refuses the old plain-folder store ("maintenance mode"): use a SQLite file instead.
    local_dir = Path(cfg["paths"]["mlruns_dir"]).resolve()
    local_dir.mkdir(parents=True, exist_ok=True)
    local_uri = f"sqlite:///{local_dir / 'mlflow.db'}"
    remote = tcfg["uri"]
    token = os.environ.get("MLFLOW_TRACKING_PASSWORD") or os.environ.get("DAGSHUB_TOKEN")

    if remote.startswith("http"):
        if not token:
            reason = "no DAGSHUB_TOKEN in the environment"
        else:
            os.environ.setdefault("MLFLOW_TRACKING_USERNAME", tcfg["username"])
            os.environ["MLFLOW_TRACKING_PASSWORD"] = token
            mlflow.set_tracking_uri(remote)
            try:
                # Short timeout ONLY for this reachability check (fast fallback when the server is down).
                # It must not stay active for the run: a slow-but-alive server would then crash it (F19).
                with _temporary_env(MLFLOW_HTTP_REQUEST_TIMEOUT="20", MLFLOW_HTTP_REQUEST_MAX_RETRIES="2"):
                    mlflow.search_experiments(max_results=1)  # cheap reachability + auth check
                log.info("MLflow tracking: %s", remote)
                return remote
            except Exception as err:  # noqa: BLE001 - any failure means: fall back
                reason = f"{type(err).__name__} while contacting the server"
        if not tcfg["fallback_to_local"]:
            raise RuntimeError(f"MLflow server unusable ({reason}) and fallback_to_local is false")
        log.warning("MLflow server unusable (%s): FALLBACK to local store %s", reason, local_uri)
    mlflow.set_tracking_uri(local_uri)
    return local_uri


@contextlib.contextmanager
def tracked_run(
    cfg: dict,
    config_path: str | Path,
    run_type: str,
    run_name: str | None = None,
    experiment: str | None = None,
    run_id: str | None = None,
) -> Iterator[Any]:
    """Start an MLflow run with provenance tags, flattened config params and the resolved config file.

    `run_id` resumes an existing run (e.g. training continued after a Colab disconnection).
    """
    import mlflow

    if run_type not in RUN_TYPES:
        raise ValueError(f"run_type must be one of {RUN_TYPES}")
    uri = configure(cfg)
    name = experiment or cfg["tracking"]["experiment"]
    if not uri.startswith("http") and mlflow.get_experiment_by_name(name) is None:
        # Local store: keep artifacts next to the database, not wherever the command was started.
        artifacts = Path(cfg["paths"]["mlruns_dir"]).resolve() / "artifacts" / name
        mlflow.create_experiment(name, artifact_location=artifacts.as_uri())
    mlflow.set_experiment(name)
    tags = provenance(cfg)
    if run_type == "official" and tags["reproducible"] != "True":
        log.warning(
            "Official run is NOT reproducible (dirty code, pin mismatch or split != data/splits.md5): "
            "it will be tagged reproducible=False and must not be reported."
        )
    with mlflow.start_run(run_id=run_id, run_name=None if run_id else run_name) as run:
        if run_id:
            mlflow.set_tag("resumed", "True")
        mlflow.set_tags(
            {
                **tags,
                "run_type": run_type,
                "config_file": str(config_path),
                "tracking.fallback": str(not uri.startswith("http")),
                "disclaimer": cfg["project"]["disclaimer"],
            }
        )
        params = {
            k: str(v)[:250] for k, v in flatten(cfg).items() if not k.startswith(("paths.", "tracking."))
        }  # machine-specific values are not params
        mlflow.log_params(params)
        with tempfile.TemporaryDirectory() as tmp:
            resolved = Path(tmp) / "resolved_config.yaml"
            resolved.write_text(yaml.safe_dump(cfg, sort_keys=False))
            mlflow.log_artifact(str(resolved), artifact_path="config")
        log.info(
            "MLflow run %s (%s) started, reproducible=%s", run.info.run_id, run_type, tags["reproducible"]
        )
        yield run


def main() -> int:
    parser = argparse.ArgumentParser(description="MLflow connectivity check: logs a tiny probe run.")
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    setup_logging(cfg["logging"]["level"])

    import mlflow

    with tracked_run(
        cfg, args.config, run_type="probe", run_name="connectivity-probe", experiment="connectivity-probe"
    ) as run:
        mlflow.log_metric("probe_metric", 1.0)
        tags = mlflow.get_run(run.info.run_id).data.tags
    print(f"Tracking URI : {mlflow.get_tracking_uri()}")
    print(f"Run id       : {run.info.run_id}")
    for key in (
        "env.host",
        "git.commit",
        "git.dirty",
        "data.splits_matches_reference",
        "env.pins_ok",
        "reproducible",
        "tracking.fallback",
    ):
        print(f"{key:<30} {tags.get(key)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
