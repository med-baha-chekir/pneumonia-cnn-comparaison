"""Tests for src/tracking.py. No network: they force the local SQLite fallback in a temp folder."""

import os
import re

import mlflow
import pytest

from src.config import load_config
from src.tracking import flatten, provenance, tracked_run


@pytest.fixture
def offline_cfg(tmp_path, monkeypatch):
    cfg = load_config("configs/base.yaml")  # (also loads .env: remove the token afterwards)
    for var in ("DAGSHUB_TOKEN", "MLFLOW_TRACKING_PASSWORD", "MLFLOW_TRACKING_USERNAME"):
        monkeypatch.delenv(var, raising=False)
    cfg["paths"]["mlruns_dir"] = str(tmp_path / "mlruns")
    yield cfg
    mlflow.set_tracking_uri(None)


def test_flatten_nested_config():
    assert flatten({"a": {"b": 1, "c": {"d": 2}}, "e": 3}) == {"a.b": 1, "a.c.d": 2, "e": 3}


def test_provenance_has_the_traceability_tags():
    tags = provenance(load_config("configs/base.yaml"))
    for key in (
        "git.commit",
        "git.dirty",
        "data.splits_md5",
        "env.pins_ok",
        "env.tensorflow",
        "reproducible",
    ):
        assert key in tags, key
    assert re.fullmatch(r"[0-9a-f]{40}|unknown", tags["git.commit"])
    assert tags["reproducible"] in ("True", "False")


def test_reproducible_requires_clean_code():
    tags = provenance(load_config("configs/base.yaml"))
    if tags["git.dirty"] == "True":
        assert tags["reproducible"] == "False"


def test_without_token_runs_go_to_the_local_store_and_are_tagged(offline_cfg):
    with tracked_run(
        offline_cfg, "configs/base.yaml", run_type="smoke", run_name="t", experiment="unit-test"
    ) as run:
        mlflow.log_metric("m", 0.5)
    assert mlflow.get_tracking_uri().startswith("sqlite:///")
    data = mlflow.get_run(run.info.run_id).data
    assert data.tags["tracking.fallback"] == "True"
    assert data.tags["run_type"] == "smoke"
    assert data.metrics["m"] == 0.5
    assert data.params["split.seed"] == "42"  # config logged as flat params
    assert not any(k.startswith(("paths.", "tracking.")) for k in data.params)  # no machine-specific params
    artifacts = [a.path for a in mlflow.artifacts.list_artifacts(run_id=run.info.run_id)]
    assert "config" in artifacts  # resolved config saved with the run


@pytest.mark.parametrize("before", [None, "300"])
def test_short_timeout_only_during_the_reachability_check(offline_cfg, monkeypatch, before):
    """F19: the 20 s timeout must not stay active for the run (a slow server would crash it)."""
    from src import tracking

    if before is None:
        monkeypatch.delenv("MLFLOW_HTTP_REQUEST_TIMEOUT", raising=False)
    else:
        monkeypatch.setenv("MLFLOW_HTTP_REQUEST_TIMEOUT", before)
    monkeypatch.setenv("DAGSHUB_TOKEN", "fake-token-for-test")
    seen = {}

    def fake_search(**kwargs):
        seen["timeout"] = os.environ["MLFLOW_HTTP_REQUEST_TIMEOUT"]

    monkeypatch.setattr(mlflow, "search_experiments", fake_search)
    offline_cfg["tracking"]["uri"] = "https://example.invalid/x.mlflow"
    assert tracking.configure(offline_cfg).startswith("https://")
    assert seen["timeout"] == "20"  # short during the check
    assert os.environ.get("MLFLOW_HTTP_REQUEST_TIMEOUT") == before  # restored afterwards


def test_unknown_run_type_is_rejected(offline_cfg):
    with pytest.raises(ValueError):
        with tracked_run(offline_cfg, "configs/base.yaml", run_type="final-for-real"):
            pass


def test_no_token_ever_in_logged_params(offline_cfg, monkeypatch):
    monkeypatch.setenv("SOME_SECRET_LOOKING_VAR", "abc")
    with tracked_run(offline_cfg, "configs/base.yaml", run_type="probe", experiment="unit-test") as run:
        pass
    params = mlflow.get_run(run.info.run_id).data.params
    assert not any("token" in k.lower() or "password" in k.lower() for k in params)
