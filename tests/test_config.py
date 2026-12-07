"""Unit tests for the config loader: extends, env vars, overrides, validation, path anchoring."""

import sys

import pytest

from src import config
from src.config import REPO_ROOT, ConfigError, load_config


def write(path, text):
    path.write_text(text)
    return path


BASE = """
paths: {data_dir: "${DATA_DIR:-data}", other: "/abs/place"}
seed: 1
data: {image_size: [8, 8]}
training: {batch_size: 4, learning_rate: 0.1, nested: {a: 1, b: 2}}
"""


def test_extends_merges_deeply(tmp_path):
    write(tmp_path / "base.yaml", BASE)
    child = write(tmp_path / "child.yaml", "extends: base.yaml\ntraining: {nested: {b: 3}}\n")
    cfg = load_config(child)
    assert cfg["training"]["nested"] == {"a": 1, "b": 3}  # merged, not replaced
    assert cfg["training"]["batch_size"] == 4


def test_env_var_default_and_value(tmp_path, monkeypatch):
    path = write(tmp_path / "c.yaml", BASE)
    monkeypatch.delenv("DATA_DIR", raising=False)
    assert load_config(path)["paths"]["data_dir"] == str(REPO_ROOT / "data")  # default, anchored to repo
    monkeypatch.setenv("DATA_DIR", "/content/data")
    cfg = load_config(path)
    assert cfg["paths"]["data_dir"] == "/content/data"
    assert cfg["paths"]["other"] == "/abs/place"  # absolute paths untouched


def test_missing_env_var_without_default_is_an_error(tmp_path, monkeypatch):
    monkeypatch.delenv("NOPE_NOT_SET", raising=False)
    path = write(tmp_path / "c.yaml", BASE.replace("/abs/place", "${NOPE_NOT_SET}"))
    with pytest.raises(ConfigError, match="NOPE_NOT_SET"):
        load_config(path)


def test_overrides_are_typed_and_typos_rejected(tmp_path):
    path = write(tmp_path / "c.yaml", BASE)
    assert load_config(path, ["training.batch_size=16"])["training"]["batch_size"] == 16
    for bad in ("training.batchsize=16", "nosection.x=1", "no_equal_sign", "seed.x=1"):
        with pytest.raises(ConfigError):
            load_config(path, [bad])


@pytest.mark.parametrize(
    "override",
    [
        "seed=1.5",
        "data.image_size=[8]",
        "data.image_size=[0,8]",
        "training.batch_size=0",
        "training.learning_rate=-1",
    ],
)
def test_bad_values_fail_at_load_time(tmp_path, override):
    path = write(tmp_path / "c.yaml", BASE)
    with pytest.raises(ConfigError):
        load_config(path, [override])


def test_structural_errors(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "missing.yaml")
    with pytest.raises(ConfigError, match="mapping"):
        load_config(write(tmp_path / "list.yaml", "- a\n- b\n"))
    write(tmp_path / "a.yaml", "extends: b.yaml\n")
    write(tmp_path / "b.yaml", "extends: a.yaml\n")
    with pytest.raises(ConfigError, match="Circular"):
        load_config(tmp_path / "a.yaml")
    with pytest.raises(ConfigError, match="Missing section"):
        load_config(write(tmp_path / "nosec.yaml", "seed: 1\n"))


def test_real_configs_load():
    for name in ("base", "custom_cnn", "exploration"):
        cfg = load_config(f"configs/{name}.yaml")
        assert "not a medical device" in cfg["project"]["disclaimer"]


def test_cli_prints_resolved_config(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["src.config", "configs/custom_cnn.yaml", "--set", "seed=7"])
    config.main()
    out = capsys.readouterr().out
    assert "seed: 7" in out and "custom_cnn" in out
