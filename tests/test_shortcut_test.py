"""ADR-0012 addendum 1 tests: re-encoding, paired effects, verdicts, and an end-to-end run with FAKE models
whose output depends only on the file's JPEG quality and size (a known shortcut the test must detect).
Synthetic images only, local MLflow, no network."""

import sys

import mlflow
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src import shortcut_test as st
from src.config import load_config
from src.diagnose_shift import jpeg_quality
from tests.fixtures_data import isolated_workspace


def texture(seed=0, size=(160, 128)):
    grid = np.random.default_rng(seed).integers(30, 225, size=(6, 7), dtype=np.uint8)
    return Image.fromarray(grid, mode="L").resize(size, Image.Resampling.BICUBIC)


def quality_of(path):
    with Image.open(path) as img:
        return jpeg_quality(img), img.size


def test_reencode_sets_quality_and_size_and_original_keeps_the_tables(tmp_path):
    texture().save(tmp_path / "src.jpeg", quality=95)
    st.reencode(tmp_path / "src.jpeg", tmp_path / "ctrl.jpeg", "original", 1.0)
    st.reencode(tmp_path / "src.jpeg", tmp_path / "q75.jpeg", 75, 1.0)
    st.reencode(tmp_path / "src.jpeg", tmp_path / "small.jpeg", "original", 0.65)
    q_src, size_src = quality_of(tmp_path / "src.jpeg")
    q_ctrl, size_ctrl = quality_of(tmp_path / "ctrl.jpeg")
    q75, _ = quality_of(tmp_path / "q75.jpeg")
    q_small, size_small = quality_of(tmp_path / "small.jpeg")
    assert q_ctrl == pytest.approx(q_src) and size_ctrl == size_src  # control: nothing else changes
    assert q75 == pytest.approx(75, abs=2)
    assert q_small == pytest.approx(q_src) and size_small == (104, 83)  # x0.65 per side


def test_original_quality_needs_a_jpeg(tmp_path):
    texture().save(tmp_path / "a.png")
    with pytest.raises(ValueError, match="quantisation tables"):
        st.reencode(tmp_path / "a.png", tmp_path / "b.jpeg", "original", 1.0)


def test_build_condition_keeps_order_and_labels(tmp_path):
    for i in range(3):
        texture(seed=i).save(tmp_path / f"{i}.jpeg", quality=95)
    df = pd.DataFrame({"path": [str(tmp_path / f"{i}.jpeg") for i in range(3)], "y": [0, 0, 0]})
    out = st.build_condition(df, tmp_path / "cond", 75, 1.0)
    assert list(out["y"]) == [0, 0, 0] and all("cond" in p for p in out["path"])
    assert [round(quality_of(p)[0]) for p in out["path"]] == [75, 75, 75]


def fake_candidates():
    """3 models x 3 seeds. custom: flags any compressed file; mobilenet: compressed AND small, only for
    seeds 42, 43 (a weaker shortcut); densenet: never fooled."""
    return [
        {"model": m, "seed": s, "net": (m, s), "rcfg": None, "threshold": 0.5}
        for m in ("custom_cnn_v2", "mobilenetv2", "densenet121")
        for s in (42, 43, 44)
    ]


def fake_predict(net, df, rcfg):
    model, seed = net
    out = []
    for p in df["path"]:
        q, (w, h) = quality_of(p)
        compressed, small = q < 85, w * h < 0.6 * 160 * 128
        if model == "custom_cnn_v2":
            out.append(0.9 if compressed else 0.1)
        elif model == "mobilenetv2":
            out.append(0.9 if compressed and small and seed != 44 else 0.1)
        else:
            out.append(0.1)
    return np.array(out)


def test_paired_effects_and_verdicts_on_known_numbers():
    cands = fake_candidates()
    n = 6
    probs = {}
    for k, c in enumerate(cands):
        probs["control", k] = np.full(n, 0.1)
        probs["A1_quality75", k] = np.full(n, 0.9 if c["model"] == "custom_cnn_v2" else 0.1)
        probs["A2_smaller", k] = np.full(n, 0.1)
        probs["A3_both", k] = np.full(n, 0.9 if c["model"] != "densenet121" else 0.1)
        probs["B_control", k] = np.full(n, 0.9 if c["model"] == "custom_cnn_v2" else 0.1)
        probs["B_quality95", k] = np.full(n, 0.1)
    cfg = load_config("configs/shortcut_test.yaml")
    cfg["final_eval"]["bootstrap"]["replicates"] = 50
    groups = {"holdout": np.repeat(["a", "b", "c"], 2), "test": np.repeat(["d", "e", "f"], 2)}
    eff = st.paired_effects(probs, cands, groups, cfg).set_index(["condition", "model"])
    assert eff.loc[("A3_both", "custom_cnn_v2"), "delta_false_alarm"] == 1.0
    assert eff.loc[("A3_both", "densenet121"), "delta_false_alarm"] == 0.0
    assert eff.loc[("B_quality95", "custom_cnn_v2"), "delta_false_alarm"] == -1.0
    assert eff.loc[("A1_quality75", "custom_cnn_v2"), "delta_prob"] == pytest.approx(0.8)
    v = st.verdicts(eff.reset_index(), cfg)
    assert v == {"H6": True, "H7": True, "H8": False}  # only one model improves under B


def test_end_to_end_detects_a_known_shortcut(tmp_path, monkeypatch, capsys):
    """Hold-out NORMAL saved like training NORMAL (q95), test NORMAL like training PNEUMONIA (q75)."""
    rows = []
    for split_name, quality in (("holdout", 95), ("test", 75), ("val", 95), ("train", 95)):
        for p in range(4):
            for k in range(2):
                rel = f"{split_name}/NORMAL/p{p}_{k}.jpeg"
                path = tmp_path / "data" / "raw" / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                texture(seed=p * 10 + k).save(path, quality=quality)
                rows.append(
                    {
                        "rel_path": rel,
                        "filename": path.name,
                        "official_split": "train",
                        "label": "NORMAL",
                        "md5": rel,
                        "patient_id": f"{split_name}{p}",
                        "split": split_name,
                        "reason": "",
                    }
                )
    pd.DataFrame(rows).to_csv(tmp_path / "data" / "splits.csv", index=False)
    with isolated_workspace(tmp_path):
        monkeypatch.setattr(st, "load_candidates", lambda cfg: fake_candidates())
        monkeypatch.setattr(st, "predict", fake_predict)
        monkeypatch.setattr(sys, "argv", ["src.shortcut_test"])
        assert st.main() == 0
        out = capsys.readouterr().out
        assert "**H6**" in out and "✓ holds" in out
        eff = pd.read_csv(tmp_path / "artifacts" / "reports" / "shortcut_test_effects.csv")
        eff = eff.set_index(["condition", "model"])
        assert eff.loc[("A1_quality75", "custom_cnn_v2"), "delta_false_alarm"] == 1.0  # compression alone
        assert eff.loc[("A2_smaller", "custom_cnn_v2"), "delta_false_alarm"] == 0.0  # size alone: no effect
        assert eff.loc[("A3_both", "mobilenetv2"), "delta_false_alarm"] == pytest.approx(
            2 / 3
        )  # 2 of 3 seeds
        assert eff.loc[("B_quality95", "custom_cnn_v2"), "delta_false_alarm"] == -1.0  # reverse direction
        assert eff.loc[("A3_both", "densenet121"), "delta_false_alarm"] == 0.0
        run = mlflow.search_runs(experiment_names=["pneumonia-eval"], output_format="list")[0]
        assert run.data.tags["run_type"] == "analysis" and run.data.metrics["prediction.H6"] == 1.0
        assert not list((tmp_path / "artifacts").rglob("*.jpeg"))  # no image left behind
    mlflow.set_tracking_uri(None)
