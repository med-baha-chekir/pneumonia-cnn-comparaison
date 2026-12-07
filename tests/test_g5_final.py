"""G5 tests (ADR-0015 addendum 4): target-final only, once only, H11, report. Synthetic data only."""

from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

from src import g5_final as g5
from src.config import load_config


def fake_test(n=120, seed=0):
    rng = np.random.default_rng(seed)
    y = np.tile([0, 1], n // 2)
    preds = pd.DataFrame(
        {"rel_path": [f"img{i}" for i in range(n)], "patient_id": [f"p{i // 2}" for i in range(n)]}
    )
    preds["y"] = y
    for m in ("custom_cnn_v2", "mobilenetv2", "densenet121"):
        for s in (42, 43, 44):
            # over-confident on new data: normals get high probabilities too
            preds[f"{m}.seed{s}"] = np.clip(0.6 + 0.35 * y + rng.normal(0, 0.12, n), 0, 1)
    target = pd.DataFrame(
        {
            "rel_path": preds["rel_path"],
            "target_split": (["target-dev"] * 2 + ["target-final"] * 2) * (n // 4),
        }
    )
    return preds, target


def test_target_final_only_keeps_exactly_the_final_rows():
    preds, target = fake_test()
    final = g5.target_final_only(preds, target)
    assert set(final["rel_path"]) == set(target.loc[target["target_split"] == "target-final", "rel_path"])
    with pytest.raises(ValueError, match="same images"):
        g5.target_final_only(preds.iloc[1:], target)


def test_refuses_when_target_final_was_already_evaluated():
    cfg = load_config("configs/generalisation.yaml")

    class Client:
        def __init__(self, runs):
            self.runs = runs

        def get_experiment_by_name(self, name):
            return NS(experiment_id="1")

        def search_runs(self, ids, filter_string):
            assert "target-final" in filter_string and "FINISHED" in filter_string
            return self.runs

    g5.refuse_if_done(Client([]), cfg)  # first time: allowed
    with pytest.raises(g5.AlreadyEvaluatedError, match="once only"):
        g5.refuse_if_done(Client([NS(info=NS(run_id="abc"))]), cfg)


def test_evaluate_h11_and_report():
    cfg = load_config("configs/generalisation.yaml")
    b = {**cfg["final_eval"]["bootstrap"], "replicates": 100}
    preds, target = fake_test()
    final = g5.target_final_only(preds, target)
    keys = [c for c in preds.columns if ".seed" in c]
    val_t = {k: 0.6 for k in keys}  # too low on the new data: many false alarms
    dev_t = {k: 0.85 for k in keys}
    primary, secondary = g5.evaluate(final, val_t, dev_t, "densenet121.seed42", b)
    a, bb = primary["models"]["A"], primary["models"]["B"]
    assert (
        bb["specificity"]["mean"] > a["specificity"]["mean"] and bb["recall"]["mean"] <= a["recall"]["mean"]
    )
    verdict = g5.h11(primary, 0.10, 0.95)
    assert verdict["specificity_gain"] == pytest.approx(bb["specificity"]["mean"] - a["specificity"]["mean"])
    assert verdict["holds"] == (verdict["specificity_gain"] >= 0.10 and verdict["recall_B"] >= 0.95)
    assert set(secondary["models"]) == {
        f"{m} @{t}" for m in ("custom_cnn_v2", "mobilenetv2", "densenet121") for t in ("val", "dev")
    }
    counts = {"images": len(final), "NORMAL": 30, "PNEUMONIA": 30, "patients": 60}
    text = g5.render_report(primary, secondary, verdict, {"A": 0.6, "B": 0.85}, counts, cfg)
    assert text.startswith("# G5") and "**H11**" in text and "| densenet121 |" in text
    assert "(B) − (A), paired" in text
