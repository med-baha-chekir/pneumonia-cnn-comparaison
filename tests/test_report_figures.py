"""G6 figure tests: numbers come from the versioned reports; figures are vector-only (no raster)."""

from pathlib import Path

import pytest

from src.report import figures as fg

RESULTS = Path("docs/results")


def test_results_are_read_from_the_versioned_reports():
    res = fg.results(RESULTS)
    assert len(res) == 4
    test = res["Test officiel\n(seuil val)"]
    assert test["custom_cnn_v2"]["specificity"] == pytest.approx((0.4214, 0.3645, 0.4776))
    recal = res["Target-final\n(seuil recalibré)"]
    assert recal["densenet121"]["specificity"] == pytest.approx((0.775, 0.703, 0.846))


def test_served_confusions_match_the_g5_rates():
    conf = fg.served_confusions(RESULTS)
    a, b = conf["(A) seuil validation"], conf["(B) seuil recalibré (retenu)"]
    assert (a["tp"], a["fn"], a["tn"], a["fp"]) == (189, 1, 68, 49)
    assert (b["tp"], b["fn"], b["tn"], b["fp"]) == (187, 3, 92, 25)
    assert b["threshold"] == pytest.approx(0.9620)


def test_summary_table_rows_come_from_the_reports():
    """Recap table (G6.5): 3 blocks x 3 models x 6 metrics, means copied from docs/results/."""
    rows = fg.summary_rows(RESULTS)
    assert len(rows) == 3
    assert all(len(models) == 3 and all(len(v) == 6 for v in models.values()) for models in rows.values())
    test = next(block for name, block in rows.items() if name.startswith("Test officiel"))
    # recall, specificity, precision, f1, roc_auc, pr_auc of final_eval_test.md
    assert test["densenet121"] == pytest.approx([0.9948, 0.5960, 0.8049, 0.8898, 0.9635, 0.9719])
    recal = next(block for name, block in rows.items() if name.startswith("Target-final"))
    assert recal["mobilenetv2"][:2] == pytest.approx([0.975, 0.818])


def test_figures_are_vector_only(tmp_path):
    """Image-safety rule: a report figure never embeds a raster picture (and so never a patient image)."""
    from src.config import load_config

    conf = fg.served_confusions(RESULTS)
    fg.save(fg.fig_confusions(conf), "c", tmp_path, tmp_path)
    targets = {"recall": 0.95, "specificity": 0.70, "roc_auc": 0.95}
    fg.save(fg.fig_summary_table(fg.summary_rows(RESULTS), targets), "t", tmp_path, tmp_path)
    fg.save(
        fg.fig_architecture("densenet121", load_config("configs/densenet121.yaml")), "a", tmp_path, tmp_path
    )
    for svg in tmp_path.glob("*.svg"):
        assert "<image" not in svg.read_text()
    committed = list(Path("docs/figures").glob("*.svg"))
    assert committed and all("<image" not in f.read_text() for f in committed)
