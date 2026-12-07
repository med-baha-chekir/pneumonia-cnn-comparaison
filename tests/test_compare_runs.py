"""ADR-0009 addendum 2: mean ± std per config and the pre-registered 3-seed rule, on fake runs (no MLflow)."""

import sys

import pandas as pd
import pytest

from src import compare_runs
from src.compare_runs import choose_custom_candidate, summarize


def runs(config, recall, specificity, bad_epochs, seeds=("42", "43", "44")):
    """One fake row per seed, with the columns collect() returns."""
    return [
        {
            "config": config,
            "seed": s,
            "recall": r,
            "specificity": sp,
            "bad_epochs": b,
            **{c: 0.99 for c in ("precision", "f1", "roc_auc", "pr_auc")},
            "early_dead": 0,
            "val_auc_std": 0.1,
        }
        for s, r, sp, b in zip(seeds, recall, specificity, bad_epochs, strict=True)
    ]


LR = runs("lr_plateau", [0.99, 0.99, 0.99], [0.98, 0.98, 0.98], [5, 4, 6])  # mean bad 5


def decide(v2_rows):
    return choose_custom_candidate(pd.DataFrame(LR + v2_rows))


def test_summary_gives_mean_and_sample_std_per_config():
    s = summarize(pd.DataFrame(LR)).iloc[0]
    assert (s["config"], s["n"], s["seeds"]) == ("lr_plateau", 3, "42,43,44")
    assert s["bad_epochs_mean"] == pytest.approx(5.0)
    assert s["bad_epochs_std"] == pytest.approx(1.0)  # ddof=1: values 4, 5, 6


def test_summary_markdown_shows_mean_plus_minus_std():
    text = compare_runs.summary_markdown(summarize(pd.DataFrame(LR)))
    assert "| lr_plateau | 3 | 42,43,44 |" in text and "5.00 ± 1.00" in text


def test_v2_wins_when_all_three_conditions_hold():
    # recall and specificity both exactly 0.01 lower: allowed
    d = decide(runs("custom_cnn_v2", [0.98, 0.98, 0.98], [0.97, 0.97, 0.97], [2, 2, 2]))
    assert d["winner"] == "custom_cnn_v2" and all(d["conditions"].values())


@pytest.mark.parametrize(
    "recall, specificity, bad, failed",
    [
        ([0.97, 0.98, 0.98], [0.98] * 3, [2] * 3, "recall"),  # mean recall 0.9767 < 0.98
        ([0.99] * 3, [0.96, 0.97, 0.97], [2] * 3, "specificity"),  # mean spec 0.9667 < 0.97
        ([0.99] * 3, [0.98] * 3, [5, 5, 5], "bad_epochs"),  # tie on stability keeps the simpler config
    ],
)
def test_lr_plateau_stays_when_one_condition_fails(recall, specificity, bad, failed):
    d = decide(runs("custom_cnn_v2", recall, specificity, bad))
    assert d["winner"] == "lr_plateau"
    assert [k for k, ok in d["conditions"].items() if not ok] == [failed]


@pytest.mark.parametrize("seeds", [("42", "43"), ("42", "43", "45"), ("42", "42", "43", "44")])
def test_rule_refuses_without_exactly_seeds_42_43_44(seeds):
    n = len(seeds)
    with pytest.raises(ValueError, match="need exactly one run per seed"):
        decide(runs("custom_cnn_v2", [0.99] * n, [0.98] * n, [2] * n, seeds=seeds))


def test_cli_group_and_decide(monkeypatch, tmp_path, capsys):
    v2 = runs("custom_cnn_v2", [0.99] * 3, [0.98] * 3, [1, 2, 3])
    monkeypatch.setattr(compare_runs, "configure", lambda cfg: None)
    monkeypatch.setattr(compare_runs, "collect", lambda exp, rt: pd.DataFrame(LR + v2).assign(run_id="x"))
    monkeypatch.setenv("ARTIFACT_DIR", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["src.compare_runs", "--group", "--decide"])
    assert compare_runs.main() == 0
    out = capsys.readouterr().out
    assert "Mean ± std per config" in out and "**Custom-CNN candidate: `custom_cnn_v2`**" in out


def test_cli_decide_fails_loudly_but_keeps_the_tables_when_seeds_are_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(compare_runs, "configure", lambda cfg: None)
    monkeypatch.setattr(compare_runs, "collect", lambda exp, rt: pd.DataFrame(LR).assign(run_id="x"))
    monkeypatch.setenv("ARTIFACT_DIR", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["src.compare_runs", "--group", "--decide"])
    assert compare_runs.main() == 1
    report = (tmp_path / "reports" / "pneumonia-cnn_comparison.md").read_text()
    assert "Mean ± std per config" in report and "**Rule not applied:**" in report  # tables kept
