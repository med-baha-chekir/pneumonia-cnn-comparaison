"""Comparison table of runs, generated FROM MLFLOW, never by hand (brief, Section 6).

For each finished run of an experiment: config, epochs, best epoch, validation metrics at the default
threshold, and stability of the validation curve computed from the per-epoch history (F16).

With --group, a second table gives mean ± std per config over its seeds; with --decide, the pre-registered
3-seed rule of ADR-0009 addendum 2 (lr_plateau vs custom_cnn_v2) is applied by `choose_custom_candidate`.

Usage:
    python -m src.compare_runs                       # experiment pneumonia-cnn, official runs
    python -m src.compare_runs --group --decide      # + mean ± std per config + ADR-0009 addendum 2 verdict
    python -m src.compare_runs --experiment smoke-tests --run-type smoke
Writes <artifact_dir>/reports/<experiment>_comparison.md and prints it.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from src.config import load_config
from src.tracking import configure
from src.train import stability_metrics
from src.utils.logging_setup import setup_logging

log = logging.getLogger(__name__)

VAL_COLUMNS = ["recall", "specificity", "precision", "f1", "roc_auc", "pr_auc"]
GROUP_COLUMNS = VAL_COLUMNS + ["early_dead", "bad_epochs", "val_auc_std"]

# ADR-0009 addendum 2: written before the seed-43/44 runs, never edited after them
INCUMBENT, CHALLENGER = "lr_plateau", "custom_cnn_v2"
RULE_SEEDS = ("42", "43", "44")
RULE_TOLERANCE = 0.01


def collect(experiment: str, run_type: str) -> pd.DataFrame:
    import mlflow

    client = mlflow.MlflowClient()
    runs = mlflow.search_runs(
        experiment_names=[experiment],
        filter_string=f"tags.run_type = '{run_type}' and attributes.status = 'FINISHED'",
        order_by=["attributes.start_time ASC"],
        output_format="list",
    )
    rows = []
    for run in runs:
        tags, metrics = run.data.tags, run.data.metrics
        history = []
        for key in ("val_auc", "val_loss"):
            for point in client.get_metric_history(run.info.run_id, key):
                while len(history) <= point.step:
                    history.append({})
                history[point.step][key] = point.value
        stab = stability_metrics([h for h in history if h])
        rows.append(
            {
                "config": tags.get("config_stem") or Path(tags.get("config_file", "?")).stem,
                "seed": run.data.params.get("seed"),
                "commit": tags.get("git.commit", "")[:7],
                "reproducible": tags.get("reproducible"),
                "epochs": int(metrics.get("epochs_run", 0)),
                "best_epoch": int(metrics.get("best_epoch", -1)),
                **{c: metrics.get(f"val.{c}") for c in VAL_COLUMNS},
                "early_dead": stab.get("stability.early_dead"),
                "bad_epochs": stab.get("stability.bad_epochs"),
                "val_auc_std": stab.get("stability.val_auc_std"),
                "val_loss_std": stab.get("stability.val_loss_std"),
                "train_s": metrics.get("train_seconds"),
                "run_id": run.info.run_id,
            }
        )
    return pd.DataFrame(rows)


def to_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return "_no finished runs_"
    shown = df.drop(columns=["run_id"])
    header = "| " + " | ".join(shown.columns) + " |\n|" + "---|" * len(shown.columns) + "\n"
    lines = ["| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |" for row in shown.values]
    return header + "\n".join(lines)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """One row per config: seeds used, then mean and std (sample, ddof=1) of each GROUP_COLUMNS metric."""
    rows = []
    for config, runs in df.groupby("config", sort=False):
        row = {"config": config, "n": len(runs), "seeds": ",".join(sorted(str(s) for s in runs["seed"]))}
        for col in GROUP_COLUMNS:
            values = pd.to_numeric(runs[col], errors="coerce")
            row[f"{col}_mean"] = values.mean()
            row[f"{col}_std"] = values.std(ddof=1) if len(runs) > 1 else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def summary_markdown(summary: pd.DataFrame) -> str:
    """mean ± std per config, 4 decimals (2 for epoch counts)."""
    header = (
        "| config | n | seeds | " + " | ".join(GROUP_COLUMNS) + " |\n|" + "---|" * (3 + len(GROUP_COLUMNS))
    )
    lines = []
    for _, r in summary.iterrows():
        cells = []
        for col in GROUP_COLUMNS:
            digits = 2 if col in ("early_dead", "bad_epochs") else 4
            mean, std = r[f"{col}_mean"], r[f"{col}_std"]
            cells.append(f"{mean:.{digits}f}" + ("" if pd.isna(std) else f" ± {std:.{digits}f}"))
        lines.append(f"| {r['config']} | {r['n']} | {r['seeds']} | " + " | ".join(cells) + " |")
    return header + "\n" + "\n".join(lines)


def choose_custom_candidate(df: pd.DataFrame) -> dict:
    """ADR-0009 addendum 2. custom_cnn_v2 replaces lr_plateau only if ALL hold (means over seeds 42, 43, 44):
    recall(v2) >= recall(lr) - 0.01, specificity(v2) >= specificity(lr) - 0.01,
    bad_epochs(v2) < bad_epochs(lr).
    Raises ValueError unless each config has exactly the seeds 42, 43, 44 (one run each)."""
    means = {}
    for config in (INCUMBENT, CHALLENGER):
        runs = df[df["config"] == config]
        seeds = sorted(str(s) for s in runs["seed"])
        if seeds != sorted(RULE_SEEDS):
            raise ValueError(f"{config}: need exactly one run per seed {RULE_SEEDS}, found {seeds}")
        means[config] = {
            c: float(pd.to_numeric(runs[c]).mean()) for c in ("recall", "specificity", "bad_epochs")
        }
    inc, cha = means[INCUMBENT], means[CHALLENGER]
    eps = 1e-9  # float noise must not flip a tie
    conditions = {
        "recall": cha["recall"] >= inc["recall"] - RULE_TOLERANCE - eps,
        "specificity": cha["specificity"] >= inc["specificity"] - RULE_TOLERANCE - eps,
        "bad_epochs": cha["bad_epochs"] < inc["bad_epochs"] - eps,
    }
    winner = CHALLENGER if all(conditions.values()) else INCUMBENT
    return {"winner": winner, "conditions": conditions, "means": means}


def decision_markdown(decision: dict) -> str:
    inc, cha = decision["means"][INCUMBENT], decision["means"][CHALLENGER]
    lines = [f"## Rule of ADR-0009 addendum 2 ({CHALLENGER} vs {INCUMBENT}, means over seeds 42, 43, 44)", ""]
    for key, ok in decision["conditions"].items():
        lines.append(
            f"- {key}: {CHALLENGER} {cha[key]:.4f} vs {INCUMBENT} {inc[key]:.4f} → {'✓' if ok else '✗'}"
        )
    lines += ["", f"**Custom-CNN candidate: `{decision['winner']}`**"]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--experiment", default=None)
    parser.add_argument("--run-type", default="official")
    parser.add_argument("--group", action="store_true", help="add a mean ± std table per config")
    parser.add_argument("--decide", action="store_true", help="apply the ADR-0009 addendum 2 rule")
    args = parser.parse_args()

    cfg = load_config(args.config)
    setup_logging(cfg["logging"]["level"])
    configure(cfg)
    experiment = args.experiment or cfg["tracking"]["experiment"]
    df = collect(experiment, args.run_type)
    text = (
        f"# Runs of experiment `{experiment}` ({args.run_type})\n\n"
        f"> {cfg['project']['disclaimer']} Validation split only, threshold "
        f"{cfg['evaluation']['threshold']}. bad_epochs = epochs with val ROC-AUC < 0.9.\n\n"
        + to_markdown(df)
        + "\n"
    )
    if args.group and not df.empty:
        text += (
            "\n## Mean ± std per config (std over seeds, ddof=1)\n\n" + summary_markdown(summarize(df)) + "\n"
        )
    status = 0
    if args.decide:
        try:
            text += "\n" + decision_markdown(choose_custom_candidate(df)) + "\n"
        except ValueError as err:  # tables are still written; the verdict is missing, so exit 1
            text += f"\n**Rule not applied:** {err}\n"
            log.error("Rule not applied: %s", err)
            status = 1
    out = Path(cfg["paths"]["artifact_dir"]) / "reports" / f"{experiment}_comparison.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(text)
    log.info("Wrote %s", out)
    return status


if __name__ == "__main__":
    sys.exit(main())
