"""E1: threshold recalibration on target-dev (ADR-0015, G2). No training, no new prediction.

Usage (laptop):
    python -m src.target_threshold
Reads the per-image official-test probabilities already logged by the final evaluation (MLflow
`pneumonia-eval`, run with tag split=test), keeps ONLY the target-dev rows of data/target_split.csv,
and for each of the 9 runs freezes the highest threshold with target-dev recall >= 0.97 (tag
`threshold.target_dev` on the
training run). target-final rows are dropped before any computation: they are used once, in G5.
Target-dev metrics at the chosen threshold are in-sample (the threshold was chosen on them) and labelled so.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config
from src.evaluate import binary_report, choose_threshold
from src.tracking import configure, tracked_run
from src.utils.logging_setup import setup_logging

log = logging.getLogger(__name__)

DEV, FINAL = "target-dev", "target-final"


class FrozenThresholdError(RuntimeError):
    """A target-dev threshold was already frozen with another value."""


def load_logged_test(cfg: dict) -> tuple[pd.DataFrame, dict, dict]:
    """(per-image test probabilities, validation thresholds, training run ids) of the test evaluation."""
    import mlflow

    client = mlflow.MlflowClient()
    exp = client.get_experiment_by_name(cfg["final_eval"]["experiment"])
    runs = client.search_runs(
        [exp.experiment_id] if exp else [],
        filter_string="tags.split = 'test' and attributes.status = 'FINISHED'",
    )
    if len(runs) != 1:
        raise RuntimeError(f"expected exactly one finished test evaluation, found {len(runs)}")
    run = runs[0]
    with tempfile.TemporaryDirectory() as tmp:
        preds = pd.read_csv(client.download_artifacts(run.info.run_id, "test_predictions.csv", tmp))
    source = json.loads(run.data.tags["source_runs"])
    val_thresholds = {key: run.data.metrics[f"{key}.threshold"] for key in source}
    return preds, val_thresholds, source


def target_dev_only(preds: pd.DataFrame, target: pd.DataFrame) -> pd.DataFrame:
    """The target-dev rows of the logged predictions; target-final rows never leave this function."""
    if set(preds["rel_path"]) != set(target["rel_path"]):
        raise ValueError("logged test predictions and target_split.csv do not cover the same images")
    dev_paths = set(target.loc[target["target_split"] == DEV, "rel_path"])
    return preds[preds["rel_path"].isin(dev_paths)].reset_index(drop=True)


def recalibrate(dev: pd.DataFrame, val_thresholds: dict, min_recall: float) -> pd.DataFrame:
    """Per run: validation threshold, target-dev threshold, and target-dev metrics at both."""
    rows = []
    for key, t_val in val_thresholds.items():
        y, p = dev["y"].to_numpy(), dev[key].to_numpy()
        t_dev = choose_threshold(y, p, min_recall)
        at_val, at_dev = binary_report(y, p, t_val), binary_report(y, p, t_dev)
        model, seed = key.rsplit(".seed", 1)
        rows.append(
            {
                "run": key,
                "model": model,
                "seed": int(seed),
                "threshold_val": t_val,
                "threshold_target_dev": t_dev,
                "dev_recall_at_val": at_val["recall"],
                "dev_specificity_at_val": at_val["specificity"],
                "dev_recall_at_dev": at_dev["recall"],
                "dev_specificity_at_dev": at_dev["specificity"],
                "dev_roc_auc": at_val["roc_auc"],
            }
        )
    return pd.DataFrame(rows)


def freeze(client, source: dict, table: pd.DataFrame) -> None:
    """Tag each training run with its target-dev threshold; refuse to change an already frozen value."""
    for _, r in table.iterrows():
        run_id = source[r["run"]]
        logged = client.get_run(run_id).data.tags.get("threshold.target_dev")
        if logged is not None and float(logged) != r["threshold_target_dev"]:
            raise FrozenThresholdError(
                f"{r['run']}: frozen {logged} != recomputed {r['threshold_target_dev']}"
            )
        if logged is None:
            client.set_tag(run_id, "threshold.target_dev", repr(float(r["threshold_target_dev"])))


def render_report(table: pd.DataFrame, cfg: dict, n_dev: dict) -> str:
    g = cfg["generalisation"]
    means = table.groupby("model", sort=False)[
        [
            "threshold_val",
            "threshold_target_dev",
            "dev_specificity_at_val",
            "dev_specificity_at_dev",
            "dev_roc_auc",
        ]
    ].mean()
    lines = [
        "# E1: threshold recalibration on target-dev (ADR-0015, G2)",
        "",
        f"> {cfg['project']['disclaimer']} No training, no new prediction: the logged official-test "
        f"probabilities, target-dev rows only ({n_dev}). target-final was not read. "
        f"Target-dev threshold = highest threshold with target-dev recall ≥ {g['min_target_dev_recall']}. "
        "Metrics at that threshold are **in-sample** (chosen on these images): "
        "the honest measure comes once, on target-final, in G5.",
        "",
        "## Per model (mean over seeds)",
        "",
        "| model | threshold (val) | threshold (target-dev) | dev specificity at val threshold "
        "| dev specificity at dev threshold (in-sample) | dev ROC-AUC |",
        "|---|---|---|---|---|---|",
    ]
    for model, r in means.iterrows():
        lines.append(
            f"| {model} | {r['threshold_val']:.4f} | {r['threshold_target_dev']:.4f} | "
            f"{r['dev_specificity_at_val']:.3f} | {r['dev_specificity_at_dev']:.3f} | "
            f"{r['dev_roc_auc']:.3f} |"
        )
    lines += [
        "",
        "## Per run (thresholds frozen as tag `threshold.target_dev` on each training run)",
        "",
        "| run | threshold (val) | threshold (target-dev) | dev recall / specificity at val | dev recall / "
        "specificity at dev (in-sample) |",
        "|---|---|---|---|---|",
    ]
    for _, r in table.iterrows():
        lines.append(
            f"| {r['run']} | {r['threshold_val']:.4f} | {r['threshold_target_dev']:.4f} | "
            f"{r['dev_recall_at_val']:.3f} / {r['dev_specificity_at_val']:.3f} | "
            f"{r['dev_recall_at_dev']:.3f} / {r['dev_specificity_at_dev']:.3f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/generalisation.yaml")
    args = parser.parse_args()
    os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
    cfg = load_config(args.config)
    setup_logging(cfg["logging"]["level"])
    import mlflow

    g = cfg["generalisation"]
    configure(cfg)
    preds, val_thresholds, source = load_logged_test(cfg)
    dev = target_dev_only(preds, pd.read_csv(g["target_split_file"]))
    del preds  # nothing below can touch target-final
    table = recalibrate(dev, val_thresholds, g["min_target_dev_recall"])
    try:
        freeze(mlflow.MlflowClient(), source, table)
    except FrozenThresholdError as err:
        log.error("REFUSED (ADR-0015): %s", err)
        return 1
    n_dev = {
        "images": len(dev),
        "NORMAL": int((dev["y"] == 0).sum()),
        "PNEUMONIA": int((dev["y"] == 1).sum()),
    }
    text = render_report(table, cfg, n_dev)

    out = Path(cfg["paths"]["artifact_dir"]) / "reports"
    out.mkdir(parents=True, exist_ok=True)
    (out / "target_threshold.md").write_text(text)
    table.to_csv(out / "target_threshold.csv", index=False)
    with tracked_run(
        cfg, args.config, run_type="analysis", run_name="target-threshold", experiment=g["experiment"]
    ):
        metrics = {}
        for _, r in table.iterrows():
            metrics.update(
                {f"{r['run']}.{c}": float(r[c]) for c in table.columns if c.startswith(("threshold", "dev"))}
            )
        mlflow.log_metrics({k: v for k, v in metrics.items() if np.isfinite(v)})
        mlflow.log_artifact(str(out / "target_threshold.md"))
        mlflow.log_artifact(str(out / "target_threshold.csv"))
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
