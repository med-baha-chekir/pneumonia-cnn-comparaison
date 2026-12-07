"""G5: the single final evaluation on target-final (ADR-0015, addendum 4). No training, no new prediction.

Usage (laptop):
    python -m src.g5_final
Reads the official-test probabilities already logged by the final evaluation, keeps ONLY the
target-final rows, and reports:
  - primary: the served model (DenseNet121 seed 42) at (A) its validation threshold and (B) its target-dev
    threshold, with patient-bootstrap CIs and the paired difference (B) - (A); verdict of H11;
  - secondary, descriptive: every model (seed mean) at both thresholds.
Once only: refuses if a finished `pneumonia-eval` run with tag split=target-final exists. Nothing here chooses
anything: the served model and threshold were fixed before (ADR-0015), whatever the numbers are.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import pandas as pd

from src.config import load_config
from src.evaluate import evaluate_models
from src.target_threshold import FINAL, load_logged_test
from src.tracking import configure, tracked_run
from src.utils.logging_setup import setup_logging

log = logging.getLogger(__name__)

METRICS = ("recall", "specificity", "precision", "f1", "roc_auc", "pr_auc")


class AlreadyEvaluatedError(RuntimeError):
    """target-final was already evaluated: it is used once."""


def target_final_only(preds: pd.DataFrame, target: pd.DataFrame) -> pd.DataFrame:
    if set(preds["rel_path"]) != set(target["rel_path"]):
        raise ValueError("logged test predictions and target_split.csv do not cover the same images")
    final_paths = set(target.loc[target["target_split"] == FINAL, "rel_path"])
    return preds[preds["rel_path"].isin(final_paths)].sort_values("rel_path").reset_index(drop=True)


def refuse_if_done(client, cfg: dict) -> None:
    exp = client.get_experiment_by_name(cfg["generalisation"]["experiment"])
    done = client.search_runs(
        [exp.experiment_id] if exp else [],
        filter_string="tags.split = 'target-final' and attributes.status = 'FINISHED'",
    )
    if done:
        raise AlreadyEvaluatedError(
            f"target-final already evaluated (run {done[0].info.run_id}): used once only"
        )


def evaluate(final: pd.DataFrame, val_t: dict, dev_t: dict, served: str, b: dict) -> tuple[dict, dict]:
    """(primary, secondary) results of evaluate_models on the target-final rows."""
    y, groups = final["y"].to_numpy(), final["patient_id"].to_numpy()
    p = final[served].to_numpy()
    primary = evaluate_models(
        y,
        groups,
        {"A": [(p, val_t[served])], "B": [(p, dev_t[served])]},
        b["replicates"],
        b["seed"],
        b["level"],
    )
    models = list(dict.fromkeys(k.rsplit(".seed", 1)[0] for k in val_t))
    runs = {}
    for m in models:
        keys = [k for k in val_t if k.rsplit(".seed", 1)[0] == m]
        runs[f"{m} @val"] = [(final[k].to_numpy(), val_t[k]) for k in keys]
        runs[f"{m} @dev"] = [(final[k].to_numpy(), dev_t[k]) for k in keys]
    secondary = evaluate_models(y, groups, runs, b["replicates"], b["seed"], b["level"])
    return primary, secondary


def h11(primary: dict, min_gain: float, min_recall: float) -> dict:
    a, bb = primary["models"]["A"], primary["models"]["B"]
    gain = bb["specificity"]["mean"] - a["specificity"]["mean"]
    return {
        "specificity_gain": gain,
        "recall_B": bb["recall"]["mean"],
        "holds": bool(gain >= min_gain and bb["recall"]["mean"] >= min_recall),
    }


def _ci(d: dict) -> str:
    return f"{d['mean']:.3f} [{d['ci_low']:.3f}, {d['ci_high']:.3f}]"


def _diff(d: dict) -> str:
    real = " (real)" if d["ci_low"] > 0 or d["ci_high"] < 0 else ""
    return f"{d['mean']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]{real}"


def render_report(primary, secondary, verdict, thresholds, counts, cfg) -> str:
    g5 = cfg["g5"]
    mark = "✓ holds" if verdict["holds"] else "✗ does not hold"
    lines = [
        "# G5: final evaluation on target-final, once (ADR-0015, addendum 4)",
        "",
        f"> {cfg['project']['disclaimer']} Logged official-test probabilities, **target-final rows only** "
        f"({counts['images']} images: {counts['NORMAL']} NORMAL, {counts['PNEUMONIA']} PNEUMONIA; "
        f"{counts['patients']} patients). 95% patient-bootstrap CIs, "
        f"{cfg['final_eval']['bootstrap']['replicates']} replicates. Nothing here changed any choice.",
        "",
        f"## Primary: the served model `{g5['served_run']}`",
        "",
        "| | threshold | " + " | ".join(METRICS) + " |",
        "|---|---|" + "---|" * len(METRICS),
    ]
    for key, label in (("A", "(A) validation threshold"), ("B", "(B) target-dev threshold, **served**")):
        cells = " | ".join(_ci(primary["models"][key][m]) for m in METRICS)
        lines.append(f"| {label} | {thresholds[key]:.4f} | {cells} |")
    diff = primary["diffs"]["A-B"]
    flipped = {
        m: {**diff[m], "mean": -diff[m]["mean"], "ci_low": -diff[m]["ci_high"], "ci_high": -diff[m]["ci_low"]}
        for m in METRICS
    }
    lines += [
        "| (B) − (A), paired | | " + " | ".join(_diff(flipped[m]) for m in METRICS) + " |",
        "",
        f"- **H11** (specificity gain ≥ {g5['h11_min_specificity_gain']} and recall of (B) ≥ "
        f"{g5['h11_min_recall']}): {mark}: gain {verdict['specificity_gain']:+.3f}, recall (B) "
        f"{verdict['recall_B']:.3f}.",
        "",
        "## Secondary, descriptive: every model, mean over seeds 42–44",
        "",
        "| model @ threshold | " + " | ".join(METRICS) + " |",
        "|---|" + "---|" * len(METRICS),
    ]
    for name, res in secondary["models"].items():
        lines.append(f"| {name} | " + " | ".join(_ci(res[m]) for m in METRICS) + " |")
    lines += ["", "Paired difference target-dev threshold − validation threshold, per model:", ""]
    lines += ["| model | recall | specificity |", "|---|---|---|"]
    for name in secondary["models"]:
        if name.endswith(" @val"):
            m = name[: -len(" @val")]
            d = secondary["diffs"][f"{m} @val-{m} @dev"]
            flip = {
                k: {"mean": -d[k]["mean"], "ci_low": -d[k]["ci_high"], "ci_high": -d[k]["ci_low"]}
                for k in ("recall", "specificity")
            }
            lines.append(f"| {m} | {_diff(flip['recall'])} | {_diff(flip['specificity'])} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/generalisation.yaml")
    args = parser.parse_args()
    os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
    cfg = load_config(args.config)
    setup_logging(cfg["logging"]["level"])
    import mlflow

    from src.final_eval import require_clean_code

    require_clean_code(cfg)
    configure(cfg)
    client = mlflow.MlflowClient()
    try:
        refuse_if_done(client, cfg)
    except AlreadyEvaluatedError as err:
        log.error("REFUSED (ADR-0015): %s", err)
        return 1
    preds, val_t, source = load_logged_test(cfg)
    final = target_final_only(preds, pd.read_csv(cfg["generalisation"]["target_split_file"]))
    del preds
    dev_t = {k: float(client.get_run(r).data.tags["threshold.target_dev"]) for k, r in source.items()}
    served = cfg["g5"]["served_run"]
    b = cfg["final_eval"]["bootstrap"]
    primary, secondary = evaluate(final, val_t, dev_t, served, b)
    verdict = h11(primary, cfg["g5"]["h11_min_specificity_gain"], cfg["g5"]["h11_min_recall"])
    counts = {
        "images": len(final),
        "NORMAL": int((final["y"] == 0).sum()),
        "PNEUMONIA": int((final["y"] == 1).sum()),
        "patients": int(final["patient_id"].nunique()),
    }
    text = render_report(primary, secondary, verdict, {"A": val_t[served], "B": dev_t[served]}, counts, cfg)
    out = Path(cfg["paths"]["artifact_dir"]) / "reports"
    out.mkdir(parents=True, exist_ok=True)
    (out / "g5_final.md").write_text(text)
    with tracked_run(
        cfg,
        args.config,
        run_type="evaluation",
        run_name="g5-target-final",
        experiment=cfg["generalisation"]["experiment"],
    ):
        mlflow.set_tags({"split": "target-final", "served_run": served, "source_run": source[served]})
        metrics = {
            "prediction.H11": float(verdict["holds"]),
            "h11.specificity_gain": verdict["specificity_gain"],
        }
        for key in ("A", "B"):
            for m in METRICS:
                for stat in ("mean", "ci_low", "ci_high"):
                    metrics[f"{key}.{m}.{stat}"] = primary["models"][key][m][stat]
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(out / "g5_final.md"))
    client.set_tag(source[served], "eval.target-final.done", "true")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
