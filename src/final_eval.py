"""Final evaluation: HOLD-OUT, then OFFICIAL TEST, once per run (step 2.4a, ADR-0011).

Usage (inference only: laptop CPU or Colab; models come from MLflow, never copied by hand):
    python -m src.final_eval --split holdout   # also chooses the model that would be served
    python -m src.final_eval --split test      # refused until the hold-out phase is done

For each official training run of each candidate (seeds 42, 43, 44):
  1. threshold frozen from its OWN logged val predictions (ADR-0011 §1), tagged on the training run;
  2. its logged model is re-run on val: the probabilities must match the logged ones (right model, same code);
  3. predictions on the split, then seed-mean metrics with patient-bootstrap CIs and paired differences.
Results go to the MLflow experiment `final_eval.experiment`; the recap table is rendered FROM the logged
metrics. Each split is evaluated once per run (tag eval.<split>.done); a second evaluation is refused.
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
import yaml

from src.config import load_config
from src.evaluate import (
    CI_METRICS,
    binary_report,
    choose_threshold,
    evaluate_models,
    select_served_model,
)
from src.tracking import configure, provenance, tracked_run
from src.utils.logging_setup import setup_logging

log = logging.getLogger(__name__)

SPLITS = ("holdout", "test")


class ProtocolError(RuntimeError):
    """A rule of ADR-0011 would be broken: nothing is evaluated."""


# ---------------------------------------------------------------------------------------------- MLflow
def find_candidate_runs(client, cfg: dict) -> dict:
    """{candidate: {seed: run}}: exactly one official, finished, reproducible run per seed."""
    fe = cfg["final_eval"]
    exp = client.get_experiment_by_name(cfg["tracking"]["experiment"])
    if exp is None:
        raise ProtocolError(f"experiment {cfg['tracking']['experiment']!r} not found")
    out = {}
    for stem in fe["candidates"]:
        runs = client.search_runs(
            [exp.experiment_id],
            filter_string=(
                f"tags.config_stem = '{stem}' and tags.run_type = 'official' "
                "and attributes.status = 'FINISHED'"
            ),
        )
        by_seed: dict[int, list] = {}
        for run in runs:
            by_seed.setdefault(int(run.data.params["seed"]), []).append(run)
        found = {s: len(v) for s, v in sorted(by_seed.items())}
        if sorted(by_seed) != sorted(fe["seeds"]) or any(n != 1 for n in found.values()):
            raise ProtocolError(
                f"{stem}: need exactly one official run per seed {fe['seeds']}, found {found}"
            )
        for seed, (run,) in by_seed.items():
            if run.data.tags.get("reproducible") != "True":
                raise ProtocolError(f"{stem} seed {seed}: run {run.info.run_id} is not reproducible")
        out[stem] = {s: by_seed[s][0] for s in fe["seeds"]}
    return out


def check_order(runs: dict, split: str) -> None:
    """ADR-0011 §3: each split once per run, and the test only after the hold-out."""
    for stem, by_seed in runs.items():
        for seed, run in by_seed.items():
            tags = run.data.tags
            if tags.get(f"eval.{split}.done") == "True":
                raise ProtocolError(
                    f"{stem} seed {seed}: {split} already evaluated (run {tags[f'eval.{split}.run_id']})"
                )
            if split == "test" and tags.get("eval.holdout.done") != "True":
                raise ProtocolError(f"{stem} seed {seed}: run the hold-out phase first (--split holdout)")


def holdout_selection(client, runs: dict) -> tuple[str, str]:
    """The served model chosen in the hold-out phase (same hold-out evaluation run for every training run)."""
    ids = {run.data.tags.get("eval.holdout.run_id") for by_seed in runs.values() for run in by_seed.values()}
    if len(ids) != 1 or None in ids:
        raise ProtocolError(f"the training runs point to different hold-out evaluations: {ids}")
    tags = client.get_run(ids.pop()).data.tags
    return tags["selected_model"], tags["selection_reason"]


def download_csv(client, run_id: str, path: str) -> pd.DataFrame:
    with tempfile.TemporaryDirectory() as tmp:
        return pd.read_csv(client.download_artifacts(run_id, path, tmp))


def run_config(client, run, local_cfg: dict) -> dict:
    """The run's own resolved config (image size, channels, resize mode...) with THIS machine's paths."""
    with tempfile.TemporaryDirectory() as tmp:
        rcfg = yaml.safe_load(
            Path(client.download_artifacts(run.info.run_id, "config/resolved_config.yaml", tmp)).read_text()
        )
    rcfg["paths"] = local_cfg["paths"]
    return rcfg


def load_run_model(client, run):
    """The model logged by the training run (MLflow logged model, or the plain-file fallback of train.py)."""
    import keras
    import mlflow

    models = mlflow.search_logged_models(
        experiment_ids=[run.info.experiment_id],
        filter_string=f"source_run_id = '{run.info.run_id}'",
        output_format="list",
    )
    if len(models) == 1:
        return mlflow.keras.load_model(f"models:/{models[0].model_id}")
    with tempfile.TemporaryDirectory() as tmp:
        return keras.models.load_model(
            client.download_artifacts(run.info.run_id, "model_file/best.keras", tmp)
        )


def predict(model, df: pd.DataFrame, rcfg: dict) -> np.ndarray:
    from src.data.dataset import make_dataset

    return model.predict(make_dataset(df, rcfg, training=False, seed=0), verbose=0).ravel().astype(float)


def require_clean_code(cfg: dict) -> None:
    """Official evaluation needs committed code, pinned packages and the reference split, like training."""
    if provenance(cfg)["reproducible"] != "True":
        raise ProtocolError("code, pins or split are not reproducible (dirty tree?): commit first")


# ---------------------------------------------------------------------------------------------- report
def fmt(m: dict, key: str, metric: str) -> str:
    g = lambda stat: m.get(f"{key}.{metric}.{stat}", float("nan"))  # noqa: E731
    return f"{g('mean'):.4f} ± {g('std'):.4f} [{g('ci_low'):.4f}, {g('ci_high'):.4f}]"


def render_report(metrics: dict, tags: dict, cfg: dict) -> str:
    """Recap tables rendered FROM the metrics logged in MLflow (never typed by hand)."""
    fe = cfg["final_eval"]
    t = fe["targets"]
    split = tags["split"]
    lines = [
        f"# Final evaluation on `{split}` (ADR-0011)",
        "",
        f"> {cfg['project']['disclaimer']} Mean over seeds {fe['seeds']} ± std across seeds "
        f"[{int(fe['bootstrap']['level'] * 100)}% patient-bootstrap CI of the seed mean, "
        f"{fe['bootstrap']['replicates']} replicates]. Thresholds frozen on validation "
        f"(recall ≥ {fe['min_val_recall']}).",
        "",
        "| model | threshold (mean) | recall (R1) | specificity (R2) | precision | f1 | roc_auc (R3) "
        "| pr_auc | "
        f"R1 ≥ {t['recall']} | R2 ≥ {t['specificity']} | R3 ≥ {t['roc_auc']} |",
        "|" + "---|" * 11,
    ]
    for stem in fe["candidates"]:
        thr = np.mean([metrics[f"{stem}.seed{s}.threshold"] for s in fe["seeds"]])
        ok = {
            k: "✓" if metrics[f"{stem}.{k}.mean"] >= t[k] else "✗"
            for k in ("recall", "specificity", "roc_auc")
        }
        cells = " | ".join(fmt(metrics, stem, k) for k in CI_METRICS)
        lines.append(
            f"| {stem} | {thr:.4f} | {cells} | {ok['recall']} | {ok['specificity']} | {ok['roc_auc']} |"
        )
    lines += [
        "",
        "## Per run (frozen threshold, confusion matrix)",
        "",
        "| model | seed | threshold | TP | FN | TN | FP |",
    ]
    lines.append("|" + "---|" * 7)
    for stem in fe["candidates"]:
        for s in fe["seeds"]:
            k = f"{stem}.seed{s}"
            c = [int(metrics[f"{k}.{x}"]) for x in ("tp", "fn", "tn", "fp")]
            lines.append(
                f"| {stem} | {s} | {metrics[f'{k}.threshold']:.4f} | " + " | ".join(map(str, c)) + " |"
            )
    lines += ["", "## Paired differences (same patients in every replicate; CI excluding 0 = a real gap)", ""]
    lines += ["| pair | recall | specificity | roc_auc |", "|---|---|---|---|"]
    stems = fe["candidates"]
    for i, a in enumerate(stems):
        for b in stems[i + 1 :]:
            cells = []
            for k in ("recall", "specificity", "roc_auc"):
                p = f"diff.{a}-{b}.{k}"
                lo, hi = metrics[f"{p}.ci_low"], metrics[f"{p}.ci_high"]
                real = " (real)" if lo > 0 or hi < 0 else ""
                cells.append(f"{metrics[f'{p}.mean']:+.4f} [{lo:+.4f}, {hi:+.4f}]{real}")
            lines.append(f"| {a} − {b} | " + " | ".join(cells) + " |")
    lines += [
        "",
        f"**Model that would be served (chosen on hold-out):** `{tags['selected_model']}` "
        f"({tags['selection_reason']})",
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------------------------- main
def evaluate_split(cfg: dict, config_path: str, split: str) -> str:
    """Run the whole protocol for one split and return the report. Any breach raises ProtocolError."""
    import mlflow

    from src.data.dataset import load_splits

    fe = cfg["final_eval"]
    configure(cfg)
    client = mlflow.MlflowClient()
    runs = find_candidate_runs(client, cfg)
    check_order(runs, split)
    require_clean_code(cfg)
    if split == "test":
        selected, reason = holdout_selection(client, runs)

    splits = load_splits(cfg)
    df = splits[splits["split"] == split].sort_values("rel_path").reset_index(drop=True)
    val_all = splits[splits["split"] == "val"].set_index("rel_path")
    log.info("%s: %d images, %d patients", split, len(df), df["patient_id"].nunique())

    preds = df[["rel_path", "patient_id", "y"]].copy()
    model_runs: dict[str, list] = {}
    per_run: dict[str, dict] = {}
    for stem, by_seed in runs.items():
        model_runs[stem] = []
        for seed, run in by_seed.items():
            rid = run.info.run_id
            val = download_csv(client, rid, "val_predictions.csv")
            threshold = choose_threshold(val["y"], val["prob"], fe["min_val_recall"])
            logged = run.data.tags.get("threshold.frozen")
            if logged is None:  # frozen BEFORE any prediction on the split (ADR-0011 §1)
                client.set_tag(rid, "threshold.frozen", repr(threshold))
            elif float(logged) != threshold:
                raise ProtocolError(
                    f"{stem} seed {seed}: frozen threshold {logged} != recomputed {threshold}"
                )

            model, rcfg = load_run_model(client, run), run_config(client, run, cfg)
            val_df = val_all.loc[val["rel_path"]].reset_index()
            gap = float(np.max(np.abs(predict(model, val_df, rcfg) - val["prob"].to_numpy())))
            if gap > fe["val_check_tolerance"]:
                raise ProtocolError(
                    f"{stem} seed {seed}: re-predicted val differs from the logged one by {gap:.2e}"
                )
            prob = predict(model, df, rcfg)
            preds[f"{stem}.seed{seed}"] = prob
            model_runs[stem].append((prob, threshold))
            per_run[f"{stem}.seed{seed}"] = {
                "threshold": threshold,
                "val_gap": gap,
                **binary_report(df["y"], prob, threshold),
            }
            log.info("%s seed %d: threshold %.4f, val check gap %.1e", stem, seed, threshold, gap)

    b = fe["bootstrap"]
    results = evaluate_models(df["y"], df["patient_id"], model_runs, b["replicates"], b["seed"], b["level"])
    if split == "holdout":
        sizes = {
            stem: by_seed[fe["seeds"][0]].data.metrics.get("model_size_mb", 0.0)
            for stem, by_seed in runs.items()
        }
        sm = fe["served_model"]
        selected, reason = select_served_model(results, sizes, sm["min_recall_ci_low"], sm["specificity_tie"])

    metrics = {}
    for stem, by_metric in results["models"].items():
        for k, r in by_metric.items():
            metrics.update({f"{stem}.{k}.{stat}": r[stat] for stat in ("mean", "std", "ci_low", "ci_high")})
    for pair, by_metric in results["diffs"].items():
        for k, r in by_metric.items():
            metrics.update({f"diff.{pair}.{k}.{stat}": r[stat] for stat in ("mean", "ci_low", "ci_high")})
    for key, rep in per_run.items():
        metrics.update({f"{key}.{x}": rep[x] for x in ("threshold", "val_gap", "tp", "fn", "tn", "fp")})
        metrics.update({f"{key}.{x}": rep[x] for x in CI_METRICS})

    with tracked_run(
        cfg, config_path, run_type="evaluation", run_name=f"final-eval-{split}", experiment=fe["experiment"]
    ) as erun:
        eval_id = erun.info.run_id
        source = {f"{s}.seed{seed}": r.info.run_id for s, bs in runs.items() for seed, r in bs.items()}
        mlflow.set_tags(
            {
                "split": split,
                "selected_model": selected,
                "selection_reason": reason,
                "source_runs": json.dumps(source),
            }
        )
        mlflow.log_metrics(metrics)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            preds.to_csv(
                out / f"{split}_predictions.csv", index=False
            )  # file names + probabilities, no image
            (out / f"{split}_per_run.json").write_text(json.dumps(per_run, indent=2))
            for name in (f"{split}_predictions.csv", f"{split}_per_run.json"):
                mlflow.log_artifact(str(out / name))

    for by_seed in runs.values():  # only now: the split counts as used for these runs
        for run in by_seed.values():
            client.set_tag(run.info.run_id, f"eval.{split}.done", "True")
            client.set_tag(run.info.run_id, f"eval.{split}.run_id", eval_id)

    logged = client.get_run(eval_id).data  # the report comes FROM MLflow
    text = render_report(logged.metrics, logged.tags, cfg)
    report = Path(cfg["paths"]["artifact_dir"]) / "reports" / f"final_eval_{split}.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(text)
    client.log_artifact(eval_id, str(report))
    return text


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/final_eval.yaml")
    parser.add_argument("--split", required=True, choices=SPLITS)
    args = parser.parse_args()
    os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")  # readable logs
    cfg = load_config(args.config)
    setup_logging(cfg["logging"]["level"])
    try:
        print(evaluate_split(cfg, args.config, args.split))
    except ProtocolError as err:
        log.error("REFUSED (ADR-0011): %s", err)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
