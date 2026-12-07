"""G3 (E2) selection: which robust-training configuration, if any, replaces the base model (ADR-0015).

Usage (laptop CPU):
    python -m src.robust_select              # G3, after launcher cell 15
    python -m src.robust_select --stage g4   # G4 CLAHE (ADR-0015 addendum 2), after launcher cell 16
For each model (DenseNet121, MobileNetV2) and each configuration (base, aug, aug_reg, aug_reg_long), seed 42:
the logged model is reloaded from MLflow (it must re-predict its own validation probabilities), then predicts
the hold-out and TARGET-DEV images (target-final is never read). Rule written before the runs:
  - guard: hold-out ROC-AUC >= 0.99;
  - a configuration replaces `base` only if its target-dev ROC-AUC minus base's has a 95% patient-bootstrap
    CI above 0 (paired);
  - winner = highest target-dev ROC-AUC among the configurations that replaced a base; none -> G4 (CLAHE).
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.config import load_config
from src.evaluate import patient_bootstrap_indices
from src.tracking import configure, tracked_run
from src.utils.logging_setup import setup_logging

log = logging.getLogger(__name__)


def config_stems(cfg: dict) -> list[tuple[str, str, str]]:
    """(model, variant, config stem) for every configuration, base first."""
    r = cfg["robust"]
    out = []
    for model in r["models"]:
        out.append((model, "base", model))
        out += [(model, v, f"{model}_{v}") for v in r["variants"]]
    return out


def find_run(client, cfg: dict, stem: str):
    exp = client.get_experiment_by_name(cfg["tracking"]["experiment"])
    runs = client.search_runs(
        [exp.experiment_id],
        filter_string=(
            f"tags.config_stem = '{stem}' and tags.run_type = 'official' "
            "and attributes.status = 'FINISHED'"
        ),
    )
    runs = [
        r
        for r in runs
        if int(r.data.params["seed"]) == cfg["robust"]["seed"]
        and r.data.tags.get("superseded") != "true"  # ADR-0015 addendum 1: duplicate sweep
    ]
    if len(runs) != 1 or runs[0].data.tags.get("reproducible") != "True":
        raise RuntimeError(
            f"{stem}: need exactly one reproducible official run with seed {cfg['robust']['seed']}"
        )
    return runs[0]


def load_predictors(cfg: dict) -> dict:
    """{stem: (model, its config)} for every configuration; each re-predicts its logged val probabilities."""
    import mlflow

    from src import final_eval
    from src.data.dataset import load_splits

    configure(cfg)
    client = mlflow.MlflowClient()
    val_all = load_splits(cfg).set_index("rel_path")
    out = {}
    for _, _, stem in config_stems(cfg):
        run = find_run(client, cfg, stem)
        net, rcfg = final_eval.load_run_model(client, run), final_eval.run_config(client, run, cfg)
        val = final_eval.download_csv(client, run.info.run_id, "val_predictions.csv")
        gap = float(
            np.max(
                np.abs(
                    final_eval.predict(net, val_all.loc[val["rel_path"]].reset_index(), rcfg) - val["prob"]
                )
            )
        )
        if gap > cfg["final_eval"]["val_check_tolerance"]:
            raise RuntimeError(f"{stem}: re-predicted val differs by {gap:.2e}")
        out[stem] = (net, rcfg)
        log.info("%s loaded (val gap %.1e)", stem, gap)
    return out


def predict(net, df: pd.DataFrame, rcfg: dict) -> np.ndarray:
    from src import final_eval

    return final_eval.predict(net, df, rcfg)


def eval_sets(cfg: dict) -> dict:
    """{'holdout': df, 'target-dev': df} with path, y and patient_id; target-final is never returned."""
    from src.data.dataset import load_splits

    splits = load_splits(cfg)
    target = pd.read_csv(cfg["generalisation"]["target_split_file"])
    dev_paths = set(target.loc[target["target_split"] == "target-dev", "rel_path"])
    test = splits[splits["split"] == "test"]
    return {
        "holdout": splits[splits["split"] == "holdout"].sort_values("rel_path").reset_index(drop=True),
        "target-dev": test[test["rel_path"].isin(dev_paths)].sort_values("rel_path").reset_index(drop=True),
    }


def auc_diff_ci(
    y, groups, p_new, p_base, replicates: int, seed: int, level: float
) -> tuple[float, float, float]:
    """Paired patient-bootstrap CI of ROC-AUC(new) - ROC-AUC(base) on the same images."""
    point = roc_auc_score(y, p_new) - roc_auc_score(y, p_base)
    boot = []
    for idx in patient_bootstrap_indices(groups, replicates, seed):
        if len(np.unique(y[idx])) == 2:
            boot.append(roc_auc_score(y[idx], p_new[idx]) - roc_auc_score(y[idx], p_base[idx]))
    lo, hi = 100 * (1 - level) / 2, 100 * (1 + level) / 2
    return float(point), float(np.percentile(boot, lo)), float(np.percentile(boot, hi))


def decide(table: pd.DataFrame, min_holdout_auc: float) -> tuple[pd.DataFrame, str | None]:
    """Apply the ADR-0015 rule; returns (table with `replaces_base`, winner stem or None)."""
    t = table.copy()
    t["guard_ok"] = t["holdout_auc"] >= min_holdout_auc
    t["replaces_base"] = (t["variant"] != "base") & t["guard_ok"] & (t["dev_diff_ci_low"] > 0)
    kept = t[t["replaces_base"]]
    if kept.empty:
        return t, None
    best = kept["dev_auc"].max()
    order = {"aug": 0, "aug_reg": 1, "aug_reg_long": 2}  # ties keep the simpler configuration
    tied = (
        kept[kept["dev_auc"] == best]
        .assign(rank=lambda d: d["variant"].map(order).fillna(0))
        .sort_values("rank")
    )
    return t, str(tied["stem"].iloc[0])


def run_selection(cfg: dict, predictors: dict) -> tuple[pd.DataFrame, str | None, dict]:
    sets = eval_sets(cfg)
    b = cfg["final_eval"]["bootstrap"]
    probs = {
        (stem, s): predict(predictors[stem][0], df, predictors[stem][1])
        for stem in predictors
        for s, df in sets.items()
    }
    rows = []
    for model, variant, stem in config_stems(cfg):
        dev = sets["target-dev"]
        y, groups = dev["y"].to_numpy(), dev["patient_id"].to_numpy()
        row = {
            "model": model,
            "variant": variant,
            "stem": stem,
            "holdout_auc": roc_auc_score(sets["holdout"]["y"], probs[stem, "holdout"]),
            "dev_auc": roc_auc_score(y, probs[stem, "target-dev"]),
        }
        if variant == "base":
            row.update(dev_diff=0.0, dev_diff_ci_low=0.0, dev_diff_ci_high=0.0)
        else:
            d, lo, hi = auc_diff_ci(
                y,
                groups,
                probs[stem, "target-dev"],
                probs[model, "target-dev"],
                b["replicates"],
                b["seed"],
                b["level"],
            )
            row.update(dev_diff=d, dev_diff_ci_low=lo, dev_diff_ci_high=hi)
        rows.append(row)
    table, winner = decide(pd.DataFrame(rows), cfg["robust"]["min_holdout_auc"])
    name, variant = cfg["robust"].get("hypothesis", "H12"), cfg["robust"].get("hypothesis_variant", "aug")
    rows_h = table[table["variant"] == variant]
    verdict = {name: bool((rows_h["dev_diff"] > 0).all() and len(rows_h) == len(cfg["robust"]["models"]))}
    return table, winner, verdict


def render_report(table: pd.DataFrame, winner: str | None, verdict: dict, cfg: dict) -> str:
    mark = {True: "✓ holds", False: "✗ does not hold"}
    r = cfg["robust"]
    name, variant = r.get("hypothesis", "H12"), r.get("hypothesis_variant", "aug")
    no_winner = r.get("no_winner_text", "none: no configuration replaced its base (G4 CLAHE next)")
    winner_text = f"`{winner}`" if winner else no_winner
    title = r.get("title", "G3 (E2): robust-training sweep")
    lines = [
        f"# {title}, selection on target-dev (ADR-0015)",
        "",
        f"> {cfg['project']['disclaimer']} Seed {cfg['robust']['seed']}. "
        "Target-dev only (target-final not read). "
        f"Guard: hold-out ROC-AUC ≥ {cfg['robust']['min_holdout_auc']}. "
        "A configuration replaces `base` only if its "
        "target-dev ROC-AUC gain has a 95% paired patient-bootstrap CI above 0.",
        "",
        f"- **{name}** `{variant}` raises target-dev ROC-AUC over `base` for both models: "
        f"{mark[verdict[name]]}",
        f"- **Winner:** {winner_text}",
        "",
        "| model | config | hold-out ROC-AUC | target-dev ROC-AUC | gain vs base [95% CI] | replaces base |",
        "|---|---|---|---|---|---|",
    ]
    for _, r in table.iterrows():
        gain = (
            "—"
            if r["variant"] == "base"
            else (f"{r['dev_diff']:+.4f} [{r['dev_diff_ci_low']:+.4f}, {r['dev_diff_ci_high']:+.4f}]")
        )
        rep = "—" if r["variant"] == "base" else ("yes" if r["replaces_base"] else "no")
        lines.append(
            f"| {r['model']} | {r['variant']} | {r['holdout_auc']:.4f} | "
            f"{r['dev_auc']:.4f} | {gain} | {rep} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/generalisation.yaml")
    parser.add_argument("--stage", choices=["g3", "g4"], default="g3", help="g4: CLAHE (ADR-0015 addendum 2)")
    args = parser.parse_args()
    os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
    cfg = load_config(args.config)
    if args.stage == "g4":
        cfg["robust"].update(cfg["g4"])  # same rule, models and seed; G4 variants and hypothesis
    setup_logging(cfg["logging"]["level"])
    table, winner, verdict = run_selection(cfg, load_predictors(cfg))
    text = render_report(table, winner, verdict, cfg)
    out = Path(cfg["paths"]["artifact_dir"]) / "reports"
    out.mkdir(parents=True, exist_ok=True)
    stem = cfg["robust"].get("report_name", "robust_select")
    (out / f"{stem}.md").write_text(text)
    table.to_csv(out / f"{stem}.csv", index=False)
    with tracked_run(
        cfg,
        args.config,
        run_type="analysis",
        run_name=f"{args.stage}-select",
        experiment=cfg["generalisation"]["experiment"],
    ):
        import mlflow

        mlflow.set_tag("robust_winner" if args.stage == "g3" else "clahe_winner", winner or "none")
        metrics = {f"prediction.{k}": float(v) for k, v in verdict.items()}
        for _, r in table.iterrows():
            metrics.update(
                {
                    f"{r['stem']}.{c}": float(r[c])
                    for c in ("holdout_auc", "dev_auc", "dev_diff", "dev_diff_ci_low", "dev_diff_ci_high")
                }
            )
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(out / f"{stem}.md"))
        mlflow.log_artifact(str(out / f"{stem}.csv"))
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
