"""Config-driven, resumable, tracked training (step 2.1, ADR-0008).

Usage (Colab, GPU):
    python -m src.train --config configs/custom_cnn.yaml [--set seed=7]
Code check only (any machine, tiny data, 1 epoch, results meaningless):
    python -m src.train --config configs/custom_cnn.yaml --smoke

Resumable: after every epoch, <artifact_dir>/checkpoints/<run_key>/ holds last.keras, best.keras and
state.json (next epoch, MLflow run id, git commit, history). Running the same command again continues
from the next epoch inside the SAME MLflow run. run_key = model name + seed + hash of the full config,
so a different config never resumes someone else's checkpoint.

Transfer models (step 2.3, ADR-0010) train in TWO stages inside the same run: `fe` (feature extraction,
base frozen, training.epochs) then `ft` (fine-tuning from the best fe epoch, training.fine_tune). Each stage
keeps its own best checkpoint (best_fe.keras, best_ft.keras); `choose_stage` applies the pre-registered rule
and the chosen one becomes best.keras. state.json records the stage, so a resume continues the right stage.

Evaluation here uses the VALIDATION split only. Hold-out and test are used once per final candidate (2.4).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import shutil
import sys
import time
from pathlib import Path

import yaml

from src.config import load_config
from src.data.dataset import load_splits, make_dataset
from src.evaluate import binary_report
from src.tracking import _git, tracked_run
from src.utils.logging_setup import setup_logging
from src.utils.seed import set_seed

log = logging.getLogger(__name__)

SMOKE_OVERRIDES = ["training.epochs=1"]  # user --set values come after, so they win
SMOKE_FINE_TUNE_OVERRIDES = ["training.fine_tune.epochs=1"]  # only for two-stage (transfer) configs
SMOKE_MAX_IMAGES = {"train": 64, "val": 32}
RULE_TOLERANCE = 0.01  # ADR-0010: recall / specificity may drop at most 1 point when fine-tuning is kept


def config_hash(cfg: dict) -> str:
    """Fingerprint of everything that defines the run (machine-specific paths excluded)."""
    stable = {k: v for k, v in cfg.items() if k not in ("paths", "tracking")}
    return hashlib.md5(yaml.safe_dump(stable, sort_keys=True).encode()).hexdigest()[:8]


def finished_in_mlflow(cfg: dict, run_key: str, experiment: str) -> str | None:
    """Run id of a FINISHED, not superseded run with this run_key in MLflow, if there is one.

    Second guard next to state.json (F37): the G3 sweep was trained twice because the second Colab session did
    not find the first sweep's checkpoint folder. MLflow is the shared record, so it is checked too.
    """
    import mlflow

    from src.tracking import configure

    configure(cfg)
    runs = mlflow.search_runs(
        experiment_names=[experiment],
        filter_string=f"attributes.run_name = '{run_key}' and attributes.status = 'FINISHED'",
        output_format="list",
    )
    runs = [r for r in runs if r.data.tags.get("superseded") != "true"]
    return runs[0].info.run_id if runs else None


def build_model(cfg: dict):
    from src.models.custom_cnn import build_custom_cnn, compile_model
    from src.models.transfer import build_transfer

    builders = {"custom_cnn": build_custom_cnn, "mobilenetv2": build_transfer, "densenet121": build_transfer}
    name = cfg["model"]["name"]
    if name not in builders:
        raise ValueError(f"unknown model.name {name!r}; known: {sorted(builders)}")
    return compile_model(builders[name](cfg), cfg)


def start_fine_tuning(model, cfg: dict):
    """Stage ft: unfreeze from model.unfreeze_from (BatchNorm stays frozen), recompile with the tiny lr."""
    from src.models.custom_cnn import compile_model
    from src.models.transfer import unfreeze_from

    unfreeze_from(model, cfg["model"]["unfreeze_from"])
    ft_cfg = copy.deepcopy(cfg)
    ft_cfg["training"]["learning_rate"] = cfg["training"]["fine_tune"]["learning_rate"]
    return compile_model(model, ft_cfg)  # recompiling is required for new trainable flags to count


def choose_stage(fe: dict, ft: dict) -> str:
    """ADR-0010 pre-registered rule: keep fine-tuning only if it lowers val loss without costing recall
    or specificity more than RULE_TOLERANCE. Each dict holds val_loss, recall, specificity of its best epoch.
    """
    eps = 1e-9  # 0.99 - 0.01 must count as 0.98, whatever the float rounding
    keep = (
        ft["val_loss"] < fe["val_loss"]
        and ft["recall"] >= fe["recall"] - RULE_TOLERANCE - eps
        and ft["specificity"] >= fe["specificity"] - RULE_TOLERANCE - eps
    )
    return "ft" if keep else "fe"


def class_weights(y, mode: str) -> dict[int, float] | None:
    """'balanced': weight = n_samples / (2 * n_class), so both classes weigh the same in the loss (F3)."""
    if mode == "none":
        return None
    if mode != "balanced":
        raise ValueError(f"unknown training.class_weight {mode!r}")
    import numpy as np

    y = np.asarray(y).astype(int)
    counts = np.bincount(y, minlength=2)
    return {c: float(len(y) / (2 * counts[c])) for c in (0, 1)}


def stability_metrics(history: list[dict], bad_auc: float = 0.9) -> dict[str, float]:
    """How stable the validation curve was (F16): spread of val AUC/loss and number of 'bad' epochs."""
    import numpy as np

    val_auc = np.array([h["val_auc"] for h in history if "val_auc" in h])
    val_loss = np.array([h["val_loss"] for h in history if "val_loss" in h])
    if len(val_auc) == 0:
        return {}
    return {
        "stability.val_auc_std": round(float(val_auc.std()), 4),
        "stability.val_loss_std": round(float(val_loss.std()), 4),
        "stability.bad_epochs": int((val_auc < bad_auc).sum()),
        "stability.val_auc_last": round(float(val_auc[-1]), 4),
        # ADR-0009 addendum 1 (F21): first-4 epochs where val gives ~one answer for everything
        "stability.early_dead": int((val_auc[:4] <= 0.55).sum()),
    }


def plot_history(history: list[dict], out: Path, ft_start: int | None = None) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    panels = (("loss", "Loss"), ("auc", "ROC-AUC"), ("recall", "Recall (PNEUMONIA)"))
    for ax, (key, title) in zip(axes, panels, strict=True):
        ax.plot(epochs, [h.get(key) for h in history], color="#2a78d6", lw=2, label="train")
        ax.plot(epochs, [h.get(f"val_{key}") for h in history], color="#eb6834", lw=2, label="val")
        if ft_start is not None:  # two-stage run: where fine-tuning starts
            ax.axvline(ft_start - 0.5, color="#888888", ls="--", lw=1, label="fine-tuning")
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.grid(color="#e4e3df")
        ax.legend(frameon=False)
    fig.tight_layout()
    path = out / "training_curves.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/custom_cnn.yaml")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--smoke", action="store_true", help="code check: tiny data, 1 epoch, CPU allowed")
    args = parser.parse_args()

    smoke = []
    if args.smoke:
        two_stage = "fine_tune" in load_config(args.config)["training"]
        smoke = SMOKE_OVERRIDES + (SMOKE_FINE_TUNE_OVERRIDES if two_stage else [])
    cfg = load_config(args.config, smoke + args.set)
    setup_logging(cfg["logging"]["level"])
    fine_tune = cfg["training"].get("fine_tune")  # None = one stage (custom CNN)

    import keras
    import mlflow
    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    if not gpus and not args.smoke:
        log.error("No GPU found. The laptop never trains (brief, Section 4.1): run on Colab, or --smoke.")
        return 1
    if cfg["training"]["mixed_precision"]:
        keras.mixed_precision.set_global_policy("mixed_float16")

    seed = cfg["seed"]
    set_seed(seed, deterministic_ops=cfg["training"]["deterministic_ops"])

    splits = load_splits(cfg)
    train_df = splits[splits["split"] == "train"]
    val_df = splits[splits["split"] == "val"]
    if args.smoke:
        train_df = train_df.sample(min(len(train_df), SMOKE_MAX_IMAGES["train"]), random_state=seed)
        val_df = val_df.sample(min(len(val_df), SMOKE_MAX_IMAGES["val"]), random_state=seed)
    log.info(
        "train: %d images (positive share %.3f) | val: %d images",
        len(train_df),
        train_df["y"].mean(),
        len(val_df),
    )

    # ---------------------------------------------------------------- resume or start
    config_stem = Path(args.config).stem  # e.g. custom_cnn, lr_plateau: readable run names in MLflow
    run_key = f"{cfg['model']['name']}-{config_stem}-seed{seed}-{config_hash(cfg)}" + (
        "-smoke" if args.smoke else ""
    )
    ckpt_dir = Path(cfg["paths"]["artifact_dir"]) / "checkpoints" / run_key
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    state_file = ckpt_dir / "state.json"
    commit = _git("rev-parse", "HEAD") or "unknown"
    state = json.loads(state_file.read_text()) if state_file.is_file() else None
    # "Finished" is checked FIRST: a finished run needs no resume, so a newer commit does not matter.
    if state and state.get("finished"):
        log.info("Run %s already finished (MLflow run %s): nothing to do.", run_key, state["run_id"])
        return 0
    experiment = "smoke-tests" if args.smoke else cfg["tracking"]["experiment"]
    if state is None and (done := finished_in_mlflow(cfg, run_key, experiment)):
        log.info("Run %s already finished in MLflow (run %s): nothing to do.", run_key, done)
        return 0
    if state and state["git_commit"] != commit:
        log.error(
            "Checkpoint %s was made with commit %s, current code is %s: refusing to mix code versions. "
            "Rename/delete that folder or check out the original commit.",
            ckpt_dir,
            state["git_commit"][:7],
            commit[:7],
        )
        return 1

    if state:
        model = keras.models.load_model(ckpt_dir / "last.keras")
        log.info("RESUMING %s at epoch %d (MLflow run %s)", run_key, state["next_epoch"], state["run_id"])
    else:
        model = build_model(cfg)
        state = {
            "run_key": run_key,
            "git_commit": commit,
            "next_epoch": 0,
            "run_id": None,
            "history": [],
            "train_seconds": 0.0,
            "best": None,  # best epoch of the CURRENT stage
            "wait": 0,
            "finished": False,
        }
        if fine_tune:
            state.update(stage="fe", ft_start=None, stage_best={})

    def best_file() -> Path:
        stage = state.get("stage")
        return ckpt_dir / (f"best_{stage}.keras" if stage else "best.keras")

    run_type = "smoke" if args.smoke else "official"
    monitor = cfg["training"]["monitor"]
    patience = cfg["training"]["early_stopping_patience"]

    with tracked_run(
        cfg, args.config, run_type=run_type, run_name=run_key, experiment=experiment, run_id=state["run_id"]
    ) as run:
        state["run_id"] = run.info.run_id
        mlflow.set_tags(
            {
                "run_key": run_key,
                "device": "GPU" if gpus else "CPU",
                "gpu.name": gpus[0].name if gpus else "none",
                "model.name": cfg["model"]["name"],
                "config_stem": config_stem,
            }
        )
        mlflow.log_metrics(
            {
                "params_total": model.count_params(),
                "data.train_images": len(train_df),
                "data.val_images": len(val_df),
            }
        )

        def log_trainable():
            from src.models.transfer import trainable_params

            suffix = f"_{state['stage']}" if state.get("stage") else ""
            mlflow.log_metric(f"params_trainable{suffix}", trainable_params(model))

        log_trainable()

        class EpochCheckpoint(keras.callbacks.Callback):
            """After each epoch: log metrics, save last/best, update state.json, early-stop."""

            def on_epoch_begin(self, epoch, logs=None):
                self.t0 = time.time()

            def on_epoch_end(self, epoch, logs=None):
                logs = {k: float(v) for k, v in (logs or {}).items()}
                logs["lr"] = float(keras.ops.convert_to_numpy(self.model.optimizer.learning_rate))
                state["train_seconds"] += time.time() - self.t0
                entry = {"epoch": epoch, **logs}
                if state.get("stage"):
                    entry["stage"] = state["stage"]
                state["history"].append(entry)
                mlflow.log_metrics(logs, step=epoch)
                value = logs[monitor]
                improved = state["best"] is None or value < state["best"]["value"]  # monitor = a loss
                if improved:
                    state["best"] = {"epoch": epoch, "value": value}
                    state["wait"] = 0
                    self.model.save(best_file())
                else:
                    state["wait"] += 1
                self.model.save(ckpt_dir / "last.keras")
                state["next_epoch"] = epoch + 1
                state_file.write_text(json.dumps(state, indent=1))  # written LAST: only after files are safe
                if state["wait"] >= patience:
                    log.info("Early stopping: no %s improvement for %d epochs", monitor, patience)
                    self.model.stop_training = True

        schedule = cfg["training"]["lr_schedule"]
        if schedule["type"] not in ("none", "plateau"):
            raise ValueError(f"unknown training.lr_schedule.type {schedule['type']!r}")

        def make_callbacks():
            """Fresh callbacks for each fit() call (each stage starts its own LR-plateau counter)."""
            callbacks = [EpochCheckpoint()]
            if schedule["type"] == "plateau":  # F16: smaller steps once val loss stops improving
                callbacks.append(
                    keras.callbacks.ReduceLROnPlateau(
                        monitor=monitor,
                        factor=schedule["factor"],
                        patience=schedule["patience"],
                        min_lr=schedule["min_lr"],
                        verbose=1,
                    )
                )
            return callbacks

        class_weight = class_weights(train_df["y"].to_numpy(), cfg["training"]["class_weight"])
        if class_weight:
            mlflow.log_params(
                {"class_weight.0": round(class_weight[0], 4), "class_weight.1": round(class_weight[1], 4)}
            )

        train_ds = make_dataset(train_df, cfg, training=True, seed=seed)
        val_ds = make_dataset(val_df, cfg, training=False, seed=seed)

        def fit_until(end_epoch: int) -> None:
            if state["wait"] < patience and state["next_epoch"] < end_epoch:
                model.fit(
                    train_ds,
                    validation_data=val_ds,
                    epochs=end_epoch,
                    initial_epoch=state["next_epoch"],
                    callbacks=make_callbacks(),
                    class_weight=class_weight,
                    verbose=2,
                )

        if state.get("stage") in (None, "fe"):  # custom CNN: the only stage; transfer: feature extraction
            fit_until(cfg["training"]["epochs"])
        if fine_tune:
            if state["stage"] == "fe":  # switch to fine-tuning, starting from the BEST fe epoch
                model = start_fine_tuning(keras.models.load_model(ckpt_dir / "best_fe.keras"), cfg)
                state["stage_best"]["fe"] = state["best"]
                state.update(stage="ft", ft_start=state["next_epoch"], best=None, wait=0)
                model.save(ckpt_dir / "last.keras")
                state_file.write_text(json.dumps(state, indent=1))
                log.info(
                    "FINE-TUNING from %s (BatchNorm frozen), lr %g, from epoch %d",
                    cfg["model"]["unfreeze_from"],
                    fine_tune["learning_rate"],
                    state["ft_start"],
                )
                log_trainable()
            fit_until(state["ft_start"] + fine_tune["epochs"])
            state["stage_best"]["ft"] = state["best"]
        mlflow.log_metrics(stability_metrics(state["history"]))

        # ---------------------------------------------------------------- evaluate the BEST epoch on VAL
        y_val = val_df["y"].to_numpy()
        threshold = cfg["evaluation"]["threshold"]
        if fine_tune:  # evaluate both stages, apply the pre-registered rule (ADR-0010)
            results = {}
            for stage in ("fe", "ft"):
                stage_model = keras.models.load_model(ckpt_dir / f"best_{stage}.keras")
                stage_prob = stage_model.predict(val_ds, verbose=0).ravel()
                stage_report = binary_report(y_val, stage_prob, threshold)
                stage_best = state["stage_best"][stage]
                mlflow.log_metrics(
                    {f"{stage}.val.{k}": v for k, v in stage_report.items() if isinstance(v, (int, float))}
                )
                mlflow.log_metrics(
                    {
                        f"{stage}.best_epoch": stage_best["epoch"],
                        f"{stage}.best_val_loss": stage_best["value"],
                    }
                )
                results[stage] = (stage_model, stage_prob, {**stage_report, "val_loss": stage_best["value"]})
            final_stage = choose_stage(results["fe"][2], results["ft"][2])
            mlflow.set_tag("final_stage", final_stage)
            log.info("ADR-0010 rule: final model = best %s epoch", final_stage)
            shutil.copyfile(ckpt_dir / f"best_{final_stage}.keras", ckpt_dir / "best.keras")
            best, prob, report = results[final_stage]
            report.pop("val_loss")
            best_epoch = state["stage_best"][final_stage]["epoch"]
        else:
            best = keras.models.load_model(ckpt_dir / "best.keras")
            prob = best.predict(val_ds, verbose=0).ravel()
            report = binary_report(y_val, prob, threshold)
            best_epoch = state["best"]["epoch"]
        mlflow.log_metrics({f"val.{k}": v for k, v in report.items() if isinstance(v, (int, float))})
        mlflow.log_metrics(
            {
                "best_epoch": best_epoch,
                "epochs_run": len(state["history"]),
                "train_seconds": round(state["train_seconds"], 1),
                "model_size_mb": round((ckpt_dir / "best.keras").stat().st_size / 1e6, 2),
            }
        )
        if gpus:
            peak = tf.config.experimental.get_memory_info("GPU:0")["peak"]
            mlflow.log_metric("gpu_peak_memory_mb", round(peak / 1e6, 1))

        out = Path(cfg["paths"]["artifact_dir"]) / "runs" / run_key
        out.mkdir(parents=True, exist_ok=True)
        preds = val_df[["rel_path", "patient_id", "label", "y"]].assign(prob=prob)
        preds.to_csv(out / "val_predictions.csv", index=False)  # for threshold tuning (2.4), error analysis
        (out / "val_report.json").write_text(json.dumps(report, indent=2))
        for path in (
            plot_history(state["history"], out, ft_start=state.get("ft_start")),
            out / "val_predictions.csv",
            out / "val_report.json",
        ):
            mlflow.log_artifact(str(path))
        try:
            from mlflow.models import infer_signature

            sample = next(iter(val_ds))[0][:2].numpy()  # records the expected input/output shapes
            signature = infer_signature(sample, best.predict(sample, verbose=0))
            mlflow.keras.log_model(best, name="model", signature=signature)
        except Exception as err:  # noqa: BLE001 - fall back to the plain file
            log.warning("log_model failed (%s): logging best.keras as a file instead", type(err).__name__)
            mlflow.log_artifact(str(ckpt_dir / "best.keras"), artifact_path="model_file")

        state["finished"] = True
        state_file.write_text(json.dumps(state, indent=1))

    stage_note = f" (stage {final_stage})" if fine_tune else ""
    print(
        f"\n=== {run_key}  ({run_type}, best epoch {best_epoch}{stage_note}, "
        f"{len(state['history'])} epochs, {state['train_seconds']:.0f} s)"
    )
    print(
        f"VALIDATION (threshold {report['threshold']:.2f}): "
        + ", ".join(
            f"{k}={report[k]}"
            for k in (
                "recall",
                "specificity",
                "precision",
                "f1",
                "roc_auc",
                "pr_auc",
                "accuracy",
                "always_positive_accuracy",
            )
        )
    )
    print(f"confusion: TP={report['tp']} FN={report['fn']} TN={report['tn']} FP={report['fp']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
