"""EXPLORATION RUN (step 1.4): a tiny CNN on a small subset, only to SEE the class imbalance.

    *** Exploration, not an official run. Never report these numbers as model performance. ***

What it does:
    1. Takes `exploration.subset_size` images from the official TRAIN folder (natural class ratio).
    2. Keeps `exploration.holdout_fraction` of them aside (image-level split: fine for a throwaway,
       NOT acceptable for official runs, which split by patient in step 1.5).
    3. Trains a tiny CNN for a few epochs, without any imbalance fix.
    4. Compares accuracy with the "always PNEUMONIA" baseline and prints the confusion matrix.

The official TEST folder is never read.

Usage (Colab, GPU):
    python -m src.explore --config configs/exploration.yaml
Code check only (any machine, 64 images, 1 epoch, results meaningless):
    python -m src.explore --config configs/exploration.yaml --smoke
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

from src.config import load_config
from src.tracking import tracked_run
from src.utils.logging_setup import setup_logging
from src.utils.seed import set_seed

log = logging.getLogger(__name__)
BANNER = "EXPLORATION, NOT AN OFFICIAL RUN"


def list_train_images(cfg: dict) -> tuple[list[str], np.ndarray]:
    """Paths and labels (1 = positive class) of the official TRAIN folder of the chosen raw copy."""
    root = Path(cfg["paths"]["raw_dir"]) / cfg["data"]["raw_copy"] / "train"
    positive = cfg["data"]["positive_class"]
    paths, labels = [], []
    for label in cfg["data"]["class_names"]:
        files = sorted(str(p) for p in (root / label).glob("*.jpeg"))
        if not files:
            raise SystemExit(f"No images in {root / label}: download the data first.")
        paths += files
        labels += [int(label == positive)] * len(files)
    return paths, np.array(labels)


def make_dataset(paths, labels, cfg: dict, shuffle: bool, seed: int):
    import tensorflow as tf

    height, width = cfg["data"]["image_size"]
    channels = cfg["data"]["channels"]  # 1: every image becomes grayscale (finding F6)

    def load(path, label):
        image = tf.io.decode_jpeg(tf.io.read_file(path), channels=channels)
        image = tf.image.resize(image, (height, width)) / 255.0
        return image, label

    ds = tf.data.Dataset.from_tensor_slices((paths, labels.astype("float32")))
    if shuffle:
        ds = ds.shuffle(len(paths), seed=seed)
    return ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(cfg["training"]["batch_size"]).prefetch(2)


def build_tiny_cnn(cfg: dict):
    import keras
    from keras import layers

    height, width = cfg["data"]["image_size"]
    model = keras.Sequential(
        [
            keras.Input((height, width, cfg["data"]["channels"])),
            layers.Conv2D(16, 3, activation="relu"),
            layers.MaxPooling2D(),
            layers.Conv2D(32, 3, activation="relu"),
            layers.MaxPooling2D(),
            layers.Conv2D(64, 3, activation="relu"),
            layers.GlobalAveragePooling2D(),
            layers.Dense(1, activation="sigmoid"),
        ],
        name=cfg["model"]["name"],
    )
    model.compile(
        optimizer=keras.optimizers.Adam(cfg["training"]["learning_rate"]),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def report(y_true: np.ndarray, prob: np.ndarray, threshold: float, class_names: list[str]) -> dict:
    """Confusion matrix and per-class recall, next to the 'always positive' baseline."""
    y_pred = (prob >= threshold).astype(int)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    neg, pos = class_names  # e.g. NORMAL, PNEUMONIA
    return {
        "holdout_images": int(len(y_true)),
        "accuracy": round((tp + tn) / len(y_true), 3),
        "always_positive_baseline_accuracy": round(float(y_true.mean()), 3),
        f"recall_{pos}": round(tp / max(tp + fn, 1), 3),
        f"recall_{neg}_specificity": round(tn / max(tn + fp, 1), 3),
        "confusion_matrix": {
            f"true_{neg}": {f"pred_{neg}": tn, f"pred_{pos}": fp},
            f"true_{pos}": {f"pred_{neg}": fn, f"pred_{pos}": tp},
        },
        "share_predicted_positive": round(float(y_pred.mean()), 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Exploration run (not an official run).")
    parser.add_argument("--config", default="configs/exploration.yaml")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="code check only: 64 images, 1 epoch, allowed on CPU; results meaningless",
    )
    args = parser.parse_args()

    overrides = list(args.set)
    if args.smoke:
        overrides += ["exploration.subset_size=64", "training.epochs=1"]
    cfg = load_config(args.config, overrides)
    setup_logging(cfg["logging"]["level"])
    log.warning("*** %s ***", BANNER)

    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    if not gpus and not args.smoke:
        log.error(
            "No GPU found. The laptop never trains (brief, Section 4.1). Run this on Colab, "
            "or use --smoke for a code check only."
        )
        return 1

    seed = cfg["seed"]
    set_seed(seed)
    rng = np.random.default_rng(seed)
    paths, labels = list_train_images(cfg)
    n = min(cfg["exploration"]["subset_size"], len(paths))
    idx = rng.choice(len(paths), size=n, replace=False)
    n_hold = max(int(n * cfg["exploration"]["holdout_fraction"]), 1)
    hold, fit = idx[:n_hold], idx[n_hold:]
    paths = np.array(paths)
    log.info(
        "Subset: %d images (%d fit, %d holdout), positive share %.2f, device: %s",
        n,
        len(fit),
        len(hold),
        labels[idx].mean(),
        "GPU" if gpus else "CPU (smoke)",
    )

    import keras
    import mlflow

    class EpochLogger(keras.callbacks.Callback):
        """Send loss/accuracy of every epoch to MLflow (explicit, no autolog magic)."""

        def on_epoch_end(self, epoch, logs=None):
            mlflow.log_metrics({f"train_{k}": float(v) for k, v in (logs or {}).items()}, step=epoch)

    run_type = "smoke" if args.smoke else "exploration"
    experiment = "smoke-tests" if args.smoke else "exploration"  # never mixed with official runs
    with tracked_run(
        cfg, args.config, run_type=run_type, run_name=cfg["model"]["name"], experiment=experiment
    ):
        mlflow.set_tags(
            {
                "label": BANNER,
                "device": "GPU" if gpus else "CPU",
                "gpu.name": gpus[0].name if gpus else "none",
            }
        )
        model = build_tiny_cnn(cfg)
        mlflow.log_metric("params_total", model.count_params())
        start = time.time()
        model.fit(
            make_dataset(paths[fit], labels[fit], cfg, shuffle=True, seed=seed),
            epochs=cfg["training"]["epochs"],
            verbose=2,
            callbacks=[EpochLogger()],
        )
        train_seconds = round(time.time() - start, 1)

        prob = model.predict(
            make_dataset(paths[hold], labels[hold], cfg, shuffle=False, seed=seed), verbose=0
        ).ravel()
        results = {
            "label": BANNER,
            "smoke": args.smoke,
            "seed": seed,
            "subset_size": n,
            "epochs": cfg["training"]["epochs"],
            "image_size": cfg["data"]["image_size"],
            "train_seconds": train_seconds,
            **report(labels[hold], prob, cfg["exploration"]["threshold"], cfg["data"]["class_names"]),
        }

        numeric = {
            k: v for k, v in results.items() if isinstance(v, (int, float)) and not isinstance(v, bool)
        }
        cm = results["confusion_matrix"]
        numeric.update({f"cm.{t}.{p}": v for t, row in cm.items() for p, v in row.items()})
        mlflow.log_metrics(numeric)

        out = Path(cfg["paths"]["artifact_dir"]) / "exploration"
        out.mkdir(parents=True, exist_ok=True)
        name = "smoke_results.json" if args.smoke else "exploration_results.json"
        (out / name).write_text(json.dumps(results, indent=2))
        mlflow.log_artifact(str(out / name))

    print(f"\n{'=' * 60}\n  {BANNER}\n{'=' * 60}")
    print(json.dumps(results, indent=2))
    log.info("Saved %s and logged it to MLflow (%s)", out / name, mlflow.get_tracking_uri())
    return 0


if __name__ == "__main__":
    sys.exit(main())
