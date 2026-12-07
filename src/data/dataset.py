"""tf.data input pipeline from splits.csv (step 2.1).

    read file -> decode JPEG as 1 grayscale channel (F6) -> resize (stretch or pad, F5)
    -> [CLAHE if data.clahe, G4] -> cache as uint8 in memory -> shuffle (train only) -> batch -> scale to [0, 1] -> prefetch

The same code runs on Colab and on the laptop; only DATA_DIR differs (config).
Only the splits asked for are read: training code never asks for `holdout` or `test` (step 2.4 does, once).
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

TRAINING_SPLITS = ("train", "val")


def load_splits(cfg: dict) -> pd.DataFrame:
    """splits.csv with absolute image paths and a 0/1 label (1 = positive class)."""
    path = Path(cfg["paths"]["data_dir"]) / "splits.csv"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found: run src.data.inventory then src.data.split (README).")
    df = pd.read_csv(path)
    df = df[df["split"] != "excluded"].copy()
    df["path"] = [str(Path(cfg["paths"]["raw_dir"]) / p) for p in df["rel_path"]]
    df["y"] = (df["label"] == cfg["data"]["positive_class"]).astype("int32")
    return df


def make_dataset(df: pd.DataFrame, cfg: dict, training: bool, seed: int):
    """Batched tf.data.Dataset of (image float32 in [0,1], label float32)."""
    import tensorflow as tf

    height, width = cfg["data"]["image_size"]
    channels = cfg["data"]["channels"]
    mode = cfg["data"]["resize_mode"]
    if mode not in ("stretch", "pad"):
        raise ValueError(f"data.resize_mode must be 'stretch' or 'pad', got {mode!r}")
    clahe = cfg["data"].get("clahe")  # ADR-0015 addendum 2; absent = the old pipeline exactly
    if clahe:
        if channels != 1:
            raise ValueError("data.clahe needs data.channels = 1 (grayscale)")
        from src.data.clahe import clahe_tf

    def load(path, label):
        image = tf.io.decode_jpeg(tf.io.read_file(path), channels=channels)
        if mode == "stretch":
            image = tf.image.resize(image, (height, width))
        else:
            image = tf.image.resize_with_pad(image, height, width)
        image = tf.cast(tf.clip_by_value(tf.round(image), 0, 255), tf.uint8)  # small cache
        if clahe:  # G4: every split and every prediction, before the cache (computed once)
            image = clahe_tf(image, clahe)
        return image, label

    def scale(image, label):
        return tf.cast(image, tf.float32) / 255.0, label

    aug = cfg["data"].get("augmentation", {})
    augmenting = training and aug.get("enabled", False)  # train split only; never val/hold-out/test

    ds = tf.data.Dataset.from_tensor_slices((df["path"].to_numpy(), df["y"].to_numpy().astype("float32")))
    ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).cache()
    if training:
        buffer = min(cfg["training"]["shuffle_buffer"], len(df))
        ds = ds.shuffle(buffer, seed=seed, reshuffle_each_iteration=True)
    if augmenting and aug.get("jpeg_quality"):  # per image, on the cached uint8 copy (a new draw every epoch)
        from src.data.augment import jpeg_reencode

        ds = ds.map(
            lambda image, label: (jpeg_reencode(image, aug, seed), label), num_parallel_calls=tf.data.AUTOTUNE
        )
    ds = ds.batch(cfg["training"]["batch_size"]).map(scale, num_parallel_calls=tf.data.AUTOTUNE)
    if augmenting:  # F35: wired here (the step 2.2 augmentation was never applied)
        from src.data.augment import augment_batch, build_augmentation

        layers = build_augmentation(cfg, seed)
        ds = ds.map(
            lambda x, y: (augment_batch(x, layers, aug, channels), y), num_parallel_calls=tf.data.AUTOTUNE
        )
    return ds.prefetch(tf.data.AUTOTUNE)
