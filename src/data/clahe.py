"""CLAHE: per-image local contrast normalisation (ADR-0015 G4, addendum 2).

CLAHE (Contrast Limited Adaptive Histogram Equalization) cuts the image into tiles and equalises the contrast
inside each tile; the clip limit stops it from boosting noise too much. It is deterministic, so it runs once per
image before the tf.data cache, on every split and at prediction time (no training/serving skew).
"""

from __future__ import annotations

import numpy as np


def clahe_numpy(image: np.ndarray, clip_limit: float, tiles: tuple[int, int]) -> np.ndarray:
    """CLAHE on one grayscale uint8 image of shape (H, W, 1); returns the same shape and dtype."""
    import cv2

    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 1:
        raise ValueError(f"CLAHE expects a (H, W, 1) uint8 image, got {image.shape} {image.dtype}")
    op = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(int(tiles[1]), int(tiles[0])))
    return op.apply(np.ascontiguousarray(image[..., 0]))[..., None]


def clahe_tf(image, clahe_cfg: dict):
    """tf.data wrapper of `clahe_numpy` (runs on the CPU, keeps the static shape)."""
    import tensorflow as tf

    out = tf.numpy_function(
        lambda x: clahe_numpy(x, clahe_cfg["clip_limit"], tuple(clahe_cfg["tiles"])),
        [image],
        tf.uint8,
    )
    out.set_shape(image.shape)
    return out
