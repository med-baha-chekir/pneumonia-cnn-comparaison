"""Fix random seeds so a run can be repeated (reproducibility).

Usage:
    from src.utils.seed import set_seed
    set_seed(cfg["seed"], deterministic_ops=cfg["training"]["deterministic_ops"])

What it fixes:
    Python `random`, NumPy and TensorFlow random generators (all three via Keras).
What it does NOT fix:
    GPU kernels can still differ slightly between runs (e.g. on Colab), unless
    deterministic_ops=True, which is slower. That is why models are compared as an
    average over several seeds, not on a single run (see ADR-0002).
"""

from __future__ import annotations

import logging
import os

log = logging.getLogger(__name__)


def set_seed(seed: int, deterministic_ops: bool = False) -> None:
    """Seed Python, NumPy and TensorFlow; optionally force deterministic TF ops."""
    os.environ["PYTHONHASHSEED"] = str(seed)  # affects subprocesses started from now on

    import keras  # imported here: TensorFlow is slow to import
    import tensorflow as tf

    keras.utils.set_random_seed(seed)  # seeds `random`, `numpy.random` and `tf.random` at once

    if deterministic_ops:
        tf.config.experimental.enable_op_determinism()

    log.info("Seed set to %d (deterministic_ops=%s)", seed, deterministic_ops)
