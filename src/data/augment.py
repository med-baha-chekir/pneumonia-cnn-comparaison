"""Data augmentation for chest X-rays, written in the course style (Chapter 4, p.18): a `tf.keras.Sequential`
of random layers, plus appearance changes (ADR-0015 E2: brightness, gamma, blur, noise, JPEG re-encoding).

Applied to the TRAIN split only (src/data/dataset.py, training=True), never to validation, hold-out or test.
NO horizontal/vertical flips: a flipped chest X-ray is anatomically impossible (heart on the left),
so it would teach the model something false.

History (F35): the step 2.2 version of this file was never called by the training code, so the 2.2
"augment" run trained WITHOUT augmentation. It is now wired in `make_dataset`.
New keys are read with defaults of 0 (= off), so configs without them behave exactly as before.
"""

from __future__ import annotations


def build_augmentation(cfg: dict, seed: int):
    """Sequential of the geometric/contrast random layers that are switched on, or None if disabled."""
    aug = cfg["data"]["augmentation"]
    if not aug["enabled"]:
        return None

    import tensorflow as tf

    model = tf.keras.Sequential(name="augmentation")
    if aug.get("rotation_deg", 0):
        model.add(
            tf.keras.layers.RandomRotation(aug["rotation_deg"] / 360.0, fill_mode="constant", seed=seed)
        )
    if aug.get("zoom", 0):
        model.add(tf.keras.layers.RandomZoom(aug["zoom"], fill_mode="constant", seed=seed + 1))
    if aug.get("translate", 0):
        model.add(
            tf.keras.layers.RandomTranslation(
                aug["translate"], aug["translate"], fill_mode="constant", seed=seed + 2
            )
        )
    if aug.get("contrast", 0):
        model.add(tf.keras.layers.RandomContrast(aug["contrast"], seed=seed + 3))
    return model if model.layers else None


def gaussian_kernel(sigma: float, channels: int, size: int = 5):
    """Depthwise Gaussian blur kernel of shape (size, size, channels, 1)."""
    import tensorflow as tf

    ax = tf.range(size, dtype=tf.float32) - (size - 1) / 2.0
    g = tf.exp(-(ax**2) / (2.0 * sigma**2))
    k = tf.tensordot(g, g, axes=0)
    k = k / tf.reduce_sum(k)
    return tf.tile(k[:, :, None, None], [1, 1, channels, 1])


def augment_batch(images, layers, aug: dict, channels: int):
    """Random augmentation of a batch of [0, 1] images (N, H, W, C); output clipped to [0, 1]."""
    import tensorflow as tf

    x = layers(images, training=True) if layers is not None else images
    n = tf.shape(x)[0]
    shape = tf.stack([n, 1, 1, 1])
    if aug.get("brightness", 0):
        x = x + tf.random.uniform(shape, -aug["brightness"], aug["brightness"])
    if aug.get("gamma", 0):
        gamma = tf.random.uniform(shape, 1.0 - aug["gamma"], 1.0 + aug["gamma"])
        x = tf.pow(tf.clip_by_value(x, 0.0, 1.0), gamma)
    if aug.get("blur_prob", 0):
        blurred = tf.nn.depthwise_conv2d(
            x, gaussian_kernel(aug["blur_sigma"], channels), strides=[1, 1, 1, 1], padding="SAME"
        )
        x = tf.where(tf.random.uniform(shape) < aug["blur_prob"], blurred, x)
    if aug.get("noise_std", 0):
        x = x + tf.random.normal(tf.shape(x)) * tf.random.uniform(shape, 0.0, aug["noise_std"])
    return tf.clip_by_value(x, 0.0, 1.0)


def jpeg_reencode(image, aug: dict, seed: int):
    """Re-encode ONE uint8 image (H, W, C) at a random JPEG quality in aug['jpeg_quality'] = [low, high]."""
    import tensorflow as tf

    low, high = aug["jpeg_quality"]
    return tf.image.random_jpeg_quality(image, low, high, seed=seed)
