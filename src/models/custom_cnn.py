"""Custom CNN built from scratch (step 2.1, ADR-0008). Every size comes from the config.

    Input (H, W, 1)
    -> for each f in model.filters:  [Conv 3x3 (f) -> BatchNorm -> ReLU] x convs_per_block -> MaxPool 2x2
    -> GlobalAveragePooling -> Dropout -> Dense(dense_units, ReLU) -> Dropout
    -> Dense(1, sigmoid) = probability of PNEUMONIA

Why these pieces:
    Conv 3x3      learns local patterns (edges, textures, opacities); stacked, the receptive field grows.
    BatchNorm     keeps activations in a stable range: faster, steadier training.
    MaxPool       halves the resolution: cheaper, and more tolerant to small shifts.
    GlobalAvgPool one number per feature map instead of a huge Flatten: fewer parameters, less overfit.
    Dropout       randomly silences units during training: another guard against overfitting.
"""

from __future__ import annotations

# Keras' own BatchNormalization default, used by the official baseline (step 2.1). Configs that do not set
# model.bn_momentum keep it, so their fingerprint and finished runs stay unchanged (step 2.2, F21).
KERAS_DEFAULT_BN_MOMENTUM = 0.99


def build_custom_cnn(cfg: dict):
    import keras
    from keras import layers

    m = cfg["model"]
    bn_momentum = m.get("bn_momentum", KERAS_DEFAULT_BN_MOMENTUM)
    height, width = cfg["data"]["image_size"]
    inputs = keras.Input((height, width, cfg["data"]["channels"]), name="xray")
    x = inputs
    for block, filters in enumerate(m["filters"], start=1):
        for conv in range(1, m["convs_per_block"] + 1):
            x = layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"b{block}_conv{conv}")(x)
            x = layers.BatchNormalization(momentum=bn_momentum, name=f"b{block}_bn{conv}")(x)
            x = layers.ReLU(name=f"b{block}_relu{conv}")(x)
        x = layers.MaxPooling2D(name=f"b{block}_pool")(x)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(m["dropout"], name="drop1")(x)
    x = layers.Dense(m["dense_units"], activation="relu", name="dense")(x)
    x = layers.Dropout(m["dropout"], name="drop2")(x)
    # float32 output even under mixed precision, so the sigmoid/loss stay numerically safe
    outputs = layers.Dense(1, activation="sigmoid", dtype="float32", name="pneumonia_prob")(x)
    return keras.Model(inputs, outputs, name=m["name"])


def compile_model(model, cfg: dict):
    import keras

    optimizers = {"adam": keras.optimizers.Adam}
    name = cfg["training"]["optimizer"]
    if name not in optimizers:
        raise ValueError(f"unknown optimizer {name!r}")
    smoothing = cfg["training"].get("label_smoothing", 0.0)  # ADR-0015 E2; absent = exactly the old loss
    model.compile(
        optimizer=optimizers[name](cfg["training"]["learning_rate"]),
        loss=(
            keras.losses.BinaryCrossentropy(label_smoothing=smoothing) if smoothing else "binary_crossentropy"
        ),
        metrics=[
            keras.metrics.BinaryAccuracy(name="accuracy"),  # logged, never reported alone
            keras.metrics.AUC(name="auc"),
            keras.metrics.AUC(curve="PR", name="pr_auc"),
            keras.metrics.Recall(name="recall"),
            keras.metrics.Precision(name="precision"),
        ],
    )
    return model
