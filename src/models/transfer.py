"""Transfer-learning models (step 2.3, ADR-0010), written like the course (Chapter 4, p.54–56).

    Input (H, W, 1) in [0, 1]
    -> Concatenate x3              gray -> RGB, INSIDE the model (the API sends 1-channel images)
    -> ImageNet scaling            what this base was trained with, INSIDE the model (no train/serve skew)
    -> NomCNN(weights="imagenet", include_top=False)   pretrained convolutional base
    -> GlobalAveragePooling2D -> Dropout -> Dense(dense_units, ReLU) -> Dropout
    -> Dense(1, sigmoid) = probability of PNEUMONIA

Two stages (train.py drives them):
    fe  feature extraction: the whole base is frozen, only the new head learns.
    ft  fine-tuning: layers from `model.unfreeze_from` onward learn too, with a tiny learning rate,
        EXCEPT BatchNorm layers: they stay frozen, so Keras runs them in inference mode (finding F22).
"""

from __future__ import annotations

# ImageNet statistics used by DenseNet ("torch" mode of keras.applications.imagenet_utils), RGB order.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def _base_class(name: str):
    from keras import applications

    bases = {"mobilenetv2": applications.MobileNetV2, "densenet121": applications.DenseNet121}
    if name not in bases:
        raise ValueError(f"unknown transfer model {name!r}; known: {sorted(bases)}")
    return bases[name]


def imagenet_scaling(name: str):
    """Layer mapping our [0, 1] RGB pixels to what the pretrained base expects."""
    from keras import layers

    if name == "mobilenetv2":  # preprocess_input "tf" mode: x / 127.5 - 1 on [0, 255]  ==  2x - 1 on [0, 1]
        return layers.Rescaling(2.0, offset=-1.0, name="imagenet_scale")
    if name == "densenet121":  # "torch" mode: (x / 255 - mean) / std
        variance = [s**2 for s in IMAGENET_STD]
        return layers.Normalization(mean=IMAGENET_MEAN, variance=variance, name="imagenet_scale")
    raise ValueError(f"no ImageNet scaling defined for {name!r}")


def build_transfer(cfg: dict):
    """Stage-1 model: pretrained base frozen, new head trainable."""
    import keras
    from keras import layers

    m = cfg["model"]
    height, width = cfg["data"]["image_size"]
    NomCNN = _base_class(m["name"])

    inputs = keras.Input((height, width, cfg["data"]["channels"]), name="xray")
    x = layers.Concatenate(name="gray_to_rgb")([inputs, inputs, inputs])  # 1 channel -> 3 channels
    x = imagenet_scaling(m["name"])(x)

    # course p.54: the architecture with all its convolutional layers, without its ImageNet classifier
    model = NomCNN(weights=m["weights"], include_top=False, input_tensor=x)
    # course p.54: freeze the first X layers. Stage 1: X = all of them (feature extraction).
    for layer in model.layers:
        layer.trainable = False

    # course p.55: add the classification layers on top of model.output
    X = model.output
    X = layers.GlobalAveragePooling2D(name="gap")(X)  # 7x7xC feature map -> C numbers (a vector)
    X = layers.Dropout(m["dropout"], name="head_drop1")(X)
    X = layers.Dense(m["dense_units"], activation="relu", name="head_dense")(X)
    X = layers.Dropout(m["dropout"], name="head_drop2")(X)
    prediction = layers.Dense(1, activation="sigmoid", dtype="float32", name="pneumonia_prob")(X)

    # course p.55: create the final model
    model_final = keras.Model(inputs=inputs, outputs=prediction, name=m["name"])
    return model_final


def unfreeze_from(model_final, first_trainable: str) -> int:
    """Stage 2 (fine-tuning): layers before `first_trainable` stay frozen, later ones learn, BatchNorm never.

    Same loop as the course (p.55: `for layer in model.layers[:X]`), with X found from a layer NAME.
    Returns X.
    """
    from keras import layers

    names = [layer.name for layer in model_final.layers]
    if first_trainable not in names:
        raise ValueError(f"model.unfreeze_from: no layer named {first_trainable!r} in {model_final.name}")
    X = names.index(first_trainable)
    for layer in model_final.layers[:X]:
        layer.trainable = False
    for layer in model_final.layers[X:]:
        # F22: a BatchNorm layer with trainable=False uses its ImageNet moving statistics, even in training
        layer.trainable = not isinstance(layer, layers.BatchNormalization)
    return X


def trainable_params(model) -> int:
    import numpy as np

    return int(sum(np.prod(w.shape) for w in model.trainable_weights))
