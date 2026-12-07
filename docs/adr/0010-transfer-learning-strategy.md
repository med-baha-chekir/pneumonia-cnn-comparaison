# ADR-0010: Transfer learning models, two-stage strategy and PRE-REGISTERED rule

- **Status:** accepted, written **before** any transfer-learning run (2026-11-28)
- **Step:** 2.3 (transfer learning)

## Context

The brief asks for two ImageNet-pretrained models ("MobileNetV2 or ResNet50", then "DenseNet121 or
EfficientNetB0"), each trained by feature extraction and then fine-tuning, with channel replication
tested. Code follows the course (Chapter 4, p.54–56): `NomCNN(weights=..., include_top=False, ...)`,
`for layer in model.layers[:X]: layer.trainable = False`, `X = model.output`, `Dense(...)(X)`,
`Model(inputs=..., outputs=...)`.

Two lessons from step 2.2 shape the design: BatchNorm statistics that move during training make the
validation curves collapse (F21, F22), and every decision rule is written before the runs (ADR-0009).

## Decision

### Models

| Group | Choice | Why (vs the alternative) |
|---|---|---|
| 1 | **MobileNetV2** (not ResNet50) | 3.5 M params (~14 MB) vs 25.6 M (~98 MB of weights alone, close to R7 ≤ 100 MB); fast on CPU (R5/R6). |
| 2 | **DenseNet121** (not EfficientNetB0) | Backbone of CheXNet (chest X-ray pneumonia literature); dense connections contrast with MobileNetV2's inverted residuals, which makes the comparison richer. 8 M params (~33 MB). Slower on CPU: measured, not assumed. |

### Model graph (course style, functional)

`Input(224, 224, 1)` → `Concatenate` ×3 (gray → RGB, **inside** the model) → ImageNet scaling **inside**
the model (MobileNetV2: `Rescaling(2, offset=-1)` = [-1, 1]; DenseNet121: `Normalization` with the
ImageNet mean/std) → `NomCNN(weights="imagenet", include_top=False, input_tensor=x)` →
`GlobalAveragePooling2D` → `Dropout` → `Dense(128, relu)` → `Dropout` → `Dense(1, sigmoid)`.

- Gray → RGB and the scaling are layers of the model, so the API sends the same 1-channel [0, 1] images
  as training: no training/serving skew. Both are unit-tested against `keras.applications.*.preprocess_input`.
- The course's p.55 example puts `Dense` directly on `model.output`; with `include_top=False` that output is
  still a 7×7×C feature map, so a pooling layer is needed first (same `GlobalAveragePooling2D` as the custom CNN).
- `Dense(1, sigmoid)` instead of `Dense(2, softmax)`: mathematically equivalent for two classes; keeps the
  same loss and metrics code as the custom CNN (fair comparison).
- `input_tensor=` keeps every layer at one level of the model (simpler Grad-CAM in 2.5).

### Two stages in ONE tracked, resumable run

1. **Feature extraction (stage `fe`)**: every base layer frozen; head trained with lr 1e-3, up to 10 epochs.
2. **Fine-tuning (stage `ft`)**: starts from the best `fe` epoch; layers from `model.unfreeze_from` onward
   become trainable (MobileNetV2: `block_13_expand`, last 40 of 158 layers; DenseNet121: `conv5_block1_0_bn`,
   last 116 of 431 layers), **except BatchNorm layers, which stay frozen** (Keras then runs them in inference
   mode: F22); recompiled with lr 1e-5, up to 10 epochs.

- Both stages use the kept 2.2 fix (`ReduceLROnPlateau`) and the same early stopping on `val_loss`
  (counter reset at the start of stage `ft`). Batch 32, 224×224, seed 42, no augmentation, no class weights,
  mixed precision off (out-of-memory fallback only).
- Logged: `fe.val.*` and `ft.val.*` (best epoch of each stage), `final_stage`, `val.*` (the chosen stage),
  trainable parameters of each stage, time, GPU peak memory, model size.

### Pre-registered rule: is fine-tuning kept? (applied by code, `src/train.py: choose_stage`)

Fine-tuning is **kept** (final model = best `ft` epoch) if ALL hold, otherwise the final model is the best
`fe` epoch:

1. `ft` best val loss < `fe` best val loss;
2. `ft` recall ≥ `fe` recall − 0.01;
3. `ft` specificity ≥ `fe` specificity − 0.01.

Validation split only, threshold 0.5. One seed (42) here: indicative; step 2.4 repeats the same rule for each
of 3 seeds.

### Predictions written now (checked after the runs, reported whatever happens)

- **H1 (F21/F22):** with frozen BatchNorm, the dead start disappears: `early_dead` = 0 for both models.
- **H2:** fine-tuning with frozen BatchNorm does not destabilise training: no stage-`ft` epoch with
  val ROC-AUC < 0.9.

## Alternatives considered

- **ResNet50 / EfficientNetB0:** see the table above. EfficientNet in Keras also carries its own internal
  rescaling, an easy source of double-scaling bugs.
- **Two separate runs per model (one per stage):** clearer separation, but the model would have to travel
  between runs; one run with per-stage metrics shows the same before/after.
- **Unfreeze BatchNorm too:** the default of a naive loop, and exactly the F22 failure mode.
- **Freeze by layer number (course p.55: `model.layers[:57]`):** the loop is the same, but `X` is found from
  a layer **name** in the config, which a test checks exists; a bare number silently changes meaning if the
  preprocessing layers change.
- **`Lambda` layers for preprocessing:** not safely serialisable in Keras 3; built-in layers used instead.

## Consequences

- Tests build the models with `weights=None` (CI never downloads ImageNet weights). The real ImageNet
  weights are checked on Colab before training (launcher cell 12 runs the weight-loading test).
- `configs/mobilenetv2.yaml` and `configs/densenet121.yaml` add their keys only there: `base.yaml` is not
  touched, so the config fingerprints of finished custom-CNN runs do not change.

## Outcome (added 2026-11-28 after the runs; the rule and predictions above are unchanged)

Official runs on Colab T4, commit `a80afd8`, seed 42, both `reproducible=True`. Numbers from MLflow
(`python -m src.compare_runs` and the per-stage metrics `fe.*` / `ft.*`). Validation split (714 images:
520 PNEUMONIA, 194 NORMAL), threshold 0.5, epochs counted from 0.

| Model | Stage | Best epoch | Val loss | Recall | Specificity | ROC-AUC | FN / FP | Trainable params |
|---|---|---|---|---|---|---|---|---|
| MobileNetV2 | fe | 8 | 0.0580 | 0.9808 | 0.9691 | 0.9975 | 10 / 6 | 164,097 |
| MobileNetV2 | **ft** | 13 | **0.0512** | 0.9865 | 0.9691 | 0.9983 | 7 / 6 | 1,827,457 |
| DenseNet121 | fe | 9 | 0.0858 | 0.9865 | 0.9175 | 0.9945 | 7 / 16 | 131,329 |
| DenseNet121 | **ft** | 18 | **0.0515** | 0.9885 | 0.9588 | 0.9980 | 6 / 8 | 2,261,249 |

- **Rule:** all three conditions hold for both models, so the code set `final_stage = ft` for both.
  MobileNetV2: loss 0.0580 → 0.0512, recall +0.0057, specificity unchanged. DenseNet121: loss 0.0858 →
  0.0515, recall +0.0020, specificity +0.0413.
- **H1 confirmed:** `early_dead` = 0 for both models (the custom-CNN runs of step 2.2 had 0–4).
- **H2 confirmed:** the lowest stage-`ft` val ROC-AUC is 0.9932 (MobileNetV2, epoch 12) and 0.9955
  (DenseNet121, epoch 10); `bad_epochs` = 0 over both whole runs.
- What this does and does not show: findings F23–F25. One seed: indicative; step 2.4 repeats the rule for
  3 seeds and measures the hold-out and official test sets.
