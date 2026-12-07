# ADR-0008: Custom CNN baseline and the resumable training loop

- **Status:** accepted
- **Date:** 2026-11-27
- **Step:** 2.1 (first official model)

## Context

- The graded comparison needs a from-scratch CNN as the baseline that pretrained models and fixes are
  measured against. A baseline must be simple and honest: its weaknesses must be visible.
- Colab disconnects; a run must survive that without losing epochs or splitting into two MLflow runs.
- Findings to respect: grayscale only (F6), imbalance 2.5:1 in train (F3, F8), shortcut risk (F5),
  test sets used once per final candidate (brief, Section 6).

## Decision

1. **Architecture** (`src/models/custom_cnn.py`, sizes in `configs/custom_cnn.yaml`): 4 blocks of
   (Conv 3×3 → BatchNorm → ReLU) × 2 then MaxPool, filters 32/64/128/256; GlobalAveragePooling →
   Dropout 0.3 → Dense 128 → Dropout 0.3 → Dense 1 sigmoid (float32 output for mixed precision). ~1.2 M params.
2. **Input:** 224×224, 1 channel, plain resize (`data.resize_mode: stretch`), scaled to [0, 1].
3. **Training:** binary cross-entropy, Adam lr 1e-3, batch 32, up to 30 epochs, early stopping on
   `val_loss` (patience 6), best epoch kept. **No class weights, augmentation or LR schedule**: these are
   the fixes of step 2.2, each to be measured against this baseline.
4. **Evaluation in 2.1:** best epoch on the **validation** split only, threshold 0.5 (tuned in 2.4).
   Metrics: recall, specificity, precision, F1, ROC-AUC, PR-AUC, confusion matrix, always-positive baseline,
   params, model size, training time, GPU peak memory. Validation predictions saved for 2.4 and error analysis.
5. **Resumable** (`src/train.py`): after every epoch, `last.keras`, `best.keras` and `state.json` (next
   epoch, MLflow run id, git commit, history, early-stopping counter) in
   `<artifact_dir>/checkpoints/<model>-seed<seed>-<config hash>` (Google Drive on Colab). Rerunning the
   command resumes in the same MLflow run; a different config gets a different folder; resuming with a
   different git commit is refused. State is written last, so a crash never leaves it ahead of the files.
6. **Model logging:** `mlflow.keras.log_model` with a signature (tested on DagsHub: logs and reloads);
   fallback: `best.keras` as a file artifact.
7. Refuses to train without a GPU, except `--smoke` (tiny data, 1 epoch) used by CI and laptop checks.

## Alternatives considered

- **Keras `EarlyStopping` + `ModelCheckpoint` callbacks:** their counters reset when a run resumes;
  one custom callback keeps patience across disconnections.
- **`mlflow.keras.autolog`:** less explicit and logs things we do not control.
- **Class weights in the baseline:** would hide the imbalance problem the fix step must demonstrate.
- **Larger/deeper network or 3-channel input:** more parameters for no stated reason; grayscale avoids F6.

## Consequences

- One command trains, checkpoints, resumes, evaluates and logs; CI covers it on a tiny fixture.
- Numbers from this run are validation numbers at a default threshold, not test results.

## Addendum (2026-11-27): code style for the next models

After comparing with the course (Chapter 4 CNN, pages 18–35 and 54–56), the project owner chose the
course style for all **new** model code: `tf.keras.Sequential` + `model.add(...)` for from-scratch models,
and the course's functional pattern for transfer learning (`include_top=False`, frozen layers,
`X = model.output`, `Model(inputs=..., outputs=...)`). The design choices above are kept.
`src/models/custom_cnn.py` stays as it is (functional API): the official baseline was trained with it,
and rewriting it would require a new official run. The network is the same either way (1,207,585 params).
