# ADR-0011: Final evaluation protocol (threshold, CIs, hold-out and test once), PRE-REGISTERED

- **Status:** accepted, written **before** any hold-out or test prediction exists (2026-11-28)
- **Step:** 2.4a (multi-seed evaluation and thresholds). Calibration (R4) follows in 2.4b.

## Context

Three candidates are fixed: `custom_cnn_v2` (ADR-0009 addendum 2), `mobilenetv2` and `densenet121`
(ADR-0010), each trained with seeds 42, 43, 44 (official, `reproducible=True`). Until now only the
validation split was used, for every choice (epochs, configs, fine-tuning): its numbers are optimistic (F17).
The brief asks for a threshold chosen on validation to meet R1 and then frozen, patient-level bootstrap 95%
confidence intervals, and the test set used once per final candidate. Two untouched sets exist
(`data/splits.csv`): the patient-grouped **hold-out** (688 images, 383 patients) and the **official test**
(618 images, 426 patients, external: different class ratio, leaked patients removed by ADR-0004).

## Decision

### 1. Threshold, per run (frozen before any hold-out or test prediction)

From the run's own logged `val_predictions.csv`: the **highest** threshold `t` such that validation recall
at `prob ≥ t` is **≥ 0.98** (= the `k`-th largest validation probability among PNEUMONIA images, with
`k = ceil(0.98 × positives)`). The highest such threshold gives the best validation specificity at that
recall. 0.98 is 3 points above the R1 target (0.95): a margin for the validation-to-test gap. Each run keeps
its own threshold (the threshold is part of the model). It is logged on the training run
(`threshold.frozen`) before any prediction on hold-out.

### 2. Metrics and confidence intervals

- At the frozen threshold: recall (R1), specificity (R2), precision, F1, confusion matrix; and threshold-free
  ROC-AUC (R3) and PR-AUC.
- Per model: **mean over the 3 seeds** (R1 says "mean over 3+ seeds") ± std across seeds.
- **95% CI of the seed mean by cluster bootstrap:** 2,000 replicates, bootstrap seed 2024; each replicate
  draws **patients** with replacement (all images of a drawn patient come along), recomputes each run's
  metric on those images and averages over the 3 seeds; CI = 2.5th and 97.5th percentiles.
- **Paired differences** between models: the same replicate is used for all models, so the CI of the
  difference of seed means tells whether a gap is real (CI excluding 0) or not.

### 3. Order and "once": enforced by code (`src/final_eval.py`)

1. `--split holdout` first, `--split test` only after the hold-out evaluation of all candidates exists.
2. Each split is evaluated **once per run**: the training run gets the tag `eval.<split>.done`; a second
   evaluation of that split is refused. The test phase reuses the logged frozen thresholds and refuses if a
   recomputation from `val_predictions.csv` disagrees.
3. The code refuses unless each candidate has exactly the official runs for seeds 42, 43, 44.

### 4. Which model would be served: decided on hold-out, BEFORE the test is opened

Among candidates whose hold-out **recall CI lower bound ≥ 0.95** (R1 met with confidence), the one with the
highest hold-out **mean specificity**; tie (difference < 0.005) → the smaller model file. If no candidate
qualifies, the one with the highest recall lower bound, and the R1 gap is reported. The choice is logged on
the hold-out evaluation run (`selected_model`) before the test phase can run. The test set then **reports**
on all three candidates; it never changes the choice. (Phase 4 turns this choice into the registry alias.)

### 5. Predictions written now (checked after, reported whatever happens)

- **H4:** on hold-out, every candidate meets R1 and R2 with the frozen threshold (mean recall ≥ 0.95, mean
  specificity ≥ 0.70).
- **H5:** the official test set is harder than the hold-out: for every candidate, test ROC-AUC (seed mean) is
  lower than hold-out ROC-AUC. A large gap is itself a finding about distribution shift (brief, Section 5).

## Alternatives considered

- **Validation recall target 0.95 exactly:** best specificity, but a real risk of missing R1 on test; 0.97 is
  a middle ground. 0.98 chosen (recall first; R2 needs only ≥ 0.70).
- **One threshold per model (pooled over seeds):** the threshold is part of each trained model; per run keeps
  seeds independent and is what would be deployed.
- **Image-level bootstrap:** too narrow (images of one patient are alike: 618 test images, 426 patients).
- **Choose the served model on the test set:** makes its test score optimistic; the test only reports.
- **Evaluate on Colab:** possible, but this is inference only; the laptop CPU (same pinned TF/Keras, R9)
  evaluates models downloaded from MLflow (the sanctioned path), with no Colab session needed.

## Consequences

- Protocol constants live in `configs/final_eval.yaml` (extends base, adds keys only): `base.yaml` and the
  fingerprints of finished training runs are unchanged.
- Results go to a separate MLflow experiment `pneumonia-eval`, one run per split, with the per-image
  predictions, confusion matrices and a recap table generated from the logged metrics.
- Calibration (R4: ECE, temperature scaling fitted on validation, ECE measured on hold-out) is step 2.4b.

## Outcome (added 2026-12-01 after the two evaluations; the protocol above is unchanged)

Both phases ran once, from commit `10321e3`, on the laptop CPU, with the 9 models reloaded from MLflow
(each re-predicted its own validation probabilities within 8.2e-6 of the Colab values before any hold-out or
test image was read). Full reports: [`docs/results/final_eval_holdout.md`](../results/final_eval_holdout.md),
[`docs/results/final_eval_test.md`](../results/final_eval_test.md) (rendered from MLflow, experiment
`pneumonia-eval`).

| Model | Threshold (mean) | Set | Recall (R1 ≥ 0.95) | Specificity (R2 ≥ 0.70) | ROC-AUC (R3 ≥ 0.95) | Missed / false alarms per run |
|---|---|---|---|---|---|---|
| custom_cnn_v2 | 0.913 | hold-out | 0.977 [0.966, 0.986] | 0.993 [0.978, 1.000] | 0.998 | 9–14 / 1–2 |
| | | **test** | 0.996 [0.989, 1.000] | **0.421 [0.365, 0.478]** ✗ | **0.921 [0.900, 0.942]** ✗ | 1–3 / **120–144** |
| MobileNetV2 | 0.744 | hold-out | 0.986 [0.975, 0.995] | 0.974 [0.950, 0.993] | 0.999 | 6–8 / 4–5 |
| | | **test** | 0.997 [0.990, 1.000] | **0.540 [0.481, 0.603]** ✗ | 0.971 [0.959, 0.982] ✓ | 1–2 / **100–114** |
| DenseNet121 | 0.671 | hold-out | 0.973 [0.958, 0.986] | 0.993 [0.978, 1.000] | 0.998 | 11–16 / 1–2 |
| | | **test** | 0.995 [0.987, 1.000] | **0.596 [0.539, 0.657]** ✗ | 0.964 [0.948, 0.977] ✓ | 2 / **89–96** |

Mean over seeds 42/43/44 [95% patient-bootstrap CI of the seed mean, 2,000 replicates]. Hold-out: 688 images
(508 PNEUMONIA, 180 NORMAL), 383 patients. Official test: 618 images (387 / 231), 426 patients.

- **H4 confirmed:** on hold-out every candidate meets R1 and R2 (and R3).
- **Served model (§4):** all three qualify on R1 (recall CI low ≥ 0.95); `custom_cnn_v2` and `densenet121` tie on
  hold-out specificity (0.9926), so the smaller file wins: **`custom_cnn_v2`**. No paired difference on hold-out
  excludes 0.
- **H5 confirmed, far beyond the prediction:** test ROC-AUC is lower than hold-out for every model (0.998 →
  0.921, 0.999 → 0.971, 0.998 → 0.964). Recall stays ≥ 0.995, but **specificity collapses to 0.42–0.60: R2
  fails for all three models on the external test set**; R3 fails for `custom_cnn_v2`.
- **The model chosen on hold-out is the worst on test:** paired differences on test, `custom_cnn_v2` −
  MobileNetV2: specificity −0.118 [−0.178, −0.062], ROC-AUC −0.050 [−0.068, −0.034]; − DenseNet121: specificity
  −0.175 [−0.227, −0.121], ROC-AUC −0.043 [−0.060, −0.027]. A hold-out from the same source could not see this.
- As written in §4, the test does not change the choice here. Findings F27–F29; what to do with them is a new
  decision (new ADR), not an edit of this one.
