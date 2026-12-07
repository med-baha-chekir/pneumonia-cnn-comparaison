# ADR-0015: Better generalisation to the new collection: target-dev / target-final protocol, PRE-REGISTERED

- **Status:** accepted, written **before** the official test set is split and before any experiment (2026-12-02)
- **Step:** generalisation plan G1–G5 (after ADR-0013), before the course deliverables (G6)

## Context

On data from the same source every model scores ≈ 0.99; on the external official test collection specificity
falls to 0.42 / 0.54 / 0.60 while ROC-AUC stays 0.92 / 0.97 / 0.96 (F28): the transfer models still **rank** new
images well but are over-confident, so the threshold chosen on validation is far too permissive. Not leakage
(F31), not encoding or size (F32), not borders (F33). Never tried on the transfer models: augmentation, label
smoothing, a longer budget (DenseNet121 was still improving at its last epoch, F24). Our validation set is at its
ceiling (ROC-AUC ≥ 0.998) and cannot guide these choices; only images of the new collection can.

The official test set was already evaluated once (ADR-0011) and analysed (F28–F33); no choice will ever again be
made on the half called target-final.

## Decision

### G1. Target split (this step)

The official test images (`split == test` in `data/splits.csv`: 618 images, 426 patients, no patient with both
labels) are divided **by patient, stratified by class**, into two halves with `StratifiedGroupKFold(n_splits=2,
shuffle=True, random_state=2027)`: **target-dev** (fold 0) and **target-final** (fold 1). Written to
`data/target_split.csv` by a DVC stage (`target_split`); leakage tests: no patient in both halves, class shares
within ± 3 points, counts reconcile with `splits.csv`. Training code never reads either half.

- **target-dev:** allowed for choices (thresholds, configurations).
- **target-final:** used **once**, in G5, for the reported numbers.

### G2. E1, threshold recalibration (no training)

For each of the 9 existing runs, the **target-dev threshold** = the highest threshold with target-dev recall
≥ **0.97** (R1 0.95 + margin; same rule as ADR-0011 §1, other data).

### G3. E2, robust training sweep (Colab), seed 42

Models DenseNet121 and MobileNetV2, two stages as ADR-0010, one change set per configuration:

| Config | Change vs the existing run |
|---|---|
| `base` | none (the existing seed-42 run, reused) |
| `aug` | appearance augmentation on train only: brightness, contrast, gamma, Gaussian blur, Gaussian noise, JPEG re-encoding (quality 60–95), rotation ± 5°, zoom ± 10%, **no flips** |
| `aug_reg` | `aug` + label smoothing 0.1 + head dropout 0.5 |
| `aug_reg_long` | `aug_reg` + budget 15 + 15 epochs |

- **Selection metric:** target-dev ROC-AUC (threshold-free) of the seed-42 run. **Guard:** hold-out ROC-AUC
  ≥ 0.99 (in-distribution quality kept).
- A configuration **replaces `base`** of its model only if its target-dev ROC-AUC minus `base`'s has a 95%
  patient-bootstrap CI above 0 (paired, 2,000 replicates, seed 2024); ties keep the simpler configuration.
- The **winner** = the highest target-dev ROC-AUC among the kept configurations of both models; it is trained
  with seeds 43 and 44 as well. Its threshold: the E1 rule on target-dev.

### G4. E3, per-image contrast normalisation (CLAHE): only if no E2 configuration replaces `base`

Same selection rule as G3. Its exact settings get an addendum before it runs.

### G5. Final evaluation, once, on target-final

Reported, paired, with patient-bootstrap CIs (seed means where 3 seeds exist):

- **(A)** the served model as it is (DenseNet121 seed 42, validation threshold 0.7164, ADR-0013);
- **(B)** the same model with its target-dev threshold (E1);
- **(C)** the E2 (or E3) winner with its target-dev threshold, if one exists.

**The model served after G5 is fixed now, on target-dev:** (C) if an E2/E3 winner exists, otherwise (B).
target-final only reports; it never changes this choice. An ADR-0013 addendum records the result.

## Predictions written now (reported whatever happens)

- **H11:** on target-final, the E1 threshold raises the served model's specificity by **≥ 0.10** over the
  validation threshold, while its recall stays **≥ 0.95**.
- **H12:** `aug` raises the target-dev ROC-AUC over `base` for **both** models.

## Consequences

- Reported numbers on target-final are honest for choices made from now on; the report states that these images
  were part of the earlier test evaluation.
- target-final is half the size (about 115 NORMAL images): wider intervals (≈ ± 0.08 on specificity).
- New config keys live only in new YAML files: `base.yaml` and the fingerprints of finished runs do not change.

## Addendum 1 (2026-12-02): duplicate G3 runs. Written before any G3 result was read

Launcher cell 15 ran twice on Colab:
- **First sweep** (08:06–11:39 UTC): 5 runs finished. `mobilenetv2_aug_reg_long` (run `2d29d9c9`) was left
  `RUNNING`, most likely after a Colab disconnection.
- **Second sweep** (12:21–15:55 UTC): all 6 runs finished.

Only run statuses and durations were looked at before this rule was written. No metric was read.

**Rule:**
- The **second sweep counts** for G3: its 6 runs all come from one Colab session.
- The first sweep's runs are kept (not deleted). They are tagged `superseded=true`, with `superseded_by` set to
  the run that replaces them.
- The stuck run is set to `FAILED`.
- `src.robust_select` ignores runs tagged `superseded`.
- The two sweeps (same config, same seed) are then compared **only as a reproducibility check**, never to choose
  between them.

## Addendum 2 (2026-12-02): G4 (E3, CLAHE) settings. Written before any G4 code or run

G3 found no winner (F36), so G4 runs, as planned above.

**What changes.** A new config key `data.clahe` turns CLAHE (Contrast Limited Adaptive Histogram Equalization)
on:
- OpenCV `createCLAHE` with **clip limit 2.0** and **8 × 8 tiles**, the library's standard values, chosen
  without any tuning.
- It is applied to the grayscale `uint8` image **after the resize to 224 × 224 and before the cache**, in
  `make_dataset`. Every split (train, validation, hold-out, test) and every later prediction gets it, because
  predictions reload the run's own config. Training and serving therefore apply the same transformation: no
  training/serving skew.
- When the key is absent, the pipeline is exactly the old one. A test checks this.

**Dependency.** `opencv-python-headless==5.1.0.95` is pinned in `requirements.txt`. Colab installs the same pin,
so training and serving use the same OpenCV (R9). The launcher checks the version at run time.

**Runs.**
- `configs/robust/densenet121_clahe.yaml` and `configs/robust/mobilenetv2_clahe.yaml`: each is its base config
  plus CLAHE **only**. No augmentation: one change at a time.
- Seed 42, launcher cell 16.

**Rule.** The same as G3:
- Guard: hold-out ROC-AUC ≥ 0.99.
- A configuration replaces `base` only if its target-dev ROC-AUC gain has a 95% paired patient-bootstrap CI
  above 0 (2,000 replicates, seed 2024).
- Winner: the highest target-dev ROC-AUC among the kept configurations.
- G4 is the **last** experiment that uses target-dev for a choice. Each extra choice made on it makes it less
  "new", so no further variant is tried after this one, whatever the result.

**After G4.**
- **If a CLAHE configuration wins:** train it with seeds 43 and 44 and set its threshold with the E1 rule on
  target-dev. It becomes (C) in G5.
- **Otherwise:** G5 compares (A) and (B) only, and (B) is served.

**Prediction written now (reported whatever happens):**
- **H13:** CLAHE raises the target-dev ROC-AUC over `base` for **both** models.

## Addendum 3 (2026-12-03): G4 runs used OpenCV 4.14.0, kept. Written before any G4 target-dev result was read

**What happened.** The 2 G4 runs (`43064f16` DenseNet121, `c41f4864` MobileNetV2, commit `8b75027`) imported
**OpenCV 4.14.0**, not the pinned 5.1.0:
- Colab already has its own OpenCV (4.14.0). Our install added `opencv-python-headless` 5.1.0 next to it. Both
  packages contain the module `cv2`, and Python loaded Colab's.
- The environment check reads the installed-package list (5.1.0), not the module really imported. So the runs
  were tagged `pins_ok=True` and `reproducible=True`.
- Launcher cell 16 did detect the mismatch, but its check ran in a sub-process (`!python -c`) whose failure does
  not stop the cell, so training went on.

**Evidence that it does not change the experiment.** On the laptop, the exact G4 input pipeline (`make_dataset`,
evaluation mode, `densenet121_clahe.yaml`) was run on **all 5,371 images** (train, validation, hold-out, official
test) with OpenCV 5.1.0 and, in a separate environment, with OpenCV 4.14.0.94. The outputs are **byte-identical**:
0 images and 0 pixels differ (script `data/interim/clahe_versions.py`).

**Decision (the user's, before any target-dev number was read):**
- The 2 runs are **kept** for G4. They are tagged `env.opencv_imported=4.14.0` and `env.deviation` (pointing to
  this addendum). Their `reproducible` tag is left as logged. The deviation is reported as F38.
- **Pin changed to Colab's version, `opencv-python-headless==4.14.0.94`.** Colab is the version reference
  (ADR-0001), so only one OpenCV version exists on Colab. The laptop already gives identical CLAHE output with it.
- The environment check (and the run's `pins_ok` tag) also compares the version of the module **really
  imported**, for OpenCV.
- Launcher checks run in the notebook's own process and stop the cell when they fail.

## Addendum 4 (2026-12-03): exact G5 computation. Written before target-final is read

G3 and G4 found no winner (F36, F39), so G5 compares **(A)** and **(B)** only, and **(B) is served** (fixed
above).

**Data.** No training and no new prediction: the official-test probabilities already logged by the final
evaluation (MLflow `pneumonia-eval`, tag `split=test`), **target-final rows only** (307 images, 213 patients,
`data/target_split.csv`). The models are unchanged since that evaluation.

**Primary result: the served model, DenseNet121 seed 42 (run `ef43d696`).**
- **(A)** at its validation threshold **0.7164** (ADR-0013).
- **(B)** at its target-dev threshold **0.9620** (tag `threshold.target_dev`, frozen in G2).
- Recall, specificity, precision, F1, ROC-AUC and PR-AUC, with 95% patient-bootstrap CIs (2,000 replicates,
  seed 2024, the same drawn patients for (A) and (B)), and the paired difference (B) − (A).

**H11, verdict on point estimates:** specificity(B) − specificity(A) ≥ 0.10 **and** recall(B) ≥ 0.95. The CIs
are reported next to it.

**Secondary results, descriptive only:** all 3 models, seed mean over seeds 42–44, each at its validation
threshold and at its target-dev threshold, with the same bootstrap. They go into the report's comparison and
change no choice.

**Once only, enforced by code:**
- The script refuses to run if a finished `pneumonia-eval` run with tag `split=target-final` already exists.
- It tags the served training run `eval.target-final.done=true`.
- target-final is never used for any choice: the served model and threshold are fixed above, whatever the
  numbers are.
