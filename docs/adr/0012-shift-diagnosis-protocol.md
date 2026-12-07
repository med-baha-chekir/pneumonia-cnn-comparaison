# ADR-0012: Diagnosing the test-set shift (F28), PRE-REGISTERED predictions

- **Status:** accepted, written **before** any metadata of the test images is analysed (2026-12-01)
- **Step:** after 2.4a, before the served-model decision (now ADR-0013) and Grad-CAM (2.5)

## Context

On the external official test set, specificity collapses (0.42 / 0.54 / 0.60) while it was 0.97–0.99 on the
hold-out (F28); every error that matters is a NORMAL image called PNEUMONIA. Step 1.4 found that file size
alone separates the classes in train with ROC-AUC 0.998 (F5), so a model may rely on compression or resolution
artefacts. This step looks for the cause **without training and without changing any model, threshold or
decision**: it only reads image files and the test predictions already logged in MLflow (`pneumonia-eval`).

## Decision: what is measured

Per image (all kept images of train, val, hold-out and official test; `data/splits.csv`): file size, width,
height, megapixels, aspect ratio, colour mode, estimated JPEG quality (from the file's quantisation tables),
mean and standard deviation of grey levels, and a 64-bit difference hash (dHash) for near-duplicates.

1. **Class separation by metadata** (ROC-AUC, orientation-free: max(AUC, 1 − AUC)) in train and in test.
2. **Domain shift by class**: how well each feature, and all features together (logistic regression,
   patient-grouped 5-fold cross-validated ROC-AUC), tell a **train** image from a **test** image, separately
   for NORMAL and for PNEUMONIA.
3. **Errors vs metadata**: a test NORMAL image is a **false alarm** if a majority (≥ 5) of the 9 evaluated runs
   (3 models × 3 seeds, frozen thresholds) call it PNEUMONIA; false alarms vs correctly rejected NORMAL images,
   per feature (medians, ROC-AUC).
4. **Near-duplicates**: pairs of images with dHash Hamming distance ≤ 4, from **different patients**; counted
   within and across splits.

No X-ray image is saved or logged: only numbers, tables and distribution plots.

## Predictions written now (reported whatever happens)

- **P1:** file size separates the classes much less in the official test set than in train (test AUC < 0.90;
  train 0.998 in F5).
- **P2:** the shift is mainly in NORMAL images: the combined train-vs-test domain AUC is higher for NORMAL than
  for PNEUMONIA.
- **P3:** among test NORMAL images, false alarms have smaller files (median) than correctly rejected ones
  (smaller files are PNEUMONIA-like in train).
- **P4:** near-duplicate pairs across splits involve < 1% of the kept images.

## Consequences

- If P1–P3 hold, the shortcut explanation gains support (not proof); Grad-CAM (2.5) and robustness tests (2.6)
  then target compression and size. If they fail, the shift is in image content or labelling, and that is
  reported.
- If P4 fails, the split is re-examined before anything else.
- The served-model decision (F29) moves to ADR-0013 and uses this evidence.

## Outcome (added 2026-12-01 after the analysis; predictions unchanged)

Report: [`docs/results/shift_diagnosis.md`](../results/shift_diagnosis.md) (commit `1e9ae99`, MLflow
`pneumonia-eval`, run type `analysis`); the distribution plot is an artifact of that MLflow run (`*.png` stays
out of Git by the image-safety rule).

| | train NORMAL | train PNEUMONIA | test NORMAL | test PNEUMONIA |
|---|---|---|---|---|
| JPEG quality (median) | **95.5** | 74.8 | **74.8** | 74.8 |
| file size (median) | 545,849 B | 72,264 B | 173,513 B | 63,275 B |
| megapixels (median) | 2.17 | 0.91 | 2.34 | 0.79 |

| ROC-AUC | train | hold-out | official test |
|---|---|---|---|
| JPEG quality alone separates the classes | **0.999** | **1.000** | **0.549** |
| file size alone separates the classes | 0.997 | 0.999 | 0.929 |

- **P1 does not hold:** file size still separates the classes in test (AUC 0.929 < 0.997 but not < 0.90):
  PNEUMONIA files stay smaller. But **JPEG quality**, which separates the classes almost perfectly in train
  and hold-out (0.999 / 1.000), carries **no information** in test (0.549): every test image is saved at
  quality ≈ 74.8, the quality of the training PNEUMONIA images.
- **P2 holds:** train-vs-test domain AUC (all features) is **1.000 for NORMAL** and 0.638 for PNEUMONIA; JPEG
  quality alone gives 1.000 and file size 0.944 for NORMAL. The test NORMAL images are a different population
  in their encoding; the PNEUMONIA images are almost the same.
- **P3 holds:** 104 of 231 test NORMAL images are false alarms (≥ 5 of 9 runs). They have smaller files
  (median 133,475 vs 220,904 B; AUC 0.781), fewer megapixels (1.66 vs 2.77; 0.754) and wider frames (aspect
  1.455 vs 1.280; 0.700) than the correctly rejected ones: the PNEUMONIA-like ones in train terms.
- **P4: the pre-registered measure was invalid.** The 64-bit dHash put 78.98% of the images in cross-patient
  "near-duplicate" pairs: at 9×8 pixels every chest X-ray has the same layout. **Deviation, stated openly:** a
  stricter measure was validated on the real data before use (a recompressed, half-size copy keeps a 32×32
  grey correlation ≥ 0.9999; two images of the same patient only reach a median 0.81) and finds **0**
  cross-patient pairs ≥ 0.99. With that measure P4 holds: no near-duplicate leakage.
- **Reading (F30):** in the training data, "high-quality JPEG" means NORMAL almost perfectly; in the official
  test folder no image has that property, and the false alarms are the NORMAL images that also look like
  training PNEUMONIA in size and shape. This supports the shortcut explanation of F28 strongly, but it is
  **not proof**: the models see decoded 224×224 pixels, where compression traces are faint. The causal test is
  an intervention on hold-out images (step 2.6), pre-registered first.

## Addendum 1 (2026-12-01): causal test of the shortcut, PRE-REGISTERED before any run

**Why:** F30 is a correlation. To test the cause we **intervene**: change only the encoding or the size of
NORMAL images and measure whether the same frozen models (9 runs, thresholds `threshold.frozen` from ADR-0011)
change their answer. No training, no model or threshold change. Modified images exist only in a temporary folder,
deleted after the run; only numbers are logged.

| Condition | Images | Change (decode, then re-encode as JPEG) |
|---|---|---|
| `control` | hold-out NORMAL (180) | same size, **original** quantisation tables (≈ quality 95) |
| `A1_quality75` | hold-out NORMAL | same size, quality 75 (training-PNEUMONIA encoding) |
| `A2_smaller` | hold-out NORMAL | scaled ×0.65 per side (area ×0.42, PNEUMONIA-like size), original tables |
| `A3_both` | hold-out NORMAL | scaled ×0.65 **and** quality 75 |
| `B_control` | official-test NORMAL (231) | same size, original tables (≈ quality 75) |
| `B_quality95` | official-test NORMAL | same size, quality 95 (training-NORMAL encoding) |

**Measures**, per run and per model (mean over its 3 seeds): false-alarm rate (share of these NORMAL images with
probability ≥ the frozen threshold of that run) and mean probability. **Effects** are paired, image by image,
against the condition's control (`control` for A1–A3, `B_control` for B), with 95% patient-bootstrap CIs
(2,000 replicates, seed 2024).

**Predictions** (reported whatever happens):

- **H6:** under `A3_both`, the false-alarm rate rises by **≥ 10 points** over `control` for at least 2 of the
  3 models.
- **H7:** `custom_cnn_v2` has the largest A3 increase of the three models (consistent with F29).
- **H8:** under `B_quality95`, the false-alarm rate falls by **≥ 10 points** below `B_control` for at least 2 of
  the 3 models.

If H6 and H8 fail, the compression/size shortcut is **not** the main cause of F28, and that is reported. A1 and
A2 separate the two cues (compression vs size); they carry no prediction.

### Outcome of addendum 1 (2026-12-01; predictions unchanged)

Report: [`docs/results/shortcut_test.md`](../results/shortcut_test.md) (commit `a36332a`, MLflow `pneumonia-eval`,
run type `analysis`). Every model first re-predicted its logged validation probabilities (gap ≤ 8.2e-6).

| Condition (NORMAL images) | custom_cnn_v2 | MobileNetV2 | DenseNet121 |
|---|---|---|---|
| hold-out, re-saved (control) | 0.007 | 0.026 | 0.007 |
| hold-out, quality 75 **and** ×0.65 smaller (A3) | 0.019 | 0.046 | 0.020 |
| Δ A3 − control [95% CI] | +0.011 [+0.002, +0.024] | +0.020 [+0.002, +0.042] | +0.013 [+0.000, +0.033] |
| official test, re-saved (B control) | 0.580 | 0.460 | 0.404 |
| official test, re-saved at quality 95 (B) | 0.556 | 0.447 | 0.398 |
| Δ B − control [95% CI] | −0.025 [−0.037, −0.014] | −0.013 [−0.025, −0.003] | −0.006 [−0.013, +0.001] |

False-alarm rate = share of NORMAL images called PNEUMONIA (mean over 3 seeds, frozen thresholds).

- **H6, H7, H8 do not hold.** Making hold-out NORMAL images look like training PNEUMONIA in encoding and size
  raises the false-alarm rate by only **1–2 points** (predicted ≥ 10); re-encoding the official-test NORMAL images
  like training NORMAL lowers it by only **0.6–2.5 points** (predicted ≥ 10). MobileNetV2, not `custom_cnn_v2`,
  has the largest A3 increase.
- The effects are **real but small**: same direction everywhere (A3 > A2 > A1; B lowers), mean probability +0.02
  to +0.04 under A3, and most CIs exclude 0. Size (A2) matters a little more than compression (A1).
- **Conclusion:** JPEG quality and file size are **not** the main cause of the collapse on the official test set
  (false-alarm rates 0.40–0.58 there vs 0.007–0.026 on the hold-out). F30 measured a real difference in how the
  two collections were stored, but the models react to something else that differs between them: the image
  content (acquisition, processing, contrast, positioning, population) or the labels. The pre-registered
  shortcut explanation is rejected; that is the result (F32).
