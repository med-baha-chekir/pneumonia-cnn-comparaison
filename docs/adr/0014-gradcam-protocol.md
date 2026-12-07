# ADR-0014: Grad-CAM error analysis (step 2.5), PRE-REGISTERED predictions

- **Status:** accepted, written **before** any Grad-CAM map of a real image exists (2026-12-01)
- **Step:** 2.5 (Grad-CAM and error analysis)

## Context

On the official test set, 40–58% of NORMAL images are called PNEUMONIA (F28). The encoding and size explain only
a few points (F32), so the cause is in the image content or in the labels. Grad-CAM shows **where** in an image
the evidence for "PNEUMONIA" comes from. Text markers and black borders exist on images of both classes (F7).

## Decision

- **Models:** seed 42 of each candidate (our declared primary seed: no choice of the "best-looking" seed), with
  its frozen threshold (ADR-0011). Each model first re-predicts its logged validation probabilities.
- **Layer:** the last 4-D, non-pooling layer before global average pooling (custom CNN: last convolution block
  activation; MobileNetV2: `out_relu`; DenseNet121: `relu`). Grad-CAM = ReLU(Σ_k mean-gradient_k × map_k),
  upsampled to 224×224, normalised to sum 1 per image.
- **Groups (official test):** false alarms (NORMAL with probability ≥ threshold), correctly rejected NORMAL,
  correctly detected PNEUMONIA; per model, by its own seed-42 prediction.
- **Heat measures** (share of the map's total heat): outer **border band** (outer 10% of each side), the four
  **corners** (squares of 20% of each side, where text markers usually are), the **centre** (central 50% × 50%).
- **Sanity checks (tests):** on a toy model trained on images whose evidence is at a known place, the heat must
  concentrate there; with scrambled weights the map must change.
- **Privacy:** overlays are patient images: they are written **only** to the local, git-ignored `artifacts/`
  folder (about 12 per group and model, fixed seed) to be looked at, never committed or logged to MLflow. Only
  numbers are committed.

## Predictions written now (reported whatever happens)

- **H9:** for at least 2 of the 3 models, false alarms have a **higher mean border share** than correctly
  rejected NORMAL images, with a 95% patient-bootstrap CI of the difference above 0.
- **H10:** over all official-test NORMAL images, `custom_cnn_v2` has a higher mean border share than each of the
  two transfer models.

## Consequences

- H9 holding points to borders/markers (a non-encoding shortcut); H9 failing with heat on the central lung area
  points to real content differences between the collections (or label problems), to be described from the
  overlays.
- The served-model decision (ADR-0013) uses these results.

## Outcome (added 2026-12-01 after the run; predictions unchanged)

Report: [`docs/results/gradcam.md`](../results/gradcam.md) (commit `e773ea5`, MLflow `pneumonia-eval`, run type
`analysis`). Each model first re-predicted its validation probabilities (gap ≤ 6.4e-6).

| Mean heat share (official test, seed 42) | custom_cnn_v2 | MobileNetV2 | DenseNet121 |
|---|---|---|---|
| border band, false alarms | 0.461 | 0.196 | 0.330 |
| border band, correct NORMAL | 0.498 | 0.310 | 0.402 |
| border band, correct PNEUMONIA | 0.289 | 0.116 | 0.261 |
| **false alarms − correct NORMAL** [95% CI] | −0.036 [−0.078, +0.004] | **−0.114** [−0.145, −0.088] | **−0.072** [−0.109, −0.036] |
| centre box, false alarms vs correct NORMAL | 0.281 vs 0.266 | **0.341 vs 0.237** | **0.226 vs 0.178** |
| border band, all test NORMAL | **0.475** | 0.258 | 0.372 |

A map spread evenly over the image gives border 0.354, corners 0.161, centre 0.250.

- **H9 does not hold, in the opposite direction:** false alarms have **less** heat in the border band than
  correctly rejected NORMAL images (MobileNetV2 −0.114, DenseNet121 −0.072, CIs below 0; custom CNN −0.036, CI
  includes 0). For the two transfer models the "PNEUMONIA" evidence on false alarms comes **more from the centre**
  of the image (MobileNetV2 0.341 vs 0.237).
- **H10 holds:** `custom_cnn_v2` puts the most heat on the border of test NORMAL images (0.475, above the uniform
  0.354; MobileNetV2 0.258, DenseNet121 0.372): the from-scratch CNN relies most on the image periphery, which fits
  its worst test result (F29).
- Seven local overlays were looked at (examples, not statistics; never committed). MobileNetV2: on two false alarms the heat sits **inside the lungs** (lower and middle fields, both sides), the same pattern as on a correctly detected PNEUMONIA image; on a correct NORMAL it is a single weak spot. `custom_cnn_v2`: on a false alarm the heat is on the **bottom edge of the image and the shoulder area**, hardly on the lungs. DenseNet121: on a false alarm the heat runs along the **lateral chest walls**, including the region of the "R" marker.
- **Reading (F33):** the transfer models' false alarms are not driven by borders or markers: they react to
  something in the lung area of the official-test NORMAL images, much as they do to real PNEUMONIA. Together with
  F32, the remaining explanations are a real difference in image content between the two collections
  (acquisition, processing, patients) or label problems in the official test folder. Grad-CAM cannot decide
  between them; it rules out the border/marker shortcut for the transfer models.
