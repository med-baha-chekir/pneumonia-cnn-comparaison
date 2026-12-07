# Shift diagnosis (ADR-0012)

> Educational project, not a medical device. No training, no model or threshold change, no image saved.

## Predictions (written before the analysis)

- **P1** file-size AUC in test 0.929 (train 0.997) < 0.9: ✗ does not hold
- **P2** domain AUC NORMAL 1.000 > PNEUMONIA 0.638: ✓ holds
- **P3** median file size of false alarms 133474 B < correctly rejected 220904 B: ✓ holds
- **P4** images in cross-split near-duplicate pairs 78.98% < 1%: ✗ does not hold (pre-registered dHash measure)
  - with the validated measure (32x32 correlation ≥ 0.99): 0.00%: ✓ holds

## Medians by split and class

| split | label | bytes | megapixels | aspect | jpeg_quality | mean_grey | std_grey | rgb_share | n |
|---|---|---|---|---|---|---|---|---|---|
| train | NORMAL | 545,848.5 | 2.168 | 1.225 | 95.526 | 122.05 | 61.157 | 0 | 974 |
| train | PNEUMONIA | 72,264 | 0.906 | 1.493 | 74.81 | 123.626 | 54.61 | 0.079 | 2377 |
| val | NORMAL | 536,956 | 2.114 | 1.226 | 95.526 | 123.287 | 61.45 | 0 | 194 |
| val | PNEUMONIA | 69,701.5 | 0.882 | 1.491 | 74.81 | 122.077 | 53.573 | 0.065 | 520 |
| holdout | NORMAL | 555,585 | 2.189 | 1.212 | 95.526 | 122.008 | 61.203 | 0 | 180 |
| holdout | PNEUMONIA | 76,824.5 | 0.942 | 1.488 | 74.81 | 122.693 | 54.175 | 0.067 | 508 |
| test | NORMAL | 173,513 | 2.342 | 1.353 | 74.81 | 124.128 | 60.502 | 0 | 231 |
| test | PNEUMONIA | 63,275 | 0.786 | 1.506 | 74.81 | 119.61 | 54.809 | 0 | 387 |

## Class separation by one feature (ROC-AUC, orientation-free; 0.5 = no information)

| feature | train | hold-out | test |
|---|---|---|---|
| bytes | 0.997 | 0.999 | 0.929 |
| megapixels | 0.905 | 0.910 | 0.941 |
| aspect | 0.867 | 0.868 | 0.703 |
| jpeg_quality | 0.999 | 1.000 | 0.549 |
| mean_grey | 0.532 | 0.502 | 0.573 |
| std_grey | 0.693 | 0.706 | 0.663 |

## Domain shift: train vs official test, per class (ROC-AUC; 0.5 = same distribution)

| feature | NORMAL | PNEUMONIA |
|---|---|---|
| bytes | 0.944 | 0.556 |
| megapixels | 0.531 | 0.563 |
| aspect | 0.696 | 0.520 |
| jpeg_quality | 1.000 | 0.532 |
| mean_grey | 0.539 | 0.565 |
| std_grey | 0.541 | 0.515 |
| all_features | 1.000 | 0.638 |

## Test NORMAL images: false alarms (≥ 5 of 9 runs) vs correct

104 false alarms out of 231 NORMAL test images.

| feature | median false alarm | median correct | AUC (false alarm vs correct) |
|---|---|---|---|
| bytes | 133474.500 | 220904.000 | 0.781 |
| megapixels | 1.658 | 2.773 | 0.754 |
| aspect | 1.455 | 1.280 | 0.700 |
| jpeg_quality | 74.810 | 74.810 | nan |
| mean_grey | 123.822 | 124.128 | 0.532 |
| std_grey | 60.129 | 61.021 | 0.531 |

## Near-duplicates (dHash distance ≤ 4, different patients)

- pairs: 172315 (of which across splits: 98086)
- images in cross-split pairs: 4242 (78.98%)
- across splits, by pair of splits: {"holdout|train": 11460, "holdout|val": 2501, "test|holdout": 5621, "test|train": 29594, "test|val": 6148, "train|holdout": 12674, "train|val": 14111, "val|holdout": 2635, "val|train": 13342}
- **Not a valid duplicate measure for chest X-rays:** at 9x8 pixels they share one anatomy layout.

## Near-duplicates, validated measure (32x32 grey correlation ≥ 0.99, different patients)

A recompressed, half-size copy of an X-ray keeps a correlation ≥ 0.9999 with its original.

- pairs: 0 (of which across splits: 0)
- images in cross-split pairs: 0 (0.00%)
