# E1: threshold recalibration on target-dev (ADR-0015, G2)

> Educational project, not a medical device. No training, no new prediction: the logged official-test probabilities, target-dev rows only ({'images': 311, 'NORMAL': 114, 'PNEUMONIA': 197}). target-final was not read. Target-dev threshold = highest threshold with target-dev recall ≥ 0.97. Metrics at that threshold are **in-sample** (chosen on these images): the honest measure comes once, on target-final, in G5.

## Per model (mean over seeds)

| model | threshold (val) | threshold (target-dev) | dev specificity at val threshold | dev specificity at dev threshold (in-sample) | dev ROC-AUC |
|---|---|---|---|---|---|
| custom_cnn_v2 | 0.9134 | 0.9939 | 0.430 | 0.564 | 0.907 |
| mobilenetv2 | 0.7444 | 0.9904 | 0.518 | 0.734 | 0.967 |
| densenet121 | 0.6710 | 0.9408 | 0.579 | 0.711 | 0.962 |

## Per run (thresholds frozen as tag `threshold.target_dev` on each training run)

| run | threshold (val) | threshold (target-dev) | dev recall / specificity at val | dev recall / specificity at dev (in-sample) |
|---|---|---|---|---|
| custom_cnn_v2.seed42 | 0.8545 | 0.9899 | 0.995 / 0.386 | 0.975 / 0.500 |
| custom_cnn_v2.seed43 | 0.9231 | 0.9940 | 0.995 / 0.404 | 0.975 / 0.535 |
| custom_cnn_v2.seed44 | 0.9626 | 0.9979 | 0.990 / 0.500 | 0.975 / 0.658 |
| mobilenetv2.seed42 | 0.8030 | 0.9941 | 0.995 / 0.517 | 0.975 / 0.719 |
| mobilenetv2.seed43 | 0.7192 | 0.9801 | 0.990 / 0.553 | 0.975 / 0.754 |
| mobilenetv2.seed44 | 0.7112 | 0.9970 | 0.995 / 0.482 | 0.975 / 0.728 |
| densenet121.seed42 | 0.7164 | 0.9620 | 0.995 / 0.588 | 0.975 / 0.711 |
| densenet121.seed43 | 0.5823 | 0.9415 | 0.995 / 0.561 | 0.975 / 0.702 |
| densenet121.seed44 | 0.7144 | 0.9190 | 0.995 / 0.588 | 0.975 / 0.719 |
