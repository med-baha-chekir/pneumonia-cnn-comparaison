# Final evaluation on `holdout` (ADR-0011)

> Educational project, not a medical device. Mean over seeds [42, 43, 44] ± std across seeds [95% patient-bootstrap CI of the seed mean, 2000 replicates]. Thresholds frozen on validation (recall ≥ 0.98).

| model | threshold (mean) | recall (R1) | specificity (R2) | precision | f1 | roc_auc (R3) | pr_auc | R1 ≥ 0.95 | R2 ≥ 0.7 | R3 ≥ 0.95 |
|---|---|---|---|---|---|---|---|---|---|---|
| custom_cnn_v2 | 0.9134 | 0.9770 ± 0.0050 [0.9657, 0.9862] | 0.9926 ± 0.0032 [0.9783, 1.0000] | 0.9973 ± 0.0012 [0.9921, 1.0000] | 0.9871 ± 0.0030 [0.9807, 0.9922] | 0.9979 ± 0.0003 [0.9946, 0.9997] | 0.9992 ± 0.0001 [0.9979, 0.9999] | ✓ | ✓ | ✓ |
| mobilenetv2 | 0.7444 | 0.9856 ± 0.0023 [0.9747, 0.9945] | 0.9741 ± 0.0032 [0.9503, 0.9925] | 0.9908 ± 0.0011 [0.9821, 0.9974] | 0.9882 ± 0.0010 [0.9814, 0.9939] | 0.9985 ± 0.0003 [0.9969, 0.9995] | 0.9995 ± 0.0001 [0.9989, 0.9998] | ✓ | ✓ | ✓ |
| densenet121 | 0.6710 | 0.9731 ± 0.0050 [0.9577, 0.9860] | 0.9926 ± 0.0032 [0.9783, 1.0000] | 0.9973 ± 0.0011 [0.9920, 1.0000] | 0.9851 ± 0.0020 [0.9768, 0.9919] | 0.9979 ± 0.0001 [0.9954, 0.9995] | 0.9993 ± 0.0000 [0.9983, 0.9998] | ✓ | ✓ | ✓ |

## Per run (frozen threshold, confusion matrix)

| model | seed | threshold | TP | FN | TN | FP |
|---|---|---|---|---|---|---|
| custom_cnn_v2 | 42 | 0.8545 | 499 | 9 | 179 | 1 |
| custom_cnn_v2 | 43 | 0.9231 | 496 | 12 | 179 | 1 |
| custom_cnn_v2 | 44 | 0.9626 | 494 | 14 | 178 | 2 |
| mobilenetv2 | 42 | 0.8030 | 500 | 8 | 176 | 4 |
| mobilenetv2 | 43 | 0.7192 | 500 | 8 | 175 | 5 |
| mobilenetv2 | 44 | 0.7112 | 502 | 6 | 175 | 5 |
| densenet121 | 42 | 0.7164 | 497 | 11 | 178 | 2 |
| densenet121 | 43 | 0.5823 | 494 | 14 | 179 | 1 |
| densenet121 | 44 | 0.7144 | 492 | 16 | 179 | 1 |

## Paired differences (same patients in every replicate; CI excluding 0 = a real gap)

| pair | recall | specificity | roc_auc |
|---|---|---|---|
| custom_cnn_v2 − mobilenetv2 | -0.0085 [-0.0193, +0.0020] | +0.0185 [+0.0000, +0.0404] | -0.0006 [-0.0040, +0.0017] |
| custom_cnn_v2 − densenet121 | +0.0039 [-0.0072, +0.0170] | +0.0000 [-0.0057, +0.0056] | +0.0000 [-0.0028, +0.0028] |
| mobilenetv2 − densenet121 | +0.0125 [-0.0000, +0.0276] | -0.0185 [-0.0419, +0.0000] | +0.0006 [-0.0011, +0.0030] |

**Model that would be served (chosen on hold-out):** `custom_cnn_v2` (highest hold-out specificity among R1-qualified (tie within 0.005: smallest file))
