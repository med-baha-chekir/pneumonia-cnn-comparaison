# Final evaluation on `test` (ADR-0011)

> Educational project, not a medical device. Mean over seeds [42, 43, 44] ± std across seeds [95% patient-bootstrap CI of the seed mean, 2000 replicates]. Thresholds frozen on validation (recall ≥ 0.98).

| model | threshold (mean) | recall (R1) | specificity (R2) | precision | f1 | roc_auc (R3) | pr_auc | R1 ≥ 0.95 | R2 ≥ 0.7 | R3 ≥ 0.95 |
|---|---|---|---|---|---|---|---|---|---|---|
| custom_cnn_v2 | 0.9134 | 0.9957 ± 0.0030 [0.9894, 1.0000] | 0.4214 ± 0.0534 [0.3645, 0.4776] | 0.7428 ± 0.0173 [0.6921, 0.7847] | 0.8507 ± 0.0102 [0.8156, 0.8781] | 0.9209 ± 0.0173 [0.8999, 0.9418] | 0.9382 ± 0.0120 [0.9098, 0.9614] | ✓ | ✗ | ✗ |
| mobilenetv2 | 0.7444 | 0.9966 ± 0.0015 [0.9902, 1.0000] | 0.5397 ± 0.0307 [0.4807, 0.6031] | 0.7840 ± 0.0111 [0.7362, 0.8256] | 0.8775 ± 0.0065 [0.8466, 0.9033] | 0.9711 ± 0.0013 [0.9592, 0.9819] | 0.9808 ± 0.0015 [0.9685, 0.9898] | ✓ | ✗ | ✓ |
| densenet121 | 0.6710 | 0.9948 ± 0.0000 [0.9867, 1.0000] | 0.5960 ± 0.0164 [0.5387, 0.6571] | 0.8049 ± 0.0064 [0.7590, 0.8453] | 0.8898 ± 0.0039 [0.8608, 0.9144] | 0.9635 ± 0.0011 [0.9477, 0.9769] | 0.9719 ± 0.0017 [0.9527, 0.9861] | ✓ | ✗ | ✓ |

## Per run (frozen threshold, confusion matrix)

| model | seed | threshold | TP | FN | TN | FP |
|---|---|---|---|---|---|---|
| custom_cnn_v2 | 42 | 0.8545 | 386 | 1 | 87 | 144 |
| custom_cnn_v2 | 43 | 0.9231 | 386 | 1 | 94 | 137 |
| custom_cnn_v2 | 44 | 0.9626 | 384 | 3 | 111 | 120 |
| mobilenetv2 | 42 | 0.8030 | 386 | 1 | 126 | 105 |
| mobilenetv2 | 43 | 0.7192 | 385 | 2 | 131 | 100 |
| mobilenetv2 | 44 | 0.7112 | 386 | 1 | 117 | 114 |
| densenet121 | 42 | 0.7164 | 385 | 2 | 135 | 96 |
| densenet121 | 43 | 0.5823 | 385 | 2 | 136 | 95 |
| densenet121 | 44 | 0.7144 | 385 | 2 | 142 | 89 |

## Paired differences (same patients in every replicate; CI excluding 0 = a real gap)

| pair | recall | specificity | roc_auc |
|---|---|---|---|
| custom_cnn_v2 − mobilenetv2 | -0.0009 [-0.0028, +0.0000] | -0.1183 [-0.1780, -0.0616] (real) | -0.0502 [-0.0678, -0.0336] (real) |
| custom_cnn_v2 − densenet121 | +0.0009 [-0.0038, +0.0073] | -0.1746 [-0.2269, -0.1206] (real) | -0.0427 [-0.0596, -0.0267] (real) |
| mobilenetv2 − densenet121 | +0.0017 [-0.0025, +0.0080] | -0.0563 [-0.1052, -0.0029] (real) | +0.0076 [-0.0015, +0.0178] |

**Model that would be served (chosen on hold-out):** `custom_cnn_v2` (highest hold-out specificity among R1-qualified (tie within 0.005: smallest file))
