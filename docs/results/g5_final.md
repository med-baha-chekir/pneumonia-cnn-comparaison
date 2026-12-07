# G5: final evaluation on target-final, once (ADR-0015, addendum 4)

> Educational project, not a medical device. Logged official-test probabilities, **target-final rows only** (307 images: 117 NORMAL, 190 PNEUMONIA; 213 patients). 95% patient-bootstrap CIs, 2000 replicates. Nothing here changed any choice.

## Primary: the served model `densenet121.seed42`

| | threshold | recall | specificity | precision | f1 | roc_auc | pr_auc |
|---|---|---|---|---|---|---|---|
| (A) validation threshold | 0.7164 | 0.995 [0.982, 1.000] | 0.581 [0.495, 0.667] | 0.794 [0.726, 0.849] | 0.883 [0.839, 0.917] | 0.965 [0.940, 0.984] | 0.971 [0.939, 0.990] |
| (B) target-dev threshold, **served** | 0.9620 | 0.984 [0.965, 1.000] | 0.786 [0.712, 0.857] | 0.882 [0.827, 0.925] | 0.930 [0.897, 0.955] | 0.965 [0.940, 0.984] | 0.971 [0.939, 0.990] |
| (B) − (A), paired | | -0.011 [-0.028, -0.000] | +0.205 [+0.135, +0.278] (real) | +0.088 [+0.054, +0.129] (real) | +0.047 [+0.026, +0.075] (real) | -0.000 [-0.000, -0.000] | -0.000 [-0.000, -0.000] |

- **H11** (specificity gain ≥ 0.1 and recall of (B) ≥ 0.95): ✓ holds: gain +0.205, recall (B) 0.984.

## Secondary, descriptive: every model, mean over seeds 42–44

| model @ threshold | recall | specificity | precision | f1 | roc_auc | pr_auc |
|---|---|---|---|---|---|---|
| custom_cnn_v2 @val | 0.998 [0.994, 1.000] | 0.413 [0.337, 0.496] | 0.734 [0.661, 0.795] | 0.846 [0.794, 0.885] | 0.934 [0.906, 0.959] | 0.949 [0.912, 0.975] |
| custom_cnn_v2 @dev | 0.986 [0.971, 0.997] | 0.590 [0.517, 0.669] | 0.797 [0.733, 0.849] | 0.881 [0.840, 0.912] | 0.934 [0.906, 0.959] | 0.949 [0.912, 0.975] |
| mobilenetv2 @val | 1.000 [1.000, 1.000] | 0.561 [0.477, 0.645] | 0.787 [0.719, 0.840] | 0.881 [0.837, 0.913] | 0.975 [0.957, 0.989] | 0.980 [0.958, 0.994] |
| mobilenetv2 @dev | 0.975 [0.951, 0.994] | 0.818 [0.754, 0.878] | 0.897 [0.849, 0.936] | 0.935 [0.905, 0.959] | 0.975 [0.957, 0.989] | 0.980 [0.958, 0.994] |
| densenet121 @val | 0.995 [0.982, 1.000] | 0.613 [0.529, 0.695] | 0.807 [0.743, 0.859] | 0.891 [0.848, 0.923] | 0.965 [0.941, 0.984] | 0.970 [0.937, 0.991] |
| densenet121 @dev | 0.982 [0.964, 0.998] | 0.775 [0.703, 0.846] | 0.877 [0.822, 0.919] | 0.926 [0.892, 0.951] | 0.965 [0.941, 0.984] | 0.970 [0.937, 0.991] |

Paired difference target-dev threshold − validation threshold, per model:

| model | recall | specificity |
|---|---|---|
| custom_cnn_v2 | -0.012 [-0.026, -0.002] (real) | +0.177 [+0.133, +0.225] (real) |
| mobilenetv2 | -0.025 [-0.049, -0.006] (real) | +0.256 [+0.188, +0.333] (real) |
| densenet121 | -0.012 [-0.030, -0.000] | +0.162 [+0.105, +0.223] (real) |
