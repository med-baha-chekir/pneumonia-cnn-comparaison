# Causal test of the compression/size shortcut (ADR-0012 addendum 1)

> Educational project, not a medical device. Frozen models and thresholds; modified images were temporary and deleted; no image saved.

Images: {'holdout NORMAL': 180, 'test NORMAL': 231}. Effects are paired (each image against its own control), mean over 3 seeds, [95% patient-bootstrap CI, 2000 replicates].

## Predictions (written before the run)

- **H6** `A3_both` raises the false-alarm rate by ≥ 10% for ≥ 2 models: ✗ does not hold
- **H7** `custom_cnn_v2` has the largest `A3_both` increase: ✗ does not hold
- **H8** `B_quality95` lowers the false-alarm rate by ≥ 10% for ≥ 2 models: ✗ does not hold

## False-alarm rate on NORMAL images (mean over seeds)

| condition | change | custom_cnn_v2 | mobilenetv2 | densenet121 |
|---|---|---|---|---|
| control | holdout, quality original, scale 1.0 | 0.007 | 0.026 | 0.007 |
| A1_quality75 | holdout, quality 75, scale 1.0 | 0.011 | 0.033 | 0.015 |
| A2_smaller | holdout, quality original, scale 0.65 | 0.015 | 0.039 | 0.017 |
| A3_both | holdout, quality 75, scale 0.65 | 0.019 | 0.046 | 0.020 |
| B_control | test, quality original, scale 1.0 | 0.580 | 0.460 | 0.404 |
| B_quality95 | test, quality 95, scale 1.0 | 0.556 | 0.447 | 0.398 |

## Paired effects vs control

| condition | model | Δ false-alarm rate [CI] | Δ mean probability [CI] |
|---|---|---|---|
| A1_quality75 | custom_cnn_v2 | +0.004 [+0.000, +0.010] | +0.006 [+0.002, +0.010] |
| A1_quality75 | mobilenetv2 | +0.007 [+0.000, +0.018] | +0.007 [+0.000, +0.015] |
| A1_quality75 | densenet121 | +0.007 [+0.000, +0.020] | +0.008 [+0.003, +0.013] |
| A2_smaller | custom_cnn_v2 | +0.007 [+0.000, +0.017] | +0.021 [+0.014, +0.029] |
| A2_smaller | mobilenetv2 | +0.013 [-0.002, +0.030] | +0.017 [+0.010, +0.025] |
| A2_smaller | densenet121 | +0.009 [+0.000, +0.024] | +0.012 [+0.006, +0.019] |
| A3_both | custom_cnn_v2 | +0.011 [+0.002, +0.024] | +0.037 [+0.026, +0.050] |
| A3_both | mobilenetv2 | +0.020 [+0.002, +0.042] | +0.040 [+0.025, +0.057] |
| A3_both | densenet121 | +0.013 [+0.000, +0.033] | +0.021 [+0.011, +0.031] |
| B_quality95 | custom_cnn_v2 | -0.025 [-0.037, -0.014] | -0.021 [-0.024, -0.017] |
| B_quality95 | mobilenetv2 | -0.013 [-0.025, -0.003] | -0.005 [-0.008, -0.003] |
| B_quality95 | densenet121 | -0.006 [-0.013, +0.001] | -0.006 [-0.009, -0.004] |
