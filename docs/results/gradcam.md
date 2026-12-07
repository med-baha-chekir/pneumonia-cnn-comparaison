# Grad-CAM error analysis on the official test set (ADR-0014)

> Educational project, not a medical device. Seed 42 of each model, frozen thresholds. Heat share = part of the Grad-CAM map inside a region (border band 10%, corners 20%, centre 50%×50%). Overlays were written locally only; no image is committed or logged.

## Predictions (written before any map)

- **H9** false alarms have a higher border share than correct NORMAL (CI > 0) for ≥ 2 models: ✗ does not hold
- **H10** `custom_cnn_v2` has the highest border share on test NORMAL: ✓ holds

## Mean heat share by model and group

| model | group | n | border | corners | centre |
|---|---|---|---|---|---|
| custom_cnn_v2 | correct_normal | 87 | 0.498 | 0.270 | 0.266 |
| custom_cnn_v2 | correct_pneumonia | 386 | 0.289 | 0.197 | 0.267 |
| custom_cnn_v2 | false_alarm | 144 | 0.461 | 0.243 | 0.281 |
| custom_cnn_v2 | missed_pneumonia | 1 | 0.467 | 0.237 | 0.229 |
| densenet121 | correct_normal | 135 | 0.402 | 0.263 | 0.178 |
| densenet121 | correct_pneumonia | 385 | 0.261 | 0.138 | 0.162 |
| densenet121 | false_alarm | 96 | 0.330 | 0.178 | 0.226 |
| densenet121 | missed_pneumonia | 2 | 0.321 | 0.249 | 0.273 |
| mobilenetv2 | correct_normal | 126 | 0.310 | 0.122 | 0.237 |
| mobilenetv2 | correct_pneumonia | 386 | 0.116 | 0.046 | 0.192 |
| mobilenetv2 | false_alarm | 105 | 0.196 | 0.082 | 0.341 |
| mobilenetv2 | missed_pneumonia | 1 | 0.477 | 0.219 | 0.137 |

## Border share: false alarms − correct NORMAL [95% patient-bootstrap CI]

| model | difference | mean border share, all test NORMAL |
|---|---|---|
| custom_cnn_v2 | -0.036 [-0.078, +0.004] | 0.475 |
| mobilenetv2 | -0.114 [-0.145, -0.088] | 0.258 |
| densenet121 | -0.072 [-0.109, -0.036] | 0.372 |

A map spread evenly over the image would give: border 0.354, corners 0.161, centre 0.250.
