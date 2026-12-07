# G3 (E2): robust-training sweep, selection on target-dev (ADR-0015)

> Educational project, not a medical device. Seed 42. Target-dev only (target-final not read). Guard: hold-out ROC-AUC ≥ 0.99. A configuration replaces `base` only if its target-dev ROC-AUC gain has a 95% paired patient-bootstrap CI above 0.

- **H12** `aug` raises target-dev ROC-AUC over `base` for both models: ✓ holds
- **Winner:** none: no configuration replaced its base (G4 CLAHE next)

| model | config | hold-out ROC-AUC | target-dev ROC-AUC | gain vs base [95% CI] | replaces base |
|---|---|---|---|---|---|
| densenet121 | base | 0.9979 | 0.9601 | — | — |
| densenet121 | aug | 0.9962 | 0.9647 | +0.0045 [-0.0046, +0.0141] | no |
| densenet121 | aug_reg | 0.9949 | 0.9631 | +0.0029 [-0.0079, +0.0141] | no |
| densenet121 | aug_reg_long | 0.9953 | 0.9618 | +0.0017 [-0.0102, +0.0138] | no |
| mobilenetv2 | base | 0.9987 | 0.9678 | — | — |
| mobilenetv2 | aug | 0.9974 | 0.9703 | +0.0025 [-0.0062, +0.0105] | no |
| mobilenetv2 | aug_reg | 0.9972 | 0.9565 | -0.0113 [-0.0301, +0.0041] | no |
| mobilenetv2 | aug_reg_long | 0.9974 | 0.9531 | -0.0147 [-0.0373, +0.0037] | no |
