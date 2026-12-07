# G4 (E3): CLAHE, selection on target-dev (ADR-0015)

> Educational project, not a medical device. Seed 42. Target-dev only (target-final not read). Guard: hold-out ROC-AUC ≥ 0.99. A configuration replaces `base` only if its target-dev ROC-AUC gain has a 95% paired patient-bootstrap CI above 0.

- **H13** `clahe` raises target-dev ROC-AUC over `base` for both models: ✗ does not hold
- **Winner:** none: no CLAHE configuration replaced its base (G5 with (A) and (B) only)

| model | config | hold-out ROC-AUC | target-dev ROC-AUC | gain vs base [95% CI] | replaces base |
|---|---|---|---|---|---|
| densenet121 | base | 0.9979 | 0.9601 | — | — |
| densenet121 | clahe | 0.9970 | 0.9669 | +0.0068 [-0.0046, +0.0186] | no |
| mobilenetv2 | base | 0.9987 | 0.9678 | — | — |
| mobilenetv2 | clahe | 0.9983 | 0.9592 | -0.0086 [-0.0224, +0.0035] | no |
