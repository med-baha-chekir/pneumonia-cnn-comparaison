# ADR-0013: Served model: DenseNet121, seed 42 (test-informed, stated openly)

- **Status:** accepted (2026-12-01), chosen by the user from the options below
- **Step:** after 2.5; used by Phase 3 (API) and Phase 4 (registry alias `production`)

## Context

ADR-0011 §4 chose the model to serve on the **hold-out**, before the test was opened: `custom_cnn_v2` (tie on
hold-out specificity, smallest file). The official test then showed that this choice generalises worst:

| Mean over 3 seeds | custom_cnn_v2 | MobileNetV2 | DenseNet121 |
|---|---|---|---|
| hold-out recall / specificity | 0.977 / 0.993 | 0.986 / 0.974 | 0.973 / 0.993 |
| official test specificity (R2 ≥ 0.70) | 0.421 | 0.540 | **0.596** |
| official test ROC-AUC (R3 ≥ 0.95) | 0.921 ✗ | **0.971** | 0.964 |
| model file | 14.6 MB | 24.9 MB | 48.3 MB |

On the test, `custom_cnn_v2` is significantly worse than both transfer models in specificity and ROC-AUC, and
DenseNet121 is significantly better than MobileNetV2 in specificity (−0.056 [−0.105, −0.003] for MobileNetV2 −
DenseNet121) (F29). The encoding is not the cause of the test collapse (F32); the transfer models' false alarms
come from the lung area, while the custom CNN relies most on the image periphery (F33).

Seed 42 (the run that would be served), confusion counts from `docs/results/`:

| | frozen threshold | hold-out FN / FP | official test FN / FP (of 387 / 231) |
|---|---|---|---|
| custom_cnn_v2 | 0.8545 | 9 / 1 | 1 / 144 |
| MobileNetV2 | 0.8030 | 8 / 4 | 1 / 105 |
| **DenseNet121** | **0.7164** | 11 / 2 | 2 / 96 |

## Decision

The served model is **DenseNet121, seed 42** (MLflow official training run of `configs/densenet121.yaml`, seed
42, logged model `models:/<id>` of that run), with its **frozen threshold 0.7164** (ADR-0011 §1; tag
`threshold.frozen`).

1. **Seed 42** because it is the declared primary seed: no choice of the best-looking seed.
2. **No re-tuning:** the threshold and the model stay exactly as evaluated.
3. **Honesty label:** this choice **used the official test results** (F29, F33). Its test numbers are therefore
   "test-informed, not an unbiased estimate"; the report shows them with this label, next to the result of the
   pre-registered ADR-0011 rule (`custom_cnn_v2`), which is not erased.
4. **R2 stays failed** on the external test set (DenseNet121: specificity 0.596 [0.539, 0.657] over 3 seeds;
   seed 42: 135 / 231 = 0.584). It is written up as the main limitation, with the disclaimer.
5. **Fallback rule (Phase 3):** if DenseNet121 misses R5 (CPU p95 latency ≤ 300 ms per image, API excluded,
   100 runs after warm-up), the served model becomes **MobileNetV2 seed 42** (threshold 0.8030), and that measured
   result is recorded in an addendum.

## Alternatives considered

- **Keep `custom_cnn_v2` (ADR-0011 rule):** the purest procedure, but the worst model on external data (R3 fails
  too) and the one that looks most at the periphery.
- **MobileNetV2 seed 42:** best test ROC-AUC, half the size, fastest; significantly lower test specificity than
  DenseNet121 (seed 42: 105 vs 96 false alarms per 231 NORMAL). Kept as the R5 fallback.
- **Ensemble of models or seeds:** never evaluated under a pre-registered protocol; harder to serve and explain.

## Consequences

- Phase 3 loads this run's logged model from MLflow (cached locally for offline demos) and returns the threshold
  0.7164 with every prediction, plus the disclaimer.
- Phase 4 gives this model version the registry alias `production`; the promotion script must keep the
  test-informed label in the model card.
- No unbiased external estimate exists for the served model any more; a new external dataset would be needed for
  one. This is stated in the report's limitations.

## Addendum 1 (2026-12-03): served threshold after G5 (ADR-0015)

ADR-0015 fixed in advance, on target-dev, what is served after G5: no E2/E3 winner existed (F36, F39), so the
served model stays **DenseNet121 seed 42** and its threshold becomes its **target-dev threshold 0.9620** (E1,
tag `threshold.target_dev`), replacing 0.7164. target-final, used once (MLflow run `f7afe4dc`), only reported:

| DenseNet121 seed 42 on target-final (117 NORMAL, 190 PNEUMONIA, 213 patients) | recall | specificity | ROC-AUC |
|---|---|---|---|
| (A) validation threshold 0.7164 | 0.995 [0.982, 1.000] | 0.581 [0.495, 0.667] | 0.965 [0.940, 0.984] |
| **(B) target-dev threshold 0.9620, served** | **0.984 [0.965, 1.000]** | **0.786 [0.712, 0.857]** | 0.965 [0.940, 0.984] |
| (B) − (A), paired | −0.011 [−0.028, −0.000] | **+0.205 [+0.135, +0.278]** | 0 |

- **Honest scope of these numbers:** they are a fair estimate for **this new collection, after calibrating the
  threshold on labelled images from the same collection** (target-dev, different patients). A new hospital would
  need the same step: a small labelled local sample to set the threshold. Without it, the honest number is (A).
- The model is unchanged, so its ROC-AUC (ranking) is unchanged; only the decision point moved.
- The R5 fallback rule stays: if DenseNet121 misses R5, MobileNetV2 seed 42 is served at its own target-dev
  threshold (0.9941), recorded in a new addendum.
- Phase 3 returns the threshold 0.9620 with every prediction, plus the disclaimer.
