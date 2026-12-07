# ADR-0004: Patient-grouped split; remove official-test patients from the training pool

- **Status:** accepted (option A chosen by the project owner, 2026-11-25)
- **Date:** 2026-11-25
- **Step:** 1.5

## Context

- One patient can have many images (PNEUMONIA: up to 31). If a patient's images land in both training
  and evaluation data, the model is partly tested on people it has seen, and metrics are inflated.
- The official val folder has 16 images: too small to tune anything.
- **Finding F9:** 170 PNEUMONIA patients appear in both the official train and test folders.
  They own 320 of the 390 PNEUMONIA test images (82%). Evidence that these are the same people and not a
  numbering restart: 0 image-counter collisions out of 390 test images, and the counters interleave
  (e.g. `person1`: train 1–2, test 6–13).
- 30 images are saved twice (finding F2).

## Decision

1. Drop exact duplicates (by MD5) before splitting.
2. Merge official train + val into one pool; keep the official test folder as an **external** test set.
3. **Option A:** remove from the pool every patient who appears in the official test (453 images),
   so the official test is patient-independent from everything we train or tune on.
4. Split the pool by patient, stratified by class, with `StratifiedGroupKFold` (seed 42):
   ~70% train, ~15% val, ~15% hold-out. Parameters in `configs/base.yaml` → `split`.
5. Every image keeps a row in `splits.csv`; excluded rows carry a reason. Automated leakage tests guard it.

## Alternatives considered

- **Option B: keep the overlap, document it.** More training data (+453 images), but official-test
  numbers stay inflated and every reported number needs a caveat.
- **Merge the official test into the pool and re-split everything.** Clean, but loses the external test set
  the brief asks for and comparability with other work on this dataset.
- **Random per-image split.** Rejected: on our data it puts 593 patients in several splits
  (demonstrated by the data tests failing on such a split).

## Consequences

- Pool loses 12% of its PNEUMONIA images; imbalance drops from 2.88:1 to 2.53:1.
- Official-test results are honest, and can be compared with our patient-grouped hold-out;
  a large gap between them is itself a finding about distribution shift.
- Published results on the official split may look better than ours because of F9. We say so in the report.
- The split depends on the scikit-learn version: with the same seed, 1.9.1 and 1.6.1 put 2,203 of 5,856 images
  in a different split (finding F10). It is pinned to Colab's 1.6.1 and recorded in `splits_meta.json`.
