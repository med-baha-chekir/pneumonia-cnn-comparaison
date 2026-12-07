# Data card: Chest X-Ray Images (Pneumonia)

> **Educational project, not a medical device.** This data and any model trained on it must not be used
> to diagnose, treat or screen real patients.

## Source

| | |
|---|---|
| Dataset | *Chest X-Ray Images (Pneumonia)*, Kaggle, uploaded by Paul Mooney |
| URL | https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia/ |
| Original source | Kermany et al., *Cell* 2018 ("Identifying medical diagnoses and treatable diseases by image-based deep learning"), Mendeley Data release |
| Collection context | Pediatric chest X-rays (anterior-posterior), retrospective cohort, Guangzhou Women and Children's Medical Center, China |
| Licence | **CC BY 4.0** (verified 2026-12-06). Kaggle lists "Other (specified in description)" and the description says "License: CC BY 4.0"; the original Mendeley Data release (Kermany, Zhang, Goldbaum, version 2, DOI [10.17632/rscbjbr9sj.2](https://doi.org/10.17632/rscbjbr9sj.2)) shows CC BY 4.0. See *Sharing rules* below. |
| Downloaded | 2026-11 with `python -m src.data.download` (Kaggle API) |
| Get it | `python -m src.data.download` (Kaggle account needed), then `src.data.inventory` and `src.data.split`. The split used for every result has md5 `ad85825548f31933bef72d86125ab107` (`data/splits.md5`). |
| Raw data hash | `d2772fbe1d0cdc18d2ff1770cb8b6fea` (MD5 over sorted path + file MD5 of the `chest_xray/` copy; see `data/splits_meta.json`) |

## Sharing rules (CC BY 4.0 + project rules)

CC BY 4.0 allows copying and adapting the images, also on slides, **if** we give credit, link the licence and say what we changed. Our own rules stay stricter than the licence:

- A few example images (and Grad-CAM overlays, which are adaptations) may appear **on the slides** with this credit line: *Images : Kermany, Zhang, Goldbaum (2018), « Labeled OCT and Chest X-Ray Images for Classification », Mendeley Data v2, doi:10.17632/rscbjbr9sj.2, licence CC BY 4.0 (redimensionnées ; carte Grad-CAM superposée).*
- Images are **never committed** to Git and never logged to MLflow (the `.gitignore` rule stays). They are exported locally for the slides only.
- Use only the original, already de-identified images; never add anything that could identify a patient (file names contain a patient number: never show them).

## Content

- 5,856 JPEG images in the used copy (`chest_xray/`), labels **NORMAL** (1,583) and **PNEUMONIA** (4,273).
  PNEUMONIA file names also say *bacteria* or *virus*; this project only uses the binary label.
- Official folders: train 5,216 / val 16 / test 624 images.
- Sizes vary widely (median 1281 x 888 px, from 384 x 127 to 2916 x 2713). 283 images are RGB, all PNEUMONIA.

## Known issues (details in [findings.md](findings.md))

| Issue | Effect | Handling |
|---|---|---|
| Archive contains the data twice + macOS junk (F1) | Double counting, leakage | Read only `chest_xray/` (ADR-0003) |
| 30 exact duplicate images, same patient (F2) | Same image could be in train and test | 32 extra copies excluded (MD5) |
| Imbalance ~2.7:1 overall (F3) | "Always PNEUMONIA" looks accurate | Report recall + specificity; fixes in step 2.2 |
| Official val has 16 images; test ratio differs (F4) | Unreliable validation | Re-split by patient (below) |
| **Metadata shortcut** (F5): PNEUMONIA images smaller and more compressed | Model may learn artefacts | Grad-CAM and robustness checks in Phase 2 |
| RGB only in PNEUMONIA (F6) | Colour shortcut | All images loaded as 1 channel |
| Text markers and borders (F7) | Possible shortcut | Grad-CAM in step 2.5 |
| **Official test shares 170 patients with train** (F9) | Test metrics inflated | Those patients removed from our pool (ADR-0004) |
| Label noise | Labels come from expert grading in the original study; not re-checked here | Stated as a limitation |
| Population | Children aged 1–5 from one hospital | Results do not transfer to adults or other hospitals |

## Patient IDs

Parsed from file names (`src/data/patients.py`), 0 unparseable out of 5,856:

- PNEUMONIA `person100_bacteria_475.jpeg` → `person100` (1,674 patients, 2.55 images each on average, max 31)
- NORMAL `IM-0011-0001-0002.jpeg` → `IM-0011`; `NORMAL2-IM-0173-0001.jpeg` → `NORMAL2-IM-0173` (1,444 patients, 1.10 images each)
- **Assumption:** the `NORMAL2-` prefix is a separate batch with its own numbering, so `NORMAL2-IM-0173` ≠ `IM-0173`.
- No ID is shared between the classes.

## Split procedure (step 1.5, ADR-0004)

`python -m src.data.split` writes `data/splits.csv` (one row per image) and `data/splits_meta.json`
(raw hash, split config, scikit-learn version, file fingerprint).

1. Drop exact duplicates (MD5), keep the first file → 32 excluded.
2. Pool = official train + val. Official **test** stays apart as the **external test set**.
3. Remove from the pool every patient who also appears in the official test → 453 images excluded.
4. Split the pool by patient with `StratifiedGroupKFold` (seed 42, **scikit-learn 1.6.1**, the Colab version):
   hold-out ~15%, val ~15%, train ~70%. The draw depends on the scikit-learn version (finding F10).

| Split | Images | NORMAL | PNEUMONIA | Patients | PNEUMONIA share |
|---|---|---|---|---|---|
| train | 3,351 | 974 | 2,377 | 1,924 | 0.709 |
| val | 714 | 194 | 520 | 384 | 0.728 |
| holdout | 688 | 180 | 508 | 383 | 0.738 |
| test (official, external) | 618 | 231 | 387 | 426 | 0.626 |
| excluded | 485 | | | | (32 duplicates, 453 test patients) |

**Use:** `train` to fit, `val` for early stopping and the decision threshold, `holdout` and `test` once per
final candidate. Automated tests (`tests/test_data_splits.py`) check that no patient is in two splits,
ratios stay within ±3 points, counts reconcile with the inventory, and the file was not edited.
