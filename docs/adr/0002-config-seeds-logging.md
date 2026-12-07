# ADR-0002: Plain YAML configs with `extends`, env-var paths, Keras seeding

- **Status:** accepted
- **Date:** 2026-11-13
- **Step:** 1.3 (config, seeds, logging)

## Context

- No path or hyperparameter may be hard-coded; the same code must run on Colab and the laptop.
- Three models share most settings (data, image size, metrics) and differ in a few.
- Colab GPU training is not bit-exact between runs, even with fixed seeds.

## Decision

1. **Config files:** plain YAML read with PyYAML. `configs/base.yaml` holds shared settings;
   each model file starts with `extends: base.yaml` and overrides only what differs (deep merge).
2. **Paths** are written `${VAR:-default}` and resolved from environment variables
   (`DATA_DIR`, `ARTIFACT_DIR`). Relative paths are anchored to the repo root, not the current folder.
   On the laptop, a git-ignored `.env` may set them (`python-dotenv`); real env vars win.
3. **Command-line overrides** `--set key=value` (e.g. `training.batch_size=16`, `seed=7`) for the
   out-of-memory fix path and for multi-seed runs. Unknown keys are rejected (catches typos).
4. **Validation at load time** for seed, image size, batch size and learning rate.
5. **Seeds:** `keras.utils.set_random_seed(seed)` seeds Python, NumPy and TensorFlow in one call.
   `training.deterministic_ops` (default `false`) can force deterministic TF ops when debugging.
6. **Logging:** standard `logging`, one format (`time | level | module | message`), level from config.

## Alternatives considered

- **Hydra / OmegaConf:** powerful (composition, sweeps), but adds concepts and magic for a beginner;
  our needs (one parent file, env vars, overrides) fit in ~150 readable lines.
- **Pydantic settings:** strong typing, but more code per field; revisit if configs grow a lot.
- **Python files as config:** can run arbitrary code and are harder for DVC to track as params.
- **`deterministic_ops: true` by default:** slower on GPU; instead we accept small GPU noise and
  compare models as averages over 3 seeds (brief, Section 6).

## Consequences

- A new hyperparameter must be added to YAML first; code reads it from the config dict.
- DVC (step 1.6) can track these YAML files as params.
- Results with the same seed are identical on CPU; on GPU they may differ slightly unless
  `deterministic_ops` is on. This is documented, not hidden.
