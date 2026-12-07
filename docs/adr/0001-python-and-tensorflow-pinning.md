# ADR-0001: Python and TensorFlow versions follow Colab; laptop uses uv

- **Status:** accepted
- **Date:** 2026-11-13
- **Requirement:** R9 (training and serving use identical TensorFlow/Keras versions)

## Context

- Models are trained on Google Colab and served on the laptop. A model saved with one
  TensorFlow/Keras version may not load, or may behave differently, with another.
- Colab runtime on 2026-11-13: Python 3.13.16, TensorFlow 2.21.0, Keras 3.13.2, NumPy 2.4.6, Tesla T4.
- Laptop (WSL2 Ubuntu 26.04) ships only Python 3.14.4, without pip or venv.
- Stable TensorFlow 2.21.0 publishes wheels for Python 3.10–3.13 only (3.14 only in 2.22.0rc0).

## Decision

1. **Colab is the reference.** We pin Colab's preinstalled versions exactly in `requirements.txt`
   (`tensorflow==2.21.0`, `keras==3.13.2`, `numpy==2.4.6`). Installing them on Colab is then a no-op,
   so we keep Colab's tested CUDA setup.
2. The project's Python is **3.13** (`.python-version`). Patch versions may differ (3.13.16 vs 3.13.18).
3. On the laptop we use **uv** to install Python 3.13 and create `.venv`, without sudo and without
   touching Ubuntu's system Python.
4. `python -m src.env_check` compares installed versions with the pins and fails (exit 1) on any mismatch.
   It runs in the Colab launcher, on the laptop, and later in CI.

## Alternatives considered

- **Use pre-release TensorFlow 2.22.0rc0 on Python 3.14**: rejected, not stable and different from Colab.
- **Install our own TensorFlow version on Colab**: rejected, slow on every session and risks breaking
  Colab's CUDA/cuDNN setup.
- **pyenv**: works, but compiles Python from source (needs sudo for build packages, slow).
- **conda**: heavy, and mixes a second package ecosystem with pip.

## Consequences

- When Colab upgrades its runtime, `env_check` reports BAD. We then either reinstall the pins
  (restart the session) or update the pins through a new ADR, and re-run the official baselines.
- Laptop TensorFlow is CPU-only (no CUDA libraries installed). That is intended: the laptop does not train.
