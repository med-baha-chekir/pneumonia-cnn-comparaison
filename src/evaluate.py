"""Shared evaluation metrics (step 2.1), threshold rule and patient-level bootstrap (step 2.4a, ADR-0011).

Never report accuracy alone: recall (R1), specificity (R2), ROC-AUC (R3), precision, F1, PR-AUC,
and the confusion matrix, next to the "always positive" baseline.
Everything here is pure NumPy/scikit-learn (no TensorFlow, no MLflow), so it is tested exactly.
"""

from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

CI_METRICS = ("recall", "specificity", "precision", "f1", "roc_auc", "pr_auc")


def binary_report(y_true, prob, threshold: float) -> dict:
    """Metrics of probabilities `prob` against 0/1 labels `y_true` at a decision threshold."""
    y_true = np.asarray(y_true).astype(int)
    prob = np.asarray(prob, dtype=float)
    y_pred = (prob >= threshold).astype(int)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    recall = tp / max(tp + fn, 1)
    precision = tp / max(tp + fp, 1)
    both_classes = len(np.unique(y_true)) == 2
    return {
        "n": int(len(y_true)),
        "threshold": float(threshold),
        "recall": round(recall, 4),  # sensitivity on the positive class (R1)
        "specificity": round(tn / max(tn + fp, 1), 4),  # R2
        "precision": round(precision, 4),
        "f1": round(2 * precision * recall / max(precision + recall, 1e-12), 4),
        "accuracy": round((tp + tn) / max(len(y_true), 1), 4),
        "roc_auc": round(float(roc_auc_score(y_true, prob)), 4) if both_classes else float("nan"),  # R3
        "pr_auc": round(float(average_precision_score(y_true, prob)), 4) if both_classes else float("nan"),
        "always_positive_accuracy": round(float(y_true.mean()), 4),
        "share_predicted_positive": round(float(y_pred.mean()), 4),
        "tp": tp,
        "fn": fn,
        "tn": tn,
        "fp": fp,
    }


def choose_threshold(y_true, prob, min_recall: float) -> float:
    """ADR-0011 §1: the HIGHEST threshold t with recall(prob >= t) >= min_recall.

    With P positives, at least k = ceil(min_recall * P) of them must be caught, so t is the k-th largest
    positive probability: every higher t catches fewer than k, and this one gives the best specificity.
    """
    y_true = np.asarray(y_true).astype(int)
    prob = np.asarray(prob, dtype=float)
    positives = np.sort(prob[y_true == 1])[::-1]
    if len(positives) == 0:
        raise ValueError("no positive example: the recall rule is undefined")
    if not 0 < min_recall <= 1:
        raise ValueError(f"min_recall must be in (0, 1], got {min_recall}")
    k = math.ceil(round(min_recall * len(positives), 9))  # round(): 0.98 * 50 must give 49, not 49.0000001
    return float(positives[k - 1])


def metrics_at(y_true: np.ndarray, prob: np.ndarray, threshold: float) -> dict:
    """Unrounded CI_METRICS (for the bootstrap; binary_report rounds for display)."""
    y_pred = prob >= threshold
    pos = y_true == 1
    tp, fn = int((y_pred & pos).sum()), int((~y_pred & pos).sum())
    tn, fp = int((~y_pred & ~pos).sum()), int((y_pred & ~pos).sum())
    recall = tp / max(tp + fn, 1)
    precision = tp / max(tp + fp, 1)
    both = pos.any() and (~pos).any()
    return {
        "recall": recall,
        "specificity": tn / max(tn + fp, 1),
        "precision": precision,
        "f1": 2 * precision * recall / max(precision + recall, 1e-12),
        "roc_auc": float(roc_auc_score(y_true, prob)) if both else float("nan"),
        "pr_auc": float(average_precision_score(y_true, prob)) if both else float("nan"),
    }


def patient_bootstrap_indices(groups, replicates: int, seed: int):
    """Yield image-index arrays, one per replicate: PATIENTS drawn with replacement, all their images kept.

    Resampling patients (cluster bootstrap) keeps the images of one person together: they are alike, so
    resampling single images would make the interval look narrower than it really is.
    """
    groups = np.asarray(groups)
    patients, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == i) for i in range(len(patients))]
    rng = np.random.default_rng(seed)
    for _ in range(replicates):
        drawn = rng.integers(0, len(patients), size=len(patients))
        yield np.concatenate([members[i] for i in drawn])


def evaluate_models(y_true, groups, runs: dict, replicates: int, seed: int, level: float = 0.95) -> dict:
    """Seed-mean metrics with patient-bootstrap CIs, and paired differences between models (ADR-0011 §2).

    runs = {model: [(prob array, threshold), ...one per seed]}, all arrays aligned with y_true / groups.
    Returns {"models": {model: {metric: {mean, std, ci_low, ci_high, per_seed}}},
             "diffs": {"a-b": {metric: {mean, ci_low, ci_high}}}}.
    The SAME replicate (same drawn patients) is used for every model, so differences are paired.
    """
    y_true = np.asarray(y_true).astype(int)
    names = list(runs)
    runs = {m: [(np.asarray(p, float), float(t)) for p, t in runs[m]] for m in names}

    def seed_mean(idx):
        out = {}
        for m in names:
            per_seed = [metrics_at(y_true[idx], p[idx], t) for p, t in runs[m]]  # one pass per run
            out[m] = {k: float(np.mean([s[k] for s in per_seed])) for k in CI_METRICS}
        return out

    point = {m: [metrics_at(y_true, p, t) for p, t in runs[m]] for m in names}
    reps = [seed_mean(idx) for idx in patient_bootstrap_indices(groups, replicates, seed)]
    lo, hi = 100 * (1 - level) / 2, 100 * (1 + level) / 2

    out = {"models": {}, "diffs": {}}
    for m in names:
        out["models"][m] = {}
        for k in CI_METRICS:
            values = [s[k] for s in point[m]]
            boot = np.array([r[m][k] for r in reps])
            out["models"][m][k] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)) if len(values) > 1 else float("nan"),
                "ci_low": float(np.nanpercentile(boot, lo)),
                "ci_high": float(np.nanpercentile(boot, hi)),
                "per_seed": values,
            }
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            out["diffs"][f"{a}-{b}"] = {}
            for k in CI_METRICS:
                boot = np.array([r[a][k] - r[b][k] for r in reps])
                out["diffs"][f"{a}-{b}"][k] = {
                    "mean": out["models"][a][k]["mean"] - out["models"][b][k]["mean"],
                    "ci_low": float(np.nanpercentile(boot, lo)),
                    "ci_high": float(np.nanpercentile(boot, hi)),
                }
    return out


def select_served_model(results: dict, sizes_mb: dict, min_recall_low: float, tie: float) -> tuple[str, str]:
    """ADR-0011 §4 (applied on HOLD-OUT results, before the test is opened). Returns (model, reason)."""
    models = results["models"]
    qualified = [m for m in models if models[m]["recall"]["ci_low"] >= min_recall_low]
    if not qualified:
        best = max(models, key=lambda m: models[m]["recall"]["ci_low"])
        return best, f"no candidate has recall CI low >= {min_recall_low}: highest recall CI low"
    top = max(models[m]["specificity"]["mean"] for m in qualified)
    close = [m for m in qualified if top - models[m]["specificity"]["mean"] < tie]
    chosen = min(close, key=lambda m: sizes_mb[m])
    reason = "highest hold-out specificity among R1-qualified" + (
        f" (tie within {tie}: smallest file)" if len(close) > 1 else ""
    )
    return chosen, reason
