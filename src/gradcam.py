"""Grad-CAM error analysis on the official test set (step 2.5, ADR-0014).

Usage (laptop CPU, no training):
    python -m src.gradcam
For the seed-42 run of each candidate (frozen threshold): Grad-CAM maps of every official-test image, heat
shares in the border band, the corners and the centre, compared between false alarms, correctly
rejected NORMAL and correctly detected PNEUMONIA images. Numbers go to MLflow and the report;
overlays (patient images) are written ONLY to the local, git-ignored artifacts/gradcam/ folder.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config
from src.evaluate import patient_bootstrap_indices
from src.tracking import configure, tracked_run
from src.utils.logging_setup import setup_logging

log = logging.getLogger(__name__)

GROUPS = ("false_alarm", "correct_normal", "correct_pneumonia")
REGIONS = ("border", "corners", "centre")


# ------------------------------------------------------------------------------------------- Grad-CAM
def target_layer(model) -> str:
    """The last 4-D, non-pooling layer before global average pooling (ADR-0014)."""
    names = [layer.name for layer in model.layers]
    gap = next(i for i, layer in enumerate(model.layers) if "GlobalAveragePooling" in type(layer).__name__)
    for layer in reversed(model.layers[:gap]):
        if len(layer.output.shape) == 4 and "Pooling" not in type(layer).__name__:
            return layer.name
    raise ValueError(f"no 4-D layer before global pooling in {names}")


def gradcam(model, images: np.ndarray, layer: str | None = None) -> np.ndarray:
    """Grad-CAM maps (N, H, W) at input size, each normalised to sum 1 (all-zero maps stay zero)."""
    import keras
    import tensorflow as tf

    layer = layer or target_layer(model)
    probe = keras.Model(model.inputs, [model.get_layer(layer).output, model.output])
    x = tf.convert_to_tensor(images, dtype=tf.float32)
    with tf.GradientTape() as tape:
        maps, prob = probe(x, training=False)
        score = tf.reduce_sum(prob[:, 0])  # samples do not interact (BatchNorm in inference mode)
    grads = tape.gradient(score, maps)
    weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)  # one weight per channel and image
    cam = tf.nn.relu(tf.reduce_sum(weights * maps, axis=-1))[..., None]
    cam = tf.image.resize(cam, images.shape[1:3], method="bilinear")[..., 0].numpy()
    total = cam.reshape(len(cam), -1).sum(axis=1)
    return cam / np.where(total > 0, total, 1.0)[:, None, None]


def region_masks(height: int, width: int, border: float, corner: float, centre: float) -> dict:
    """Boolean masks of the border band, the four corner squares and the central box."""
    yy, xx = np.mgrid[0:height, 0:width]
    bh, bw = round(border * height), round(border * width)
    ch, cw = round(corner * height), round(corner * width)
    mh, mw = round((1 - centre) / 2 * height), round((1 - centre) / 2 * width)
    border_mask = (yy < bh) | (yy >= height - bh) | (xx < bw) | (xx >= width - bw)
    corners = ((yy < ch) | (yy >= height - ch)) & ((xx < cw) | (xx >= width - cw))
    centre_mask = (yy >= mh) & (yy < height - mh) & (xx >= mw) & (xx < width - mw)
    return {"border": border_mask, "corners": corners, "centre": centre_mask}


def heat_shares(cams: np.ndarray, masks: dict) -> pd.DataFrame:
    """Share of each map's heat inside each region (rows = images)."""
    return pd.DataFrame({name: cams[:, m].sum(axis=1) for name, m in masks.items()})


# ------------------------------------------------------------------------------------------- models
def load_models(cfg: dict, seed: int) -> list[dict]:
    """Seed `seed` of each candidate: model, own config, frozen threshold; val re-prediction checked."""
    import mlflow

    from src import final_eval
    from src.data.dataset import load_splits

    configure(cfg)
    client = mlflow.MlflowClient()
    runs = final_eval.find_candidate_runs(client, cfg)
    val_all = load_splits(cfg).set_index("rel_path")
    out = []
    for stem, by_seed in runs.items():
        run = by_seed[seed]
        threshold = float(run.data.tags["threshold.frozen"])
        model = final_eval.load_run_model(client, run)
        rcfg = final_eval.run_config(client, run, cfg)
        val = final_eval.download_csv(client, run.info.run_id, "val_predictions.csv")
        prob = final_eval.predict(model, val_all.loc[val["rel_path"]].reset_index(), rcfg)
        gap = float(np.max(np.abs(prob - val["prob"].to_numpy())))
        if gap > cfg["final_eval"]["val_check_tolerance"]:
            raise RuntimeError(f"{stem} seed {seed}: re-predicted val differs by {gap:.2e}")
        out.append({"model": stem, "net": model, "rcfg": rcfg, "threshold": threshold})
        log.info("%s seed %d loaded (threshold %.4f, val gap %.1e)", stem, seed, threshold, gap)
    return out


def maps_for(candidate: dict, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(probabilities, Grad-CAM maps, the [0,1] input images) for every image of df, batch by batch."""
    from src.data.dataset import make_dataset

    probs, cams, images = [], [], []
    for x, _ in make_dataset(df, candidate["rcfg"], training=False, seed=0):
        x = x.numpy()
        probs.append(candidate["net"].predict(x, verbose=0).ravel())
        cams.append(gradcam(candidate["net"], x))
        images.append(x[..., 0])
    return np.concatenate(probs), np.concatenate(cams), np.concatenate(images)


# ------------------------------------------------------------------------------------------- analysis
def assign_groups(y: np.ndarray, prob: np.ndarray, threshold: float) -> np.ndarray:
    flagged = prob >= threshold
    return np.select(
        [(y == 0) & flagged, (y == 0) & ~flagged, (y == 1) & flagged],
        ["false_alarm", "correct_normal", "correct_pneumonia"],
        default="missed_pneumonia",
    )


def border_difference(shares: pd.DataFrame, replicates: int, seed: int, level: float) -> dict:
    """Mean border share of false alarms minus correctly rejected NORMAL, with a patient-bootstrap CI."""
    normal = shares[shares["group"].isin(["false_alarm", "correct_normal"])].reset_index(drop=True)
    is_fa = (normal["group"] == "false_alarm").to_numpy()
    border = normal["border"].to_numpy()

    def diff(idx):
        fa, ok = is_fa[idx], ~is_fa[idx]
        return border[idx][fa].mean() - border[idx][ok].mean() if fa.any() and ok.any() else np.nan

    point = diff(np.arange(len(normal)))
    boot = [diff(idx) for idx in patient_bootstrap_indices(normal["patient_id"], replicates, seed)]
    lo, hi = 100 * (1 - level) / 2, 100 * (1 + level) / 2
    return {
        "diff": float(point),
        "ci_low": float(np.nanpercentile(boot, lo)),
        "ci_high": float(np.nanpercentile(boot, hi)),
    }


def summarise(shares: pd.DataFrame, cfg: dict) -> dict:
    b = cfg["final_eval"]["bootstrap"]
    table = shares.groupby(["model", "group"])[list(REGIONS)].mean()
    table["n"] = shares.groupby(["model", "group"]).size()
    diffs = {
        m: border_difference(shares[shares["model"] == m], b["replicates"], b["seed"], b["level"])
        for m in dict.fromkeys(shares["model"])
    }
    normal_border = (
        shares[shares["group"].isin(["false_alarm", "correct_normal"])].groupby("model")["border"].mean()
    )
    custom = cfg["final_eval"]["candidates"][0]
    verdict = {
        "H9": sum(d["ci_low"] > 0 for d in diffs.values()) >= cfg["gradcam"]["predictions"]["min_models"],
        "H10": all(normal_border[custom] > normal_border[m] for m in normal_border.index if m != custom),
    }
    return {"table": table, "diffs": diffs, "normal_border": normal_border, "verdict": verdict}


def render_report(res: dict, cfg: dict) -> str:
    g = cfg["gradcam"]
    mark = {True: "✓ holds", False: "✗ does not hold"}
    lines = [
        "# Grad-CAM error analysis on the official test set (ADR-0014)",
        "",
        f"> {cfg['project']['disclaimer']} Seed {g['seed']} of each model, frozen thresholds. "
        "Heat share = part of the Grad-CAM map inside a region "
        f"(border band {g['border']:.0%}, corners {g['corner']:.0%}, "
        f"centre {g['centre']:.0%}×{g['centre']:.0%}). "
        "Overlays were written locally only; no image is committed or logged.",
        "",
        "## Predictions (written before any map)",
        "",
        f"- **H9** false alarms have a higher border share than correct NORMAL (CI > 0) for ≥ "
        f"{g['predictions']['min_models']} models: {mark[res['verdict']['H9']]}",
        f"- **H10** `{cfg['final_eval']['candidates'][0]}` has the highest border share on test NORMAL: "
        f"{mark[res['verdict']['H10']]}",
        "",
        "## Mean heat share by model and group",
        "",
        "| model | group | n | border | corners | centre |",
        "|---|---|---|---|---|---|",
    ]
    for (model, group), r in res["table"].iterrows():
        lines.append(
            f"| {model} | {group} | {int(r['n'])} | {r['border']:.3f} | "
            f"{r['corners']:.3f} | {r['centre']:.3f} |"
        )
    lines += [
        "",
        "## Border share: false alarms − correct NORMAL [95% patient-bootstrap CI]",
        "",
        "| model | difference | mean border share, all test NORMAL |",
        "|---|---|---|",
    ]
    for m, d in res["diffs"].items():
        lines.append(
            f"| {m} | {d['diff']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}] | "
            f"{res['normal_border'][m]:.3f} |"
        )
    lines += [
        "",
        "A map spread evenly over the image would give: border "
        f"{res['uniform']['border']:.3f}, corners {res['uniform']['corners']:.3f}, "
        f"centre {res['uniform']['centre']:.3f}.",
    ]
    return "\n".join(lines) + "\n"


def save_overlays(out: Path, model: str, df: pd.DataFrame, images, cams, n: int, seed: int) -> int:
    """Local-only overlays (patient images!) in a git-ignored folder: a sample of each group."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(seed)
    written = 0
    for group in GROUPS:
        idx = np.flatnonzero(df["group"].to_numpy() == group)
        folder = out / model / group
        folder.mkdir(parents=True, exist_ok=True)
        for k, i in enumerate(rng.permutation(idx)[:n]):
            fig, axes = plt.subplots(1, 2, figsize=(6, 3.2))
            axes[0].imshow(images[i], cmap="gray")
            axes[1].imshow(images[i], cmap="gray")
            axes[1].imshow(cams[i] / max(cams[i].max(), 1e-12), cmap="jet", alpha=0.4)
            for ax in axes:
                ax.axis("off")
            fig.suptitle(f"{model} | {group} | p={df['prob'].iloc[i]:.2f}", fontsize=8)
            fig.savefig(folder / f"{k:02d}.png", dpi=80, bbox_inches="tight")
            plt.close(fig)
            written += 1
    return written


def run_analysis(cfg: dict, candidates: list[dict]) -> tuple[dict, pd.DataFrame]:
    from src.data.dataset import load_splits

    g = cfg["gradcam"]
    splits = load_splits(cfg)
    df = splits[splits["split"] == g["split"]].sort_values("rel_path").reset_index(drop=True)
    overlay_dir = Path(cfg["paths"]["artifact_dir"]) / "gradcam"  # git-ignored (/artifacts/ and *.png)
    rows, masks = [], None
    for c in candidates:
        prob, cams, images = maps_for(c, df)
        masks = masks or region_masks(*cams.shape[1:], g["border"], g["corner"], g["centre"])
        part = df[["rel_path", "patient_id", "y"]].assign(model=c["model"], prob=prob)
        part["group"] = assign_groups(part["y"].to_numpy(), prob, c["threshold"])
        part = pd.concat([part, heat_shares(cams, masks)], axis=1)
        n = save_overlays(
            overlay_dir, c["model"], part, images, cams, g["overlays_per_group"], g["overlay_seed"]
        )
        log.info("%s: %d maps, %d local overlays", c["model"], len(df), n)
        rows.append(part)
    shares = pd.concat(rows, ignore_index=True)
    res = summarise(shares, cfg)
    total = masks["border"].size
    res["uniform"] = {r: float(m.sum() / total) for r, m in masks.items()}
    return res, shares


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/gradcam.yaml")
    args = parser.parse_args()
    os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
    cfg = load_config(args.config)
    setup_logging(cfg["logging"]["level"])
    candidates = load_models(cfg, cfg["gradcam"]["seed"])
    res, shares = run_analysis(cfg, candidates)
    text = render_report(res, cfg)

    out = Path(cfg["paths"]["artifact_dir"]) / "reports"
    out.mkdir(parents=True, exist_ok=True)
    (out / "gradcam.md").write_text(text)
    shares.drop(columns=["y"]).to_csv(out / "gradcam_shares.csv", index=False)  # numbers and file names only
    with tracked_run(
        cfg, args.config, run_type="analysis", run_name="gradcam", experiment=cfg["gradcam"]["experiment"]
    ):
        import mlflow

        metrics = {f"prediction.{k}": float(v) for k, v in res["verdict"].items()}
        for m, d in res["diffs"].items():
            metrics.update({f"{m}.border_diff.{k}": v for k, v in d.items()})
        for (m, group), r in res["table"].iterrows():
            metrics.update({f"{m}.{group}.{reg}": float(r[reg]) for reg in REGIONS})
        mlflow.log_metrics({k: v for k, v in metrics.items() if v == v})
        mlflow.log_artifact(str(out / "gradcam.md"))
        mlflow.log_artifact(str(out / "gradcam_shares.csv"))
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
