"""Exploratory data analysis (EDA) of the raw dataset, from the inventory.

Produces plots and a short Markdown summary in <artifact_dir>/eda/:
    class_counts.png   images per split and class
    samples.png        example X-rays (train split only)
    sizes.png          image width vs height
    intensity.png      mean brightness per image, by class (train split only)
    eda_summary.md     tables: counts, imbalance ratio, colour modes, size stats

Rule: the TEST split is only counted. We never look at its images or statistics here,
so nothing about the test set can influence later choices.

Usage:
    python -m src.data.inventory        # first: builds data/interim/inventory.csv
    python -m src.data.eda [--config configs/base.yaml]
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files, no window (works on Colab, laptop and CI)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from src.config import load_config  # noqa: E402
from src.utils.logging_setup import setup_logging  # noqa: E402

log = logging.getLogger(__name__)

# Categorical slots 1 and 2 of the validated dataviz palette (colourblind-safe pair).
CLASS_COLORS = {"NORMAL": "#2a78d6", "PNEUMONIA": "#eb6834"}
TEXT, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SPLIT_ORDER = ["train", "val", "test"]

plt.rcParams.update(
    {
        "figure.facecolor": "#fcfcfb",
        "axes.facecolor": "#fcfcfb",
        "axes.edgecolor": GRID,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "axes.axisbelow": True,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
    }
)


def load_images_table(cfg: dict) -> pd.DataFrame:
    """Real images of the single copy we use (see config data.raw_copy)."""
    inv_path = Path(cfg["paths"]["data_dir"]) / "interim" / "inventory.csv"
    if not inv_path.is_file():
        raise SystemExit(f"{inv_path} not found: run `python -m src.data.inventory` first.")
    inv = pd.read_csv(inv_path)
    images = inv[~inv["is_macos_junk"] & inv["width"].notna()]
    copy = cfg["data"]["raw_copy"]
    chosen = images[images["copy"] == copy].copy()
    if chosen.empty:
        raise SystemExit(
            f"No images for data.raw_copy={copy!r}; available: {sorted(images['copy'].unique())}"
        )
    chosen["path"] = [Path(cfg["paths"]["raw_dir"]) / p for p in chosen["rel_path"]]
    return chosen


def plot_class_counts(df: pd.DataFrame, labels: list[str], out: Path) -> pd.DataFrame:
    counts = (
        df.pivot_table(index="split", columns="label", values="md5", aggfunc="count", fill_value=0)
        .reindex(SPLIT_ORDER)
        .reindex(columns=labels)
    )
    fig, ax = plt.subplots(figsize=(7, 4))
    x, width = np.arange(len(counts)), 0.38
    for i, label in enumerate(labels):
        bars = ax.bar(
            x + (i - 0.5) * width, counts[label], width - 0.03, color=CLASS_COLORS[label], label=label
        )
        ax.bar_label(bars, padding=2, color=TEXT, fontsize=9)
    ax.set_xticks(x, [f"{s}\n(total {counts.loc[s].sum()})" for s in counts.index])
    ax.set_ylabel("Number of images")
    ax.set_title("Images per official split and class")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "class_counts.png", dpi=150)
    plt.close(fig)
    return counts


def plot_samples(df: pd.DataFrame, labels: list[str], out: Path, seed: int, per_class: int = 6) -> None:
    train = df[df["split"] == "train"]
    fig, axes = plt.subplots(len(labels), per_class, figsize=(2.1 * per_class, 2.4 * len(labels)))
    for r, label in enumerate(labels):
        picks = train[train["label"] == label].sample(per_class, random_state=seed)
        for c, (_, row) in enumerate(picks.iterrows()):
            ax = axes[r, c]
            with Image.open(row["path"]) as img:
                ax.imshow(img.convert("L"), cmap="gray")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color(CLASS_COLORS[label])
                spine.set_linewidth(2)
            ax.set_title(f"{label}\n{row['width']:.0f}x{row['height']:.0f}", fontsize=8, color=TEXT)
    fig.suptitle("Random train images (border colour = class)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "samples.png", dpi=120)
    plt.close(fig)


def plot_sizes(df: pd.DataFrame, labels: list[str], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    for label in labels:
        sub = df[df["label"] == label]
        ax.scatter(
            sub["width"],
            sub["height"],
            s=8,
            alpha=0.35,
            color=CLASS_COLORS[label],
            label=f"{label} (n={len(sub)})",
            edgecolors="none",
        )
    ax.set_xlabel("Width (pixels)")
    ax.set_ylabel("Height (pixels)")
    ax.set_title("Image sizes vary a lot (all splits)")
    ax.legend(frameon=False, markerscale=2)
    fig.tight_layout()
    fig.savefig(out / "sizes.png", dpi=150)
    plt.close(fig)


def image_brightness(path: Path) -> tuple[float, float]:
    """Mean and std of grey levels (0-255) on a 256-px thumbnail (fast, enough for statistics)."""
    with Image.open(path) as img:
        img = img.convert("L")
        img.thumbnail((256, 256))
        arr = np.asarray(img, dtype=np.float32)
    return float(arr.mean()), float(arr.std())


def plot_intensity(df: pd.DataFrame, labels: list[str], out: Path) -> pd.DataFrame:
    train = df[df["split"] == "train"].copy()
    stats = [image_brightness(p) for p in train["path"]]
    train["mean_intensity"] = [s[0] for s in stats]
    train["contrast_std"] = [s[1] for s in stats]
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(0, 255, 52)
    for label in labels:
        values = train.loc[train["label"] == label, "mean_intensity"]
        ax.hist(
            values,
            bins=bins,
            density=True,
            histtype="step",
            linewidth=2,
            color=CLASS_COLORS[label],
            label=f"{label} (median {values.median():.0f})",
        )
    ax.set_xlabel("Mean grey level of the image (0 = black, 255 = white)")
    ax.set_ylabel("Share of images (density)")
    ax.set_title("Brightness per image, train split")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "intensity.png", dpi=150)
    plt.close(fig)
    return train.groupby("label")[["mean_intensity", "contrast_std"]].describe().round(1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    setup_logging(cfg["logging"]["level"])
    labels = cfg["data"]["class_names"]
    out = Path(cfg["paths"]["artifact_dir"]) / "eda"
    out.mkdir(parents=True, exist_ok=True)

    df = load_images_table(cfg)
    log.info("Using copy %r: %d images", cfg["data"]["raw_copy"], len(df))

    counts = plot_class_counts(df, labels, out)
    plot_samples(df, labels, out, seed=cfg["seed"])
    plot_sizes(df, labels, out)
    log.info("Computing brightness on %d train images ...", int((df["split"] == "train").sum()))
    intensity = plot_intensity(df, labels, out)

    counts_total = counts.copy()
    counts_total.loc["all"] = counts.sum()
    counts_total["pneumonia_per_normal"] = (counts_total["PNEUMONIA"] / counts_total["NORMAL"]).round(2)
    sizes = df[["width", "height"]].describe().round(0)
    modes = df.groupby(["split", "mode"]).size().unstack(fill_value=0)

    def block(title: str, table: pd.DataFrame) -> str:
        return f"## {title}\n\n```\n{table.to_string()}\n```"

    summary = "\n\n".join(
        [
            "# EDA summary (generated by `python -m src.data.eda`)",
            "> Educational project, not a medical device. Test split: counts only.",
            block("Images per split and class", counts_total),
            block("Colour modes (L = grayscale, RGB = 3 channels)", modes),
            block("Image sizes (pixels, all splits)", sizes),
            block("Brightness, train split", intensity),
        ]
    )
    (out / "eda_summary.md").write_text(summary + "\n")
    print(summary)
    log.info("Plots and summary written to %s", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
