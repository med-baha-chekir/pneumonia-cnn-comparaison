"""G6 report figures (French labels, for the slides). Charts only: no patient image is ever drawn here.

Usage (laptop, .env loaded for MLflow):
    python -m src.report.figures
Writes vector figures to docs/figures/*.svg (versioned) and PNG copies to <artifact_dir>/figures/ (for Canva).
Every number comes from the versioned reports in docs/results/, the configs, or the logged MLflow runs.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

from src.config import load_config

# One colour per model in EVERY figure (dataviz reference palette, first three categorical slots).
MODELS = {
    "custom_cnn_v2": ("CNN personnalisé", "#257de0"),
    "mobilenetv2": ("MobileNetV2", "#f47230"),
    "densenet121": ("DenseNet121", "#00b894"),
}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
CI_ROW = re.compile(r"([\d.]+)(?: ± [\d.]+)? \[([\d.]+), ([\d.]+)\]")


# ------------------------------------------------------------------------------------------ data readers
def parse_table(md: str, first_col: str) -> dict[str, list[str]]:
    """{row name: cells} of the first markdown table whose header starts with `first_col`."""
    rows, inside = {}, False
    for line in md.splitlines():
        if line.startswith(f"| {first_col} "):
            inside = True
            continue
        if inside:
            if not line.startswith("|"):
                break
            cells = [c.strip() for c in line.strip("|").split("|")]
            if set(cells[0]) <= {"-"}:
                continue
            rows[cells[0]] = cells[1:]
    return rows


def ci(cell: str) -> tuple[float, float, float]:
    m = CI_ROW.search(cell)
    if not m:
        raise ValueError(f"no 'value [low, high]' in {cell!r}")
    return float(m.group(1)), float(m.group(2)), float(m.group(3))


def results(results_dir: Path) -> dict:
    """{condition: {model: {"recall": (m, lo, hi), "specificity": (m, lo, hi)}}} from docs/results/."""
    out = {}
    for split, label in (("holdout", "Hold-out\n(seuil val)"), ("test", "Test officiel\n(seuil val)")):
        rows = parse_table((results_dir / f"final_eval_{split}.md").read_text(encoding="utf-8"), "model")
        # columns after the model name: threshold, recall, specificity, ...
        out[label] = {m: {"recall": ci(rows[m][1]), "specificity": ci(rows[m][2])} for m in MODELS}
    g5 = parse_table((results_dir / "g5_final.md").read_text(encoding="utf-8"), "model @ threshold")
    for tag, label in (("val", "Target-final\n(seuil val)"), ("dev", "Target-final\n(seuil recalibré)")):
        out[label] = {
            m: {"recall": ci(g5[f"{m} @{tag}"][0]), "specificity": ci(g5[f"{m} @{tag}"][1])} for m in MODELS
        }
    return out


def served_confusions(results_dir: Path) -> dict:
    """Served-model confusion counts on target-final, from the G5 report (rates x class sizes)."""
    md = (results_dir / "g5_final.md").read_text(encoding="utf-8")
    n_normal = int(re.search(r"(\d+) NORMAL", md).group(1))
    n_pneu = int(re.search(r"(\d+) PNEUMONIA", md).group(1))
    rows = parse_table(md, "|")  # header row: "| | threshold | ..."
    out = {}
    for key, label in (("(A)", "(A) seuil validation"), ("(B)", "(B) seuil recalibré (retenu)")):
        name = next(r for r in rows if r.startswith(key) and "−" not in r)
        threshold, recall, spec = float(rows[name][0]), ci(rows[name][1])[0], ci(rows[name][2])[0]
        tp, tn = recall * n_pneu, spec * n_normal
        if abs(tp - round(tp)) > 0.2 or abs(tn - round(tn)) > 0.2:
            raise ValueError("rounded rates do not give whole counts")
        tp, tn = round(tp), round(tn)
        out[label] = {"threshold": threshold, "tp": tp, "fn": n_pneu - tp, "tn": tn, "fp": n_normal - tn}
    return out


METRICS = ("Rappel", "Spécificité", "Précision", "F1", "ROC-AUC", "PR-AUC")
# Targets fixed before training (R1–R3, configs/final_eval.yaml) for the columns that have one.
TARGET_COLUMNS = {"Rappel": "recall", "Spécificité": "specificity", "ROC-AUC": "roc_auc"}


def summary_rows(results_dir: Path) -> dict:
    """{block: {model: [6 means in METRICS order]}}: hold-out, official test, target-final (recalibrated)."""

    def mean(cell: str) -> float:
        return float(cell.split()[0])

    out = {}
    for split, label in (
        ("holdout", "Hold-out (688 radios, même source), seuil fixé sur la validation"),
        ("test", "Test officiel (618 radios, nouvelle collecte), seuil fixé sur la validation"),
    ):
        rows = parse_table((results_dir / f"final_eval_{split}.md").read_text(encoding="utf-8"), "model")
        # columns after the model name: threshold, recall, specificity, precision, f1, roc_auc, pr_auc
        out[label] = {m: [mean(c) for c in rows[m][1:7]] for m in MODELS}
    g5 = parse_table((results_dir / "g5_final.md").read_text(encoding="utf-8"), "model @ threshold")
    label = "Target-final (307 radios jamais utilisées), seuil recalibré sur target-dev"
    out[label] = {m: [mean(c) for c in g5[f"{m} @dev"][0:6]] for m in MODELS}
    return out


def histories(cfg: dict) -> dict:
    """{model: {"val_auc": [...], "val_loss": [...]}} of the seed-42 official runs (MLflow)."""
    import mlflow

    from src.tracking import configure

    configure(cfg)
    client = mlflow.MlflowClient()
    exp = client.get_experiment_by_name(cfg["tracking"]["experiment"])
    out = {}
    for stem in MODELS:
        runs = client.search_runs(
            [exp.experiment_id],
            filter_string=(
                f"tags.config_stem = '{stem}' and tags.run_type = 'official' and params.seed = '42'"
            ),
        )
        runs = [r for r in runs if r.info.status == "FINISHED" and r.data.tags.get("superseded") != "true"]
        if len(runs) != 1:
            raise RuntimeError(f"{stem}: expected one finished seed-42 run, found {len(runs)}")
        rid = runs[0].info.run_id
        out[stem] = {
            k: [m.value for m in sorted(client.get_metric_history(rid, k), key=lambda m: m.step)]
            for k in ("val_auc", "val_loss")
        }
    return out


def parameter_table() -> list[dict]:
    """Parameters per model and stage, counted on the built models (no ImageNet download: weights=None)."""
    from src.models.transfer import trainable_params, unfreeze_from
    from src.train import build_model

    rows = []
    for stem in MODELS:
        cfg = load_config(f"configs/{stem}.yaml", ["model.weights=null"] if stem != "custom_cnn_v2" else [])
        model = build_model(cfg)
        row = {"model": stem, "total": int(model.count_params()), "trainable_fe": trainable_params(model)}
        if "unfreeze_from" in cfg["model"]:
            unfreeze_from(model, cfg["model"]["unfreeze_from"])
            row["trainable_ft"] = trainable_params(model)
        rows.append(row)
    return rows


# -------------------------------------------------------------------------------------------- drawing
def _style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": TEXT,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "svg.fonttype": "none",  # text stays text in the SVG (editable, no raster)
            "svg.hashsalt": "pneumonia-g6",  # fixed ids: re-running gives identical files
        }
    )
    return plt


def fig_training(hist: dict, fe_epochs: int):
    plt = _style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for key, ax, title in (
        ("val_auc", axes[0], "ROC-AUC (validation)"),
        ("val_loss", axes[1], "Perte (validation)"),
    ):
        for stem, (name, colour) in MODELS.items():
            y = hist[stem][key]
            ax.plot(range(1, len(y) + 1), y, color=colour, linewidth=2, label=name)
        ax.axvline(fe_epochs + 0.5, color=MUTED, linestyle="--", linewidth=1)
        ax.set_title(title, loc="left", color=TEXT, fontsize=12)
        ax.set_xlabel("Époque")
    axes[0].set_ylim(0.5, 1.005)
    axes[0].text(
        fe_epochs + 0.8, 0.53, "début du fine-tuning\n(modèles pré-entraînés)", color=MUTED, fontsize=9
    )
    axes[0].annotate(
        "instabilité BatchNorm\nau départ (F21–F22)",
        xy=(3, hist["custom_cnn_v2"]["val_auc"][2]),
        xytext=(5.5, 0.62),
        color=MUTED,
        fontsize=9,
        arrowprops={"arrowstyle": "->", "color": MUTED},
    )
    axes[1].set_yscale("log")  # one early spike of the custom CNN would flatten every other curve
    axes[1].set_title("Perte (validation, échelle log)", loc="left", color=TEXT, fontsize=12)
    axes[1].legend(frameon=False, loc="upper right")
    fig.suptitle("Courbes d'apprentissage (graine 42)", x=0.01, ha="left", color=TEXT, fontsize=14)
    fig.tight_layout()
    return fig


def fig_results(res: dict, targets: dict):
    plt = _style()
    conditions = list(res)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for ax, metric, title, target in (
        (axes[0], "recall", "Rappel (PNEUMONIA détectées)", targets["recall"]),
        (axes[1], "specificity", "Spécificité (NORMAL bien reconnues)", targets["specificity"]),
    ):
        for i, stem in enumerate(MODELS):
            name, colour = MODELS[stem]
            xs = np.arange(len(conditions)) + (i - 1) * 0.22
            m = np.array([res[c][stem][metric][0] for c in conditions])
            lo = np.array([res[c][stem][metric][1] for c in conditions])
            hi = np.array([res[c][stem][metric][2] for c in conditions])
            ax.errorbar(
                xs,
                m,
                yerr=[m - lo, hi - m],
                fmt="o",
                color=colour,
                markersize=8,
                capsize=3,
                linewidth=1.5,
                label=name,
                markeredgecolor="white",
                markeredgewidth=1.5,
            )
        ax.axhline(target, color=TEXT, linestyle=":", linewidth=1.2)
        ax.text(-0.45, target, f"objectif {target:.2f}", color=TEXT, fontsize=9, va="bottom", ha="left")
        ax.set_xticks(range(len(conditions)), conditions, fontsize=9)
        ax.set_title(title, loc="left", color=TEXT, fontsize=12)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylim(0.9, 1.005)
    axes[1].set_ylim(0.3, 1.02)
    axes[1].legend(frameon=False, loc="lower left", fontsize=9)
    fig.suptitle(
        "Performances (moyenne de 3 graines, IC 95 % bootstrap par patient)",
        x=0.01,
        ha="left",
        color=TEXT,
        fontsize=14,
    )
    fig.tight_layout()
    return fig


def fig_confusions(conf: dict):
    plt = _style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, (label, c) in zip(axes, conf.items(), strict=True):
        cells = [[("VN", c["tn"]), ("FP", c["fp"])], [("FN", c["fn"]), ("VP", c["tp"])]]
        for r in range(2):
            for k in range(2):
                tag, n = cells[r][k]
                good = tag in ("VN", "VP")
                ax.add_patch(plt.Rectangle((k, 1 - r), 0.96, 0.96, color="#d9efe9" if good else "#fde3d6"))
                ax.text(k + 0.48, 1.48 - r, f"{n}", ha="center", va="center", fontsize=22, color=TEXT)
                ax.text(k + 0.48, 1.2 - r, tag, ha="center", va="center", fontsize=10, color=MUTED)
        ax.set_xlim(-0.05, 2.0)
        ax.set_ylim(-0.05, 2.0)
        ax.set_xticks([0.48, 1.48], ["prédit NORMAL", "prédit PNEUMONIA"])
        ax.set_yticks([1.48, 0.48], ["réel NORMAL", "réel PNEUMONIA"])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        threshold = f"{c['threshold']:.4f}".replace(".", ",")  # French decimal comma, like the slides
        ax.set_title(f"{label}\nseuil {threshold}", loc="left", color=TEXT, fontsize=11)
    fig.suptitle(
        "Modèle retenu (DenseNet121, graine 42) sur target-final", x=0.01, ha="left", color=TEXT, fontsize=14
    )
    fig.tight_layout()
    return fig


def fig_summary_table(rows: dict, targets: dict):
    """Recap table for the slides (Projet.pdf asks for tables): 3 blocks x 3 models x 6 metrics, means only.

    Red cell + ✗ = below a target fixed before training; bold = best value of its block and column.
    """
    plt = _style()
    from matplotlib.patches import Rectangle

    name_w, col_w, row_h = 3.4, 1.55, 1.0
    width = name_w + col_w * len(METRICS)
    n_rows = 1 + sum(1 + len(block) for block in rows.values())
    fig, ax = plt.subplots(figsize=(13, 0.43 * n_rows + 0.9))
    ax.set_xlim(0, width)
    ax.set_ylim(n_rows * row_h + 0.05, -0.05)  # row 0 at the top
    ax.axis("off")
    ax.grid(False)

    def cell_x(j: int) -> float:
        return name_w + col_w * j + col_w / 2

    y = 0.0
    for j, metric in enumerate(METRICS):
        ax.text(cell_x(j), y + 0.5, metric, ha="center", va="center", fontsize=12, color=TEXT, weight="bold")
    ax.plot([0, width], [y + row_h, y + row_h], color=TEXT, lw=1.2)
    y += row_h
    for block, models in rows.items():
        ax.add_patch(Rectangle((0, y), width, row_h, facecolor="#f2f2f2", lw=0))
        ax.text(0.1, y + 0.5, block, ha="left", va="center", fontsize=11, color=TEXT, style="italic")
        y += row_h
        # best on the SHOWN (3-decimal) values, so equal-looking numbers are both bold
        best = [max(float(f"{values[j]:.3f}") for values in models.values()) for j in range(len(METRICS))]
        for stem, values in models.items():
            name, colour = MODELS[stem]
            ax.plot(0.25, y + 0.5, "o", color=colour, markersize=11)  # a marker stays round (unequal axes)
            ax.text(0.5, y + 0.5, name, ha="left", va="center", fontsize=12, color=TEXT)
            for j, (metric, v) in enumerate(zip(METRICS, values, strict=True)):
                key = TARGET_COLUMNS.get(metric)
                missed = key is not None and v < targets[key]
                if missed:
                    ax.add_patch(
                        Rectangle((name_w + col_w * j + 0.06, y + 0.08), col_w - 0.12, row_h - 0.16,
                                  facecolor="#fde3d6", lw=0)
                    )  # fmt: skip
                text = f"{v:.3f}".replace(".", ",") + (" ✗" if missed else "")
                ax.text(
                    cell_x(j), y + 0.5, text, ha="center", va="center", fontsize=12, color=TEXT,
                    weight="bold" if float(f"{v:.3f}") == best[j] else "normal",
                )  # fmt: skip
            ax.plot([0, width], [y + row_h, y + row_h], color=GRID, lw=0.8)
            y += row_h
    t = {k: f"{v:.2f}".replace(".", ",") for k, v in targets.items()}  # French decimal comma
    title = "Tableau récapitulatif (moyenne de 3 graines : 42, 43, 44)"
    fig.suptitle(title, x=0.01, ha="left", color=TEXT, fontsize=14)
    fig.text(
        0.01,
        0.01,
        f"✗ case rouge = objectif fixé avant l'entraînement non atteint (rappel ≥ {t['recall']}, "
        f"spécificité ≥ {t['specificity']}, ROC-AUC ≥ {t['roc_auc']}) · gras = meilleur du bloc\n"
        "Accuracy non montrée seule (base déséquilibrée) · intervalles de confiance 95 % dans docs/results/",
        ha="left",
        va="bottom",
        fontsize=9,
        color=MUTED,
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return fig


def _side(res: int) -> float:
    """Square size grows with the spatial resolution (log scale): 224 px -> 2.6, 7 px -> 1.15."""
    return 1.15 + 1.45 * np.log2(res / 7) / np.log2(224 / 7)


# Layer-type colours for the architecture diagrams (a classic CNN schematic, not a data chart).
LAYER = {
    "input": ("#8e5bb5", "white"),
    "prep": ("#d9d9d9", TEXT),
    "conv": ("#3b7dd8", "white"),
    "pool": ("#f5d354", TEXT),
}
ARROW, DENSE, OUT = "#2fbf71", ("#f6c9c9", "#c0504d"), ("#cdeccd", "#3a9a5b")


def architecture_layers(stem: str, cfg: dict) -> tuple[list[dict], int, str]:
    """(layers, GAP width, group label) for one model; channels and resolutions follow the Keras models."""
    L = lambda kind, text, res, ch, n=3, ft=False: {  # noqa: E731
        "kind": kind,
        "text": text,
        "res": res,
        "shape": f"{res}×{res}×{ch}",
        "n": n,
        "ft": ft,
    }
    layers = [L("input", "Entrée\nradio", 224, 1, n=1)]
    if stem == "custom_cnn_v2":
        res = 224
        for f in cfg["model"]["filters"]:
            layers.append(L("conv", "Conv 3×3\n+ BN\n+ ReLU\n× 2", res, f))
            res //= 2
            layers.append(L("pool", "Max\nPool", res, f, n=2))
        return layers, cfg["model"]["filters"][-1], "4 blocs convolution + pooling (appris de zéro)"
    layers.append(L("prep", "Gris → RGB\n+ norm.\nImageNet", 224, 3, n=1))
    if stem == "mobilenetv2":
        layers += [
            L("conv", "Conv 3×3\npas 2", 112, 32, n=2),
            L("conv", "Inverted\nresidual\n× 3", 56, 24),
            L("conv", "Inverted\nresidual\n× 3", 28, 32),
            L("conv", "Inverted\nresidual\n× 7", 14, 96),
            L("conv", "Inverted\nresidual\n× 4", 7, 320, ft=True),
            L("conv", "Conv\n1×1", 7, 1280, n=2, ft=True),
        ]
        return layers, 1280, "Base MobileNetV2 pré-entraînée (ImageNet), 17 blocs « inverted residual »"
    layers += [
        L("conv", "Conv 7×7\n+ Max\nPool", 56, 64, n=2),
        L("conv", "Bloc\ndense 1\n6 couches", 56, 256),
        L("pool", "Transi-\ntion", 28, 128, n=2),
        L("conv", "Bloc\ndense 2\n12 couches", 28, 512),
        L("pool", "Transi-\ntion", 14, 256, n=2),
        L("conv", "Bloc\ndense 3\n24 couches", 14, 1024),
        L("pool", "Transi-\ntion", 7, 512, n=2),
        L("conv", "Bloc\ndense 4\n16 couches", 7, 1024, ft=True),
    ]
    return layers, 1024, "Base DenseNet121 pré-entraînée (ImageNet), blocs denses + transitions"


def fig_architecture(stem: str, cfg: dict):
    """Stacked-layer schematic of one model: input → conv/pool stacks → dense head → output."""
    plt = _style()
    from matplotlib.patches import Circle, FancyArrow, Rectangle

    name, _ = MODELS[stem]
    head = cfg["model"]
    layers, gap_width, group = architecture_layers(stem, cfg)
    d, gap = 0.16, 0.75  # stack offset, space for an arrow
    fig, ax = plt.subplots()
    x, spans, low, high = 0.0, [], 0.0, 0.0

    def arrow(x0):
        ax.add_patch(
            FancyArrow(
                x0 + 0.12,
                0,
                gap - 0.3,
                0,
                width=0.16,
                head_width=0.42,
                head_length=0.18,
                length_includes_head=True,
                color=ARROW,
                lw=0,
            )
        )

    for lay in layers:
        s, n = _side(lay["res"]), lay["n"]
        face, ink = LAYER[lay["kind"]]
        for k in range(n):
            ax.add_patch(
                Rectangle(
                    (x + k * d, -s / 2 + (n - 1) * d / 2 - k * d),
                    s,
                    s,
                    facecolor=face,
                    edgecolor="#2b2b2b",
                    lw=0.8,
                )
            )
        cx, bottom = x + (n - 1) * d + s / 2, -s / 2 - (n - 1) * d / 2
        ax.text(
            cx,
            0 - (n - 1) * d / 2,
            lay["text"],
            ha="center",
            va="center",
            fontsize=8.5 if s > 1.4 else 7.5,
            color=ink,
        )
        ax.text(cx, bottom - 0.28, lay["shape"], ha="center", va="top", fontsize=8, color=MUTED)
        top = s / 2 + (n - 1) * d / 2
        if lay["ft"]:
            ax.text(
                x + (s + (n - 1) * d) / 2,
                top + 0.15,
                "dégelé au\nfine-tuning",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#c0504d",
                style="italic",
            )
        low, high = min(low, bottom - 0.6), max(high, top + 0.7)
        spans.append((x, x + s + (n - 1) * d))
        x = spans[-1][1]
        arrow(x)
        x += gap

    # Dense head: GAP vector -> Dense (dropout around it) -> 1 sigmoid output, every pair connected.
    r, step = 0.17, 0.5
    cols = [
        (x + 0.3, 6, ("#e9e9e9", "#8a8a8a"), f"GAP\n{gap_width}"),
        (x + 1.6, 6, DENSE, f"Dense {head['dense_units']}\nReLU\n+ Dropout {head['dropout']}"),
        (x + 2.9, 1, OUT, "Dense 1\nsigmoïde"),
    ]
    ys = [[(j - (m - 1) / 2) * step for j in range(m)] for _, m, _, _ in cols]
    for (xa, _, _, _), ya, (xb, _, _, _), yb in zip(cols, ys, cols[1:], ys[1:], strict=False):
        for y1 in ya:
            for y2 in yb:
                ax.plot([xa + r, xb - r], [y1, y2], color="#3a3a3a", lw=0.5, zorder=1)
    for (cxc, _, (face, edge), label), yc in zip(cols, ys, strict=True):
        for y in yc:
            ax.add_patch(Circle((cxc, y), r, facecolor=face, edgecolor=edge, lw=1, zorder=2))
        ax.text(cxc, min(yc) - r - 0.28, label, ha="center", va="top", fontsize=8, color=MUTED)
    out_x = cols[-1][0]
    ax.annotate(
        "",
        xy=(out_x + 0.75, 0),
        xytext=(out_x + r, 0),
        arrowprops={"arrowstyle": "-|>", "color": TEXT, "lw": 1},
    )
    ax.text(out_x + 0.82, 0, "P(pneumonie)", ha="left", va="center", fontsize=9, color=TEXT)
    right = out_x + 2.3

    # Brackets under the drawing, like a textbook schematic.
    yb = low - 0.75
    groups = [
        (spans[0][0], spans[0][1], "Entrée"),
        (spans[1][0], spans[-1][1], group),
        (cols[0][0] - r, cols[1][0] + r, "Tête dense\n(classification)"),
        (out_x - r - 0.1, right - 0.2, "Sortie"),
    ]
    for a, b, label in groups:
        ax.plot([a, a, b, b], [yb + 0.15, yb, yb, yb + 0.15], color=MUTED, lw=0.9)
        ax.text((a + b) / 2, yb - 0.15, label, ha="center", va="top", fontsize=9, color=TEXT)

    ax.set_xlim(-0.3, right)
    ax.set_ylim(yb - 0.9, high + 0.3)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.grid(False)
    ax.set_title(name, loc="left", color=TEXT, fontsize=14)
    w, h = right + 0.3, high - yb + 1.2
    fig.set_size_inches(w * 0.62, h * 0.62 + 0.4)
    fig.tight_layout()
    return fig


def save(fig, stem: str, svg_dir: Path, png_dir: Path) -> None:
    svg_dir.mkdir(parents=True, exist_ok=True)
    png_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(svg_dir / f"{stem}.svg", metadata={"Date": None})  # no timestamp: same input, same file
    fig.savefig(png_dir / f"{stem}.png", dpi=200)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/generalisation.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    results_dir, svg_dir = Path("docs/results"), Path("docs/figures")
    png_dir = Path(cfg["paths"]["artifact_dir"]) / "figures"

    fe_epochs = load_config("configs/mobilenetv2.yaml")["training"]["epochs"]
    save(fig_training(histories(cfg), fe_epochs), "courbes_apprentissage", svg_dir, png_dir)
    save(fig_results(results(results_dir), cfg["final_eval"]["targets"]), "performances", svg_dir, png_dir)
    save(fig_confusions(served_confusions(results_dir)), "confusion_modele_retenu", svg_dir, png_dir)
    save(
        fig_summary_table(summary_rows(results_dir), cfg["final_eval"]["targets"]),
        "tableau_recapitulatif",
        svg_dir,
        png_dir,
    )
    for stem in MODELS:
        save(
            fig_architecture(stem, load_config(f"configs/{stem}.yaml")),
            f"architecture_{stem}",
            svg_dir,
            png_dir,
        )
    params = parameter_table()
    (svg_dir / "parametres.json").write_text(json.dumps(params, indent=1) + "\n")
    print(json.dumps(params, indent=1))
    print(f"figures: {svg_dir}/*.svg and {png_dir}/*.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
