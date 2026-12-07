"""Diagnosis of the test-set shift (F28, ADR-0012): image metadata, domain shift, errors, near-duplicates.

Usage (laptop, no GPU, no training):
    python -m src.diagnose_shift
Reads every kept image of splits.csv (header, compression tables and a 256x256 grey copy) and the test
predictions already logged by the final evaluation (MLflow `pneumonia-eval`). No model, threshold or decision
changes; no X-ray image is saved or logged: only numbers, tables and distribution plots.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import load_config
from src.tracking import configure, tracked_run
from src.utils.logging_setup import setup_logging

log = logging.getLogger(__name__)

# Standard IJG (libjpeg) luminance table at quality 50: the reference to estimate a file's JPEG quality.
IJG_LUMINANCE = np.array(
    [16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56]
    + [14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92]
    + [49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99],
    dtype=float,
)
COMPARED = ("train", "test")


# ------------------------------------------------------------------------------------------- per image
def jpeg_quality(img: Image.Image) -> float:
    """Estimated libjpeg quality (1-100) from the luminance quantisation table; NaN if not a JPEG."""
    tables = getattr(img, "quantization", None)
    if not tables:
        return float("nan")
    scale = 100.0 * np.sum(tables[0]) / IJG_LUMINANCE.sum()  # libjpeg: table = std * scale / 100
    quality = (200.0 - scale) / 2.0 if scale <= 100 else 5000.0 / scale
    return float(np.clip(quality, 1, 100))


def dhash(grey: Image.Image, size: int = 8) -> int:
    """Difference hash: 64 bits saying whether each pixel is brighter than its right neighbour (9x8 copy)."""
    small = np.asarray(grey.resize((size + 1, size), Image.Resampling.LANCZOS), dtype=np.int16)
    bits = (small[:, 1:] > small[:, :-1]).ravel()
    return int(sum(1 << i for i, b in enumerate(bits) if b))


def image_features(path: str | Path, thumbnail: int = 256) -> dict:
    """Metadata and grey-level statistics of one image (the pixels are only read, never stored)."""
    path = Path(path)
    with Image.open(path) as img:
        width, height = img.size
        mode, quality = img.mode, jpeg_quality(img)
        img.draft("L", (thumbnail, thumbnail))  # JPEG: decode at reduced size, much faster
        grey = img.convert("L")
    grey = grey.resize((thumbnail, thumbnail), Image.Resampling.BILINEAR)
    pixels = np.asarray(grey, dtype=np.float32)
    return {
        "bytes": path.stat().st_size,
        "width": width,
        "height": height,
        "megapixels": width * height / 1e6,
        "aspect": width / height,
        "mode": mode,
        "jpeg_quality": quality,
        "mean_grey": float(pixels.mean()),
        "std_grey": float(pixels.std()),
        "dhash": dhash(grey),
        "thumb32": unit_thumbnail(grey),
    }


def unit_thumbnail(grey: Image.Image, size: int = 32) -> np.ndarray:
    """32x32 grey copy, centred and scaled to length 1: the dot product of two = their pixel correlation."""
    t = np.asarray(grey.resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32).ravel()
    t = t - t.mean()
    return t / (np.linalg.norm(t) + 1e-6)


def features_table(df: pd.DataFrame, thumbnail: int = 256) -> pd.DataFrame:
    rows = []
    for i, path in enumerate(df["path"], 1):
        rows.append(image_features(path, thumbnail))
        if i % 1000 == 0:
            log.info("features: %d / %d images", i, len(df))
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


# ------------------------------------------------------------------------------------------- statistics
def separation_auc(y, x) -> float:
    """ROC-AUC of one feature used as a score, orientation-free: max(AUC, 1 - AUC); NaN if undefined."""
    y, x = np.asarray(y).astype(int), np.asarray(x, dtype=float)
    ok = ~np.isnan(x)
    if len(np.unique(y[ok])) < 2 or len(np.unique(x[ok])) < 2:
        return float("nan")
    auc = roc_auc_score(y[ok], x[ok])
    return float(max(auc, 1 - auc))


def domain_auc(feats: pd.DataFrame, label: str, columns: list[str], folds: int, seed: int) -> float:
    """How well ALL features together tell a train image from a test image of one class (grouped CV AUC)."""
    part = feats[(feats["label"] == label) & feats["split"].isin(COMPARED)].copy()
    x = part[columns].fillna(part[columns].median()).to_numpy(float)
    y = (part["split"] == "test").astype(int).to_numpy()
    folds = min(folds, part["patient_id"].nunique())
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed))
    prob = cross_val_predict(
        model, x, y, groups=part["patient_id"], cv=GroupKFold(folds), method="predict_proba"
    )
    return float(roc_auc_score(y, prob[:, 1]))


def false_alarms(
    test_feats: pd.DataFrame, preds: pd.DataFrame, thresholds: dict, majority: int
) -> pd.DataFrame:
    """Test NORMAL images with the number of runs that call them PNEUMONIA and the majority verdict."""
    merged = test_feats.merge(preds.drop(columns=["patient_id", "y"], errors="ignore"), on="rel_path")
    merged = merged[merged["y"] == 0].copy()
    merged["n_flagged"] = sum((merged[run] >= t).astype(int) for run, t in thresholds.items())
    merged["false_alarm"] = merged["n_flagged"] >= majority
    return merged


def near_duplicates(feats: pd.DataFrame, max_distance: int) -> pd.DataFrame:
    """Pairs of images from DIFFERENT patients whose dHashes differ by <= max_distance bits."""
    hashes = np.array([int(h) for h in feats["dhash"]], dtype=np.uint64)
    patients = feats["patient_id"].to_numpy()
    pairs = []
    for i in range(len(hashes) - 1):
        dist = np.bitwise_count(hashes[i] ^ hashes[i + 1 :])
        for j in np.flatnonzero(dist <= max_distance) + i + 1:
            if patients[i] != patients[j]:
                pairs.append((i, j, int(dist[j - i - 1])))
    return _pairs_frame(feats, pairs, "distance")


def near_duplicates_corr(feats: pd.DataFrame, min_corr: float, block: int = 512) -> pd.DataFrame:
    """Pairs of images from DIFFERENT patients whose 32x32 grey copies correlate >= min_corr.

    Validated on the real data (ADR-0012 outcome): a recompressed, half-size copy of an X-ray still
    correlates >= 0.9999 with its original, while the 64-bit dHash calls most chest X-rays alike.
    """
    thumbs = np.stack(feats["thumb32"].to_numpy()).astype(np.float32)
    patients = feats["patient_id"].to_numpy()
    pairs = []
    for start in range(0, len(thumbs), block):
        corr = thumbs[start : start + block] @ thumbs.T
        for r, row in enumerate(corr):
            i = start + r
            for j in np.flatnonzero(row[i + 1 :] >= min_corr) + i + 1:
                if patients[i] != patients[j]:
                    pairs.append((i, j, float(row[j])))
    return _pairs_frame(feats, pairs, "corr")


def _pairs_frame(feats: pd.DataFrame, pairs: list, score: str) -> pd.DataFrame:
    out = pd.DataFrame(pairs, columns=["i", "j", score])
    if out.empty:
        return out.assign(rel_path_a=[], rel_path_b=[], split_a=[], split_b=[], cross_split=[]).drop(
            columns=["i", "j"]
        )
    splits = feats["split"].to_numpy()
    out["rel_path_a"] = feats["rel_path"].to_numpy()[out["i"]]
    out["rel_path_b"] = feats["rel_path"].to_numpy()[out["j"]]
    out["split_a"], out["split_b"] = splits[out["i"]], splits[out["j"]]
    out["cross_split"] = out["split_a"] != out["split_b"]
    return out.drop(columns=["i", "j"])


def pair_stats(pairs: pd.DataFrame, n_images: int) -> dict:
    cross = pairs[pairs["cross_split"]] if len(pairs) else pairs
    involved = set(cross["rel_path_a"]) | set(cross["rel_path_b"]) if len(cross) else set()
    return {
        "pairs_different_patients": int(len(pairs)),
        "pairs_cross_split": int(len(cross)),
        "images_in_cross_split_pairs": len(involved),
        "share_images_cross_split": len(involved) / n_images,
        "cross_split_by_pair": cross.groupby(["split_a", "split_b"]).size().to_dict() if len(cross) else {},
    }


# ------------------------------------------------------------------------------------------- MLflow inputs
def load_test_predictions(cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Per-image test probabilities and frozen thresholds logged by `src.final_eval --split test`."""
    import mlflow

    client = mlflow.MlflowClient()
    exp = client.get_experiment_by_name(cfg["final_eval"]["experiment"])
    runs = client.search_runs(
        [exp.experiment_id] if exp else [],
        filter_string="tags.split = 'test' and attributes.status = 'FINISHED'",
    )
    if len(runs) != 1:
        raise RuntimeError(f"expected exactly one finished test evaluation, found {len(runs)}")
    run = runs[0]
    with tempfile.TemporaryDirectory() as tmp:
        preds = pd.read_csv(client.download_artifacts(run.info.run_id, "test_predictions.csv", tmp))
    m = run.data.metrics
    fe = cfg["final_eval"]
    thresholds = {f"{s}.seed{x}": m[f"{s}.seed{x}.threshold"] for s in fe["candidates"] for x in fe["seeds"]}
    return preds, thresholds


# ------------------------------------------------------------------------------------------- report
def median_table(feats: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    kept = feats[feats["split"].isin(["train", "val", "holdout", "test"])]
    table = kept.groupby(["split", "label"])[columns].median()
    table["rgb_share"] = kept.groupby(["split", "label"])["mode"].apply(lambda m: (m == "RGB").mean())
    table["n"] = kept.groupby(["split", "label"]).size()
    return table.reindex(["train", "val", "holdout", "test"], level=0)


def table_markdown(table: pd.DataFrame) -> str:
    """Markdown of the (split, label)-indexed medians table, without the optional `tabulate` package."""
    head = "| split | label | " + " | ".join(table.columns) + " |\n|" + "---|" * (2 + len(table.columns))
    rows = []
    for (split, label), row in table.iterrows():
        cells = [f"{int(v)}" if k == "n" else f"{v:,.3f}".rstrip("0").rstrip(".") for k, v in row.items()]
        rows.append(f"| {split} | {label} | " + " | ".join(cells) + " |")
    return head + "\n" + "\n".join(rows)


def plot_distributions(feats: pd.DataFrame, columns: list[str], out: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, (len(columns) + 1) // 2, figsize=(4.2 * ((len(columns) + 1) // 2), 7))
    for ax, col in zip(axes.ravel(), columns, strict=False):
        for (split, label), style in {
            ("train", "NORMAL"): ("tab:blue", "-"),
            ("test", "NORMAL"): ("tab:blue", "--"),
            ("train", "PNEUMONIA"): ("tab:red", "-"),
            ("test", "PNEUMONIA"): ("tab:red", "--"),
        }.items():
            values = feats.loc[(feats["split"] == split) & (feats["label"] == label), col].dropna()
            if len(values):
                ax.hist(
                    values,
                    bins=40,
                    density=True,
                    histtype="step",
                    color=style[0],
                    ls=style[1],
                    label=f"{split} {label}",
                )
        ax.set_title(col)
    axes.ravel()[0].legend(fontsize=7)
    fig.suptitle("Image metadata: train (solid) vs official test (dashed). No image shown.")
    fig.tight_layout()
    path = out / "shift_metadata_distributions.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def analyse(feats: pd.DataFrame, preds: pd.DataFrame, thresholds: dict, cfg: dict) -> dict:
    """All ADR-0012 numbers as one dict (rendered by `render_report`, logged to MLflow)."""
    sd = cfg["shift_diagnosis"]
    cols = sd["features"]
    sep = {}
    for split in ("train", "holdout", "test"):
        part = feats[feats["split"] == split]
        sep[split] = {
            c: separation_auc(part["label"] == cfg["data"]["positive_class"], part[c]) for c in cols
        }
    domain = {}
    for label in feats["label"].unique():
        part = feats[(feats["label"] == label) & feats["split"].isin(COMPARED)]
        per_feature = {c: separation_auc(part["split"] == "test", part[c]) for c in cols}
        per_feature["all_features"] = domain_auc(feats, label, cols, sd["domain_cv_folds"], sd["seed"])
        domain[label] = per_feature
    fa = false_alarms(feats[feats["split"] == "test"], preds, thresholds, sd["false_alarm_majority"])
    errors = {
        "n_normal": int(len(fa)),
        "n_false_alarm": int(fa["false_alarm"].sum()),
        "median_false_alarm": {c: float(fa.loc[fa["false_alarm"], c].median()) for c in cols},
        "median_correct": {c: float(fa.loc[~fa["false_alarm"], c].median()) for c in cols},
        "auc": {c: separation_auc(fa["false_alarm"], fa[c]) for c in cols},
    }
    near = pair_stats(near_duplicates(feats, sd["near_duplicate_max_distance"]), len(feats))  # pre-registered
    near_corr = pair_stats(
        near_duplicates_corr(feats, sd["near_duplicate_min_corr"]), len(feats)
    )  # validated
    p = sd["predictions"]
    verdicts = {
        "P1": sep["test"]["bytes"] < p["p1_test_bytes_auc_below"],
        "P2": domain["NORMAL"]["all_features"] > domain["PNEUMONIA"]["all_features"],
        "P3": errors["median_false_alarm"]["bytes"] < errors["median_correct"]["bytes"],
        "P4": near["share_images_cross_split"] < p["p4_cross_split_share_below"],
        "P4_validated": near_corr["share_images_cross_split"] < p["p4_cross_split_share_below"],
    }
    return {
        "separation": sep,
        "domain": domain,
        "errors": errors,
        "near_duplicates": near,
        "near_duplicates_corr": near_corr,
        "verdicts": verdicts,
        "medians": median_table(feats, cols),
    }


def render_report(res: dict, cfg: dict) -> str:
    sd, cols = cfg["shift_diagnosis"], cfg["shift_diagnosis"]["features"]
    p = sd["predictions"]
    mark = {True: "✓ holds", False: "✗ does not hold"}
    v, e, n, nc = res["verdicts"], res["errors"], res["near_duplicates"], res["near_duplicates_corr"]
    sep_test, sep_train = res["separation"]["test"]["bytes"], res["separation"]["train"]["bytes"]
    fa_bytes, ok_bytes = e["median_false_alarm"]["bytes"], e["median_correct"]["bytes"]
    share = n["share_images_cross_split"]
    by_pair = json.dumps({f"{a}|{b}": k for (a, b), k in n["cross_split_by_pair"].items()})
    lines = [
        "# Shift diagnosis (ADR-0012)",
        "",
        f"> {cfg['project']['disclaimer']} No training, no model or threshold change, no image saved.",
        "",
        "## Predictions (written before the analysis)",
        "",
        f"- **P1** file-size AUC in test {sep_test:.3f} (train {sep_train:.3f}) "
        f"< {p['p1_test_bytes_auc_below']}: {mark[v['P1']]}",
        f"- **P2** domain AUC NORMAL {res['domain']['NORMAL']['all_features']:.3f} > PNEUMONIA "
        f"{res['domain']['PNEUMONIA']['all_features']:.3f}: {mark[v['P2']]}",
        f"- **P3** median file size of false alarms {fa_bytes:.0f} B < correctly rejected "
        f"{ok_bytes:.0f} B: {mark[v['P3']]}",
        f"- **P4** images in cross-split near-duplicate pairs {share:.2%} < "
        f"{p['p4_cross_split_share_below']:.0%}: {mark[v['P4']]} (pre-registered dHash measure)",
        f"  - with the validated measure (32x32 correlation ≥ {sd['near_duplicate_min_corr']}): "
        f"{nc['share_images_cross_split']:.2%}: {mark[v['P4_validated']]}",
        "",
        "## Medians by split and class",
        "",
        table_markdown(res["medians"]),
        "",
        "## Class separation by one feature (ROC-AUC, orientation-free; 0.5 = no information)",
        "",
        "| feature | train | hold-out | test |",
        "|---|---|---|---|",
    ]
    for c in cols:
        s = res["separation"]
        lines.append(f"| {c} | {s['train'][c]:.3f} | {s['holdout'][c]:.3f} | {s['test'][c]:.3f} |")
    lines += [
        "",
        "## Domain shift: train vs official test, per class (ROC-AUC; 0.5 = same distribution)",
        "",
        "| feature | NORMAL | PNEUMONIA |",
        "|---|---|---|",
    ]
    for c in [*cols, "all_features"]:
        d = res["domain"]
        lines.append(f"| {c} | {d['NORMAL'][c]:.3f} | {d['PNEUMONIA'][c]:.3f} |")
    lines += [
        "",
        f"## Test NORMAL images: false alarms (≥ {sd['false_alarm_majority']} of 9 runs) vs correct",
        "",
        f"{e['n_false_alarm']} false alarms out of {e['n_normal']} NORMAL test images.",
        "",
        "| feature | median false alarm | median correct | AUC (false alarm vs correct) |",
        "|---|---|---|---|",
    ]
    for c in cols:
        lines.append(
            f"| {c} | {e['median_false_alarm'][c]:.3f} | {e['median_correct'][c]:.3f} | {e['auc'][c]:.3f} |"
        )
    lines += [
        "",
        f"## Near-duplicates (dHash distance ≤ {sd['near_duplicate_max_distance']}, different patients)",
        "",
        f"- pairs: {n['pairs_different_patients']} (of which across splits: {n['pairs_cross_split']})",
        f"- images in cross-split pairs: {n['images_in_cross_split_pairs']} ({share:.2%})",
        f"- across splits, by pair of splits: {by_pair}",
        "- **Not a valid duplicate measure for chest X-rays:** at 9x8 pixels they share one anatomy layout.",
        "",
        f"## Near-duplicates, validated measure (32x32 grey correlation ≥ {sd['near_duplicate_min_corr']}, "
        "different patients)",
        "",
        "A recompressed, half-size copy of an X-ray keeps a correlation ≥ 0.9999 with its original.",
        "",
        f"- pairs: {nc['pairs_different_patients']} (of which across splits: {nc['pairs_cross_split']})",
        f"- images in cross-split pairs: {nc['images_in_cross_split_pairs']} "
        f"({nc['share_images_cross_split']:.2%})",
    ]
    return "\n".join(lines) + "\n"


def flat_metrics(res: dict) -> dict:
    out = {}
    for split, by in res["separation"].items():
        out.update({f"separation.{split}.{c}": v for c, v in by.items()})
    for label, by in res["domain"].items():
        out.update({f"domain.{label}.{c}": v for c, v in by.items()})
    e = res["errors"]
    out.update({"errors.n_false_alarm": e["n_false_alarm"], "errors.n_normal": e["n_normal"]})
    out.update({f"errors.auc.{c}": v for c, v in e["auc"].items()})
    for key in ("near_duplicates", "near_duplicates_corr"):
        out.update({f"{key}.{k}": v for k, v in res[key].items() if isinstance(v, (int, float))})
    out.update({f"prediction.{k}": float(v) for k, v in res["verdicts"].items()})
    return {k: v for k, v in out.items() if v == v}  # MLflow refuses NaN-only keys: drop NaN


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/shift_diagnosis.yaml")
    args = parser.parse_args()
    os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
    cfg = load_config(args.config)
    setup_logging(cfg["logging"]["level"])
    from src.data.dataset import load_splits

    sd = cfg["shift_diagnosis"]
    configure(cfg)
    preds, thresholds = load_test_predictions(cfg)
    splits = load_splits(cfg)
    log.info("reading %d images (metadata + 256x256 grey copy)", len(splits))
    feats = features_table(splits, sd["thumbnail"])
    res = analyse(feats, preds, thresholds, cfg)
    text = render_report(res, cfg)

    out = Path(cfg["paths"]["artifact_dir"]) / "reports"
    out.mkdir(parents=True, exist_ok=True)
    (out / "shift_diagnosis.md").write_text(text)
    keep = ["rel_path", "patient_id", "split", "label", *sd["features"], "width", "height", "mode"]
    feats[keep].to_csv(out / "shift_features.csv", index=False)  # numbers and file names only
    plot = plot_distributions(feats, sd["features"], out)
    with tracked_run(
        cfg, args.config, run_type="analysis", run_name="shift-diagnosis", experiment=sd["experiment"]
    ):
        import mlflow

        mlflow.log_metrics(flat_metrics(res))
        for path in (out / "shift_diagnosis.md", out / "shift_features.csv", plot):
            mlflow.log_artifact(str(path))
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
