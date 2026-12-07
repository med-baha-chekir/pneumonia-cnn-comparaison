"""Causal test of the compression/size shortcut (ADR-0012 addendum 1).

Usage (laptop CPU, no training):
    python -m src.shortcut_test
NORMAL images of the hold-out (and of the official test, for the reverse direction) are decoded and re-encoded
under each condition (JPEG quality, size), then given to the 9 frozen models with their frozen thresholds.
Effects are paired, image by image, against a re-save control, with patient-bootstrap CIs.
Modified images exist only in a temporary folder deleted at the end; only numbers are logged.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.config import load_config
from src.evaluate import patient_bootstrap_indices
from src.tracking import configure, tracked_run
from src.utils.logging_setup import setup_logging

log = logging.getLogger(__name__)


# ------------------------------------------------------------------------------------------- images
def reencode(src: str | Path, dst: str | Path, quality, scale: float) -> None:
    """Decode `src`, optionally resize (×scale per side), and save as JPEG at `quality`.

    quality="original" re-uses the file's own quantisation tables: a re-save that changes nothing else
    (the control condition).
    """
    with Image.open(src) as img:
        tables = getattr(img, "quantization", None)
        out = img.convert("L") if img.mode not in ("L", "RGB") else img.copy()
    if scale != 1.0:
        size = (max(1, round(out.width * scale)), max(1, round(out.height * scale)))
        out = out.resize(size, Image.Resampling.LANCZOS)
    if quality == "original":
        if not tables:
            raise ValueError(f"{src} has no JPEG quantisation tables: 'original' quality is undefined")
        out.save(dst, "JPEG", qtables=tables)
    else:
        out.save(dst, "JPEG", quality=int(quality))


def build_condition(df: pd.DataFrame, folder: Path, quality, scale: float) -> pd.DataFrame:
    """Copy of `df` whose `path` points to re-encoded files in `folder` (same order, same labels)."""
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, src in enumerate(df["path"]):
        dst = folder / f"{i:05d}.jpeg"
        reencode(src, dst, quality, scale)
        paths.append(str(dst))
    return df.assign(path=paths)


# ------------------------------------------------------------------------------------------- models
def load_candidates(cfg: dict) -> list[dict]:
    """The 9 frozen runs: model, its own config, frozen threshold; each must re-predict its logged val."""
    import mlflow

    from src import final_eval
    from src.data.dataset import load_splits

    configure(cfg)
    client = mlflow.MlflowClient()
    runs = final_eval.find_candidate_runs(client, cfg)
    val_all = load_splits(cfg).set_index("rel_path")
    out = []
    for stem, by_seed in runs.items():
        for seed, run in by_seed.items():
            logged = run.data.tags.get("threshold.frozen")
            if logged is None:
                raise RuntimeError(f"{stem} seed {seed}: no frozen threshold (run src.final_eval first)")
            model = final_eval.load_run_model(client, run)
            rcfg = final_eval.run_config(client, run, cfg)
            val = final_eval.download_csv(client, run.info.run_id, "val_predictions.csv")
            prob = final_eval.predict(model, val_all.loc[val["rel_path"]].reset_index(), rcfg)
            gap = float(np.max(np.abs(prob - val["prob"].to_numpy())))
            if gap > cfg["final_eval"]["val_check_tolerance"]:
                raise RuntimeError(f"{stem} seed {seed}: re-predicted val differs by {gap:.2e}")
            out.append(
                {
                    "model": stem,
                    "seed": seed,
                    "net": model,
                    "rcfg": rcfg,
                    "threshold": float(logged),
                    "gap": gap,
                }
            )
            log.info("%s seed %d loaded (threshold %.4f, val gap %.1e)", stem, seed, float(logged), gap)
    return out


def predict(net, df: pd.DataFrame, rcfg: dict) -> np.ndarray:
    from src import final_eval

    return final_eval.predict(net, df, rcfg)


# ------------------------------------------------------------------------------------------- statistics
def condition_table(probs: dict, candidates: list[dict]) -> pd.DataFrame:
    """Per run and condition: false-alarm rate and mean probability. probs[(condition, run_index)] = array."""
    rows = []
    for (cond, k), p in probs.items():
        c = candidates[k]
        rows.append(
            {
                "condition": cond,
                "model": c["model"],
                "seed": c["seed"],
                "false_alarm_rate": float(np.mean(p >= c["threshold"])),
                "mean_prob": float(np.mean(p)),
            }
        )
    return pd.DataFrame(rows)


def paired_effects(probs: dict, candidates: list[dict], groups: dict, cfg: dict) -> pd.DataFrame:
    """Per model and compared condition: change vs its control (seed mean), with patient-bootstrap CIs."""
    st, b = cfg["shortcut_test"], cfg["final_eval"]["bootstrap"]
    rows = []
    for cond, ctrl in st["compare"].items():
        split = st["conditions"][cond]["split"]
        for model in dict.fromkeys(c["model"] for c in candidates):
            ks = [k for k, c in enumerate(candidates) if c["model"] == model]
            d_flag = np.mean(
                [
                    (probs[cond, k] >= candidates[k]["threshold"]).astype(float)
                    - (probs[ctrl, k] >= candidates[k]["threshold"]).astype(float)
                    for k in ks
                ],
                axis=0,
            )  # per image: change in "called PNEUMONIA", averaged over the seeds
            d_prob = np.mean([probs[cond, k] - probs[ctrl, k] for k in ks], axis=0)
            boot_f, boot_p = [], []
            for idx in patient_bootstrap_indices(groups[split], b["replicates"], b["seed"]):
                boot_f.append(d_flag[idx].mean())
                boot_p.append(d_prob[idx].mean())
            lo, hi = 100 * (1 - b["level"]) / 2, 100 * (1 + b["level"]) / 2
            rows.append(
                {
                    "condition": cond,
                    "control": ctrl,
                    "model": model,
                    "delta_false_alarm": float(d_flag.mean()),
                    "delta_false_alarm_ci_low": float(np.percentile(boot_f, lo)),
                    "delta_false_alarm_ci_high": float(np.percentile(boot_f, hi)),
                    "delta_prob": float(d_prob.mean()),
                    "delta_prob_ci_low": float(np.percentile(boot_p, lo)),
                    "delta_prob_ci_high": float(np.percentile(boot_p, hi)),
                }
            )
    return pd.DataFrame(rows)


def verdicts(effects: pd.DataFrame, cfg: dict) -> dict:
    p = cfg["shortcut_test"]["predictions"]
    a3 = effects[effects["condition"] == p["h6_condition"]].set_index("model")["delta_false_alarm"]
    b = effects[effects["condition"] == p["h8_condition"]].set_index("model")["delta_false_alarm"]
    return {
        "H6": int((a3 >= p["h6_min_rise"]).sum()) >= p["min_models"],
        "H7": a3.idxmax() == p["h7_model"],
        "H8": int((-b >= p["h8_min_fall"]).sum()) >= p["min_models"],
    }


# ------------------------------------------------------------------------------------------- report
def render_report(table: pd.DataFrame, effects: pd.DataFrame, verdict: dict, cfg: dict, counts: dict) -> str:
    st, p = cfg["shortcut_test"], cfg["shortcut_test"]["predictions"]
    mark = {True: "✓ holds", False: "✗ does not hold"}
    by_model = table.groupby(["condition", "model"])[["false_alarm_rate", "mean_prob"]].mean()
    models = list(dict.fromkeys(table["model"]))
    lines = [
        "# Causal test of the compression/size shortcut (ADR-0012 addendum 1)",
        "",
        f"> {cfg['project']['disclaimer']} Frozen models and thresholds; modified images were temporary and "
        "deleted; no image saved.",
        "",
        f"Images: {counts}. Effects are paired (each image against its own control), mean over 3 seeds, "
        f"[95% patient-bootstrap CI, {cfg['final_eval']['bootstrap']['replicates']} replicates].",
        "",
        "## Predictions (written before the run)",
        "",
        f"- **H6** `{p['h6_condition']}` raises the false-alarm rate by ≥ {p['h6_min_rise']:.0%} for ≥ "
        f"{p['min_models']} models: {mark[verdict['H6']]}",
        f"- **H7** `{p['h7_model']}` has the largest `{p['h6_condition']}` increase: {mark[verdict['H7']]}",
        f"- **H8** `{p['h8_condition']}` lowers the false-alarm rate by ≥ {p['h8_min_fall']:.0%} for ≥ "
        f"{p['min_models']} models: {mark[verdict['H8']]}",
        "",
        "## False-alarm rate on NORMAL images (mean over seeds)",
        "",
        "| condition | change | " + " | ".join(models) + " |",
        "|---|---|" + "---|" * len(models),
    ]
    for cond, spec in st["conditions"].items():
        change = f"{spec['split']}, quality {spec['quality']}, scale {spec['scale']}"
        cells = [f"{by_model.loc[(cond, m), 'false_alarm_rate']:.3f}" for m in models]
        lines.append(f"| {cond} | {change} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Paired effects vs control",
        "",
        "| condition | model | Δ false-alarm rate [CI] | Δ mean probability [CI] |",
        "|---|---|---|---|",
    ]
    for _, r in effects.iterrows():
        lines.append(
            f"| {r['condition']} | {r['model']} | {r['delta_false_alarm']:+.3f} "
            f"[{r['delta_false_alarm_ci_low']:+.3f}, {r['delta_false_alarm_ci_high']:+.3f}] | "
            f"{r['delta_prob']:+.3f} [{r['delta_prob_ci_low']:+.3f}, {r['delta_prob_ci_high']:+.3f}] |"
        )
    return "\n".join(lines) + "\n"


def run_test(cfg: dict, candidates: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame, dict, dict]:
    """Build every condition once (temporary files), predict with every run, compute the effects."""
    from src.data.dataset import load_splits

    st = cfg["shortcut_test"]
    splits = load_splits(cfg)
    base = {
        s: splits[(splits["split"] == s) & (splits["label"] == st["label"])].sort_values("rel_path")
        for s in {c["split"] for c in st["conditions"].values()}
    }
    base = {s: d.reset_index(drop=True) for s, d in base.items()}
    probs = {}
    with tempfile.TemporaryDirectory() as tmp:
        for cond, spec in st["conditions"].items():
            df = build_condition(base[spec["split"]], Path(tmp) / cond, spec["quality"], spec["scale"])
            for k, c in enumerate(candidates):
                probs[cond, k] = predict(c["net"], df, c["rcfg"])
            log.info("condition %s: %d images predicted by %d runs", cond, len(df), len(candidates))
    groups = {s: d["patient_id"].to_numpy() for s, d in base.items()}
    table = condition_table(probs, candidates)
    effects = paired_effects(probs, candidates, groups, cfg)
    counts = {f"{s} {st['label']}": len(d) for s, d in base.items()}
    return table, effects, verdicts(effects, cfg), counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/shortcut_test.yaml")
    args = parser.parse_args()
    os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
    cfg = load_config(args.config)
    setup_logging(cfg["logging"]["level"])
    candidates = load_candidates(cfg)
    table, effects, verdict, counts = run_test(cfg, candidates)
    text = render_report(table, effects, verdict, cfg, counts)

    out = Path(cfg["paths"]["artifact_dir"]) / "reports"
    out.mkdir(parents=True, exist_ok=True)
    (out / "shortcut_test.md").write_text(text)
    table.to_csv(out / "shortcut_test_runs.csv", index=False)
    effects.to_csv(out / "shortcut_test_effects.csv", index=False)
    with tracked_run(
        cfg,
        args.config,
        run_type="analysis",
        run_name="shortcut-test",
        experiment=cfg["shortcut_test"]["experiment"],
    ):
        import mlflow

        metrics = {f"prediction.{k}": float(v) for k, v in verdict.items()}
        for _, r in effects.iterrows():
            key = f"{r['condition']}.{r['model']}"
            metrics.update({f"{key}.{c}": r[c] for c in effects.columns if c.startswith("delta")})
        mlflow.log_metrics(metrics)
        for name in ("shortcut_test.md", "shortcut_test_runs.csv", "shortcut_test_effects.csv"):
            mlflow.log_artifact(str(out / name))
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
