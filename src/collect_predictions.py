"""
Merge every model's validation and test predictions into one file.

Why this module exists
----------------------
``scripts/run_all.sh`` evaluates all models from ``predictions/all.csv``, but
no code in the original repository wrote that file, and the two classical
baselines were never trained at all. The pipeline therefore stopped at the
evaluation stage, after hours of CNN training. This module closes that gap:

1. reads ``predictions/<arch>.csv`` written by ``src.train`` for each CNN;
2. trains logistic regression (pixels + PCA) and random forest (texture
   features) on the SAME training partition;
3. checks that every model was scored on exactly the same (split, path, label)
   rows, so paired DeLong and McNemar tests are valid;
4. writes ``<output_dir>/predictions/all.csv`` with columns
   model, split, path, y_true, y_prob.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.baselines import (build_feature_matrix, logistic_regression_baseline,
                           random_forest_baseline)
from src.config import load_config
from src.dataset import grouped_split, load_fracatlas_manifest
from src.utils import get_logger, set_global_seed

BASELINES = {
    "LogisticRegression": ("pixel", logistic_regression_baseline),
    "RandomForest": ("texture", random_forest_baseline),
}


def baseline_predictions(cfg, manifest: pd.DataFrame, root: Path) -> pd.DataFrame:
    tr, va, te = grouped_split(manifest, cfg.data.val_fraction, cfg.data.test_fraction,
                               cfg.seed, cfg.data.group_column)

    def paths(df):
        return [str(root / p) if not Path(p).is_absolute() else p for p in df.filepath]

    rows = []
    for name, (kind, factory) in BASELINES.items():
        Xtr = build_feature_matrix(paths(tr), kind)
        model = factory(cfg.seed).fit(Xtr, tr.label.to_numpy())
        for split, df in (("val", va), ("test", te)):
            p = model.predict_proba(build_feature_matrix(paths(df), kind))[:, 1]
            rows.append(pd.DataFrame({"model": name, "split": split, "path": paths(df),
                                      "y_true": df.label.to_numpy().astype(int),
                                      "y_prob": p}))
    return pd.concat(rows, ignore_index=True)


def check_alignment(df: pd.DataFrame) -> None:
    """Every model must carry identical (split, path, y_true) rows."""
    ref = None
    for name, g in df.groupby("model"):
        key = g[["split", "path", "y_true"]].sort_values(["split", "path"]).to_numpy()
        if ref is None:
            ref, ref_name = key, name
        elif key.shape != ref.shape or not (key == ref).all():
            raise RuntimeError(
                f"predictions of {name!r} and {ref_name!r} cover different cases; "
                "paired tests would be invalid. Were they trained on the same split?")


def main() -> None:
    ap = argparse.ArgumentParser(description="Collect predictions into all.csv")
    ap.add_argument("--config", required=True, help="primary (reference) config")
    ap.add_argument("--cnn-dirs", nargs="+", required=True,
                    help="output dirs of the CNN runs (each holds predictions/<arch>.csv)")
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--skip-baselines", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    out = Path(cfg.output_dir)
    logger = get_logger("collect", out / "logs" / "collect.log")
    set_global_seed(cfg.seed)
    root = Path(cfg.data.root)
    manifest = pd.read_csv(args.manifest) if args.manifest else load_fracatlas_manifest(root)

    parts = []
    for d in args.cnn_dirs:
        for f in sorted((Path(d) / "predictions").glob("*.csv")):
            if f.name == "all.csv" or f.stem.startswith("external"):
                continue
            parts.append(pd.read_csv(f))
            logger.info(f"CNN predictions: {f}")
    if not parts:
        raise FileNotFoundError("no CNN prediction files found; run src.train first")
    if not args.skip_baselines:
        parts.append(baseline_predictions(cfg, manifest, root))
        logger.info("classical baselines trained on the same training partition")

    df = pd.concat(parts, ignore_index=True)
    check_alignment(df)
    df = df.sort_values(["model", "split", "path"]).reset_index(drop=True)
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "predictions" / "all.csv", index=False)
    logger.info(f"wrote {out/'predictions'/'all.csv'}: models={sorted(df.model.unique())}")


if __name__ == "__main__":
    main()
