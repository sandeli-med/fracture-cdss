"""Test performance with and without orthopaedic hardware in the image.

In FracAtlas's dataset.csv, 97 of the 99 images flagged `hardware = 1` are
labelled fractured, so an implant is almost a proxy for the positive class.
This script re-scores every model on the test images without hardware, at the
thresholds frozen on validation (from all_models.json), with the same
class-stratified bootstrap as the main results.

Usage
-----
    python scripts/hardware_subgroup.py --results results/fracatlas_efficientnet_b0 \
        --csv /path/to/FracAtlas/dataset.csv
Writes metrics/hardware_subgroup.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.statistics import bootstrap_ci, compute_metrics  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    res = Path(args.results)
    meta = pd.read_csv(args.csv)
    meta["id"] = meta.image_id.map(lambda s: Path(s).stem)
    allm = json.loads((res / "metrics" / "all_models.json").read_text())
    df = pd.read_csv(res / "predictions" / "all.csv")
    df["id"] = df.path.map(lambda s: Path(s).stem)
    t = df[df.split == "test"].merge(meta[["id", "hardware"]], on="id", how="left")
    if t.hardware.isna().any():
        raise RuntimeError("test images missing from dataset.csv")
    cross = pd.crosstab(meta.hardware, meta.fractured)
    out = {"release_hardware_by_label": {f"hardware={h}": {f"fractured={f}": int(cross.loc[h, f])
                                                          for f in cross.columns}
                                         for h in cross.index}}
    first = t[t.model == t.model.iloc[0]]
    out["test_counts"] = {"with_hardware": int((first.hardware == 1).sum()),
                          "with_hardware_fractured": int(((first.hardware == 1) & (first.y_true == 1)).sum()),
                          "without_hardware": int((first.hardware == 0).sum()),
                          "without_hardware_fractured": int(((first.hardware == 0) & (first.y_true == 1)).sum())}
    for m, g in t.groupby("model"):
        thr = allm[m]["threshold"]
        block = {}
        for key, s in (("all", g), ("without_hardware", g[g.hardware == 0])):
            met = compute_metrics(s.y_true.values, s.y_prob.values, thr)
            ci = bootstrap_ci(s.y_true.values, s.y_prob.values, thr, n_boot=args.n_boot)
            block[key] = {"n": int(len(s)), "roc_auc": met["roc_auc"],
                          "roc_auc_ci": [ci["roc_auc"]["ci_low"], ci["roc_auc"]["ci_high"]],
                          "sensitivity": met["recall_sensitivity"],
                          "specificity": met["specificity"]}
        out[m] = block
    (res / "metrics" / "hardware_subgroup.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
