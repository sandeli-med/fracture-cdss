"""
Summarise the multi-seed study (CLAIM item 30: sensitivity to initialisation).

Every seed is trained on the SAME partition (the split uses the config seed);
only initialisation, dropout and batch order change. For each seed the
threshold is re-selected on that model's validation predictions, then the test
partition is scored, exactly as for the primary run.

    python scripts/summarise_multiseed.py --config configs/fracatlas_efficientnet_b0.yaml

Reads   <output_dir>/predictions/<arch>.csv            (primary seed)
        <output_dir>_seed*/predictions/<arch>.csv      (further seeds)
Writes  <output_dir>/metrics/multiseed_summary.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config
from src.statistics import compute_metrics, select_threshold
from src.utils import save_json


def one_run(run_dir: Path, arch: str, cfg) -> dict | None:
    pred = run_dir / "predictions" / f"{arch}.csv"
    rec = run_dir / "metrics" / f"{arch}_training.json"
    if not pred.exists() or not rec.exists():
        return None
    df = pd.read_csv(pred)
    val, test = df[df.split == "val"], df[df.split == "test"]
    thr = select_threshold(val.y_true.values, val.y_prob.values,
                           cfg.eval.threshold_strategy, cfg.eval.fixed_threshold)
    m = compute_metrics(test.y_true.values, test.y_prob.values, thr)
    tr = json.loads(rec.read_text())
    return {"run_dir": str(run_dir), "train_seed": tr.get("train_seed"),
            "split_seed": tr.get("split_seed"), "best_val_auc": tr.get("best_val_auc"),
            "epochs_run": tr.get("epochs_run"), "threshold": thr,
            "test_roc_auc": m["roc_auc"], "test_sensitivity": m["recall_sensitivity"],
            "test_specificity": m["specificity"],
            "test_paths_sha": hash(tuple(sorted(test.path)))}


def spread(values: list[float]) -> dict:
    a = np.asarray(values, dtype=float)
    return {"mean": float(a.mean()), "sd": float(a.std(ddof=1)) if len(a) > 1 else None,
            "min": float(a.min()), "max": float(a.max()), "values": [float(v) for v in a]}


def main() -> None:
    ap = argparse.ArgumentParser(description="Summarise the multi-seed runs")
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    arch, base = cfg.model.architecture, Path(cfg.output_dir)
    dirs = [base] + sorted(base.parent.glob(base.name + "_seed*"))
    runs = [r for r in (one_run(d, arch, cfg) for d in dirs) if r]
    if len(runs) < 2:
        print("Need at least two completed seeds; nothing written.")
        sys.exit(1)
    if len({r["test_paths_sha"] for r in runs}) != 1:
        raise RuntimeError("the seeds were scored on different test images; "
                           "the split seed must stay fixed")
    for r in runs:
        r.pop("test_paths_sha")
    out = {"architecture": arch, "n_seeds": len(runs),
           "train_seeds": [r["train_seed"] for r in runs],
           "same_partition_for_all_seeds": True,
           "test_roc_auc": spread([r["test_roc_auc"] for r in runs]),
           "test_sensitivity": spread([r["test_sensitivity"] for r in runs]),
           "test_specificity": spread([r["test_specificity"] for r in runs]),
           "best_val_auc": spread([r["best_val_auc"] for r in runs]),
           "runs": runs}
    save_json(out, base / "metrics" / "multiseed_summary.json")
    t = out["test_roc_auc"]
    print(f"seeds={len(runs)}  test ROC-AUC mean={t['mean']:.4f} sd={t['sd']:.4f} "
          f"range={t['min']:.4f}..{t['max']:.4f}")


if __name__ == "__main__":
    main()
