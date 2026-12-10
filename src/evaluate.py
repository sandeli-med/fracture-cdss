"""
Evaluation driver: metrics, bootstrap CIs, paired significance tests, timing.

Threshold discipline
--------------------
`select_threshold` runs on VALIDATION probabilities. The chosen value is then
frozen and applied to test. Every reported test metric therefore uses an
operating point that never saw the test labels.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import load_config
from src.statistics import (bootstrap_ci, compute_metrics, delong_roc_test,
                            mcnemar_test, select_threshold,
                            select_threshold_at_sensitivity)

HIGH_SENSITIVITY_TARGET = 0.95
from src.utils import get_logger, save_json


def measure_inference_time(model, device, image_size: int = 224,
                           n_warmup: int = 5, n_runs: int = 30) -> dict:
    """Single-image latency. Warm-up runs are discarded (first passes allocate).

    The caller chooses the device. The paper reports CPU latency, so
    scripts/generate_figures.py passes the CPU explicitly: on a GPU machine
    "cuda if available" would time the GPU and the manuscript would then
    describe a GPU number as CPU inference.
    """
    model.eval()
    x = torch.randn(1, 3, image_size, image_size, device=device)
    with torch.no_grad():
        for _ in range(n_warmup):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)
    a = np.asarray(times)
    return {"device": str(device), "n_runs": n_runs, "n_warmup": n_warmup,
            "torch_threads": int(torch.get_num_threads()),
            "mean_ms": float(a.mean()), "std_ms": float(a.std()),
            "median_ms": float(np.median(a)),
            "p95_ms": float(np.percentile(a, 95))}


def evaluate_model(name: str, y_val, p_val, y_test, p_test, cfg, out_dir: Path,
                   logger=None) -> dict:
    """Full evaluation of one model with validation-selected threshold."""
    thr = select_threshold(y_val, p_val, cfg.eval.threshold_strategy,
                           cfg.eval.fixed_threshold)
    metrics = compute_metrics(y_test, p_test, thr)
    ci = bootstrap_ci(y_test, p_test, thr, cfg.eval.bootstrap_n,
                      cfg.eval.bootstrap_ci, cfg.seed)
    result = {
        "model": name,
        "threshold_source": f"validation ({cfg.eval.threshold_strategy})",
        "test_metrics": metrics,
        "bootstrap_ci": ci,
    }
    # Second operating point for triage use (Discussion): validation
    # sensitivity >= 95%, frozen, then scored on test with its own intervals.
    if len(np.unique(np.asarray(y_val).astype(int))) == 2:
        hs = select_threshold_at_sensitivity(y_val, p_val, HIGH_SENSITIVITY_TARGET)
        result["high_sensitivity_operating_point"] = {
            **hs,
            "threshold_source": (f"validation (highest threshold with sensitivity "
                                 f">= {HIGH_SENSITIVITY_TARGET:.2f})"),
            "test_metrics": compute_metrics(y_test, p_test, hs["threshold"]),
            "bootstrap_ci": bootstrap_ci(y_test, p_test, hs["threshold"],
                                         cfg.eval.bootstrap_n, cfg.eval.bootstrap_ci,
                                         cfg.seed),
        }
    if logger:
        logger.info(f"{name:20s} thr={thr:.3f} acc={metrics['accuracy']:.4f} "
                    f"sens={metrics['recall_sensitivity']:.4f} "
                    f"spec={metrics['specificity']:.4f} "
                    f"auc={metrics.get('roc_auc', float('nan')):.4f}")
    save_json(result, out_dir / "metrics" / f"{name}_eval.json")
    return result


def compare_models(y_test, prob_map: dict[str, np.ndarray],
                   thr_map: dict[str, float], reference: str) -> dict:
    """Paired DeLong (AUC) and McNemar (decisions) against a reference model."""
    out = {"reference": reference, "comparisons": {}}
    for name, p in prob_map.items():
        if name == reference:
            continue
        d = delong_roc_test(y_test, prob_map[reference], p)
        m = mcnemar_test(y_test,
                         (prob_map[reference] >= thr_map[reference]).astype(int),
                         (p >= thr_map[name]).astype(int))
        out["comparisons"][f"{reference}_vs_{name}"] = {"delong": d, "mcnemar": m}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate saved predictions")
    ap.add_argument("--config", required=True)
    ap.add_argument("--predictions", required=True,
                    help="CSV with columns: model,split,y_true,y_prob")
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = Path(cfg.output_dir)
    logger = get_logger("evaluate", out / "logs" / "evaluate.log")
    df = pd.read_csv(args.predictions)
    reference = cfg.model.architecture

    # Rows are sorted by path inside each (model, split) so that index i is the
    # same radiograph for every model; the paired tests below rely on it.
    df = df.sort_values(["model", "split", "path"] if "path" in df.columns
                        else ["model", "split"]).reset_index(drop=True)

    results, prob_map, thr_map, y_test = {}, {}, {}, None
    for name, g in df.groupby("model"):
        val = g[g.split == "val"]; test = g[g.split == "test"]
        res = evaluate_model(name, val.y_true.values, val.y_prob.values,
                             test.y_true.values, test.y_prob.values, cfg, out, logger)
        results[name] = {"metrics": res["test_metrics"], "ci": res["bootstrap_ci"],
                         "threshold": res["test_metrics"]["threshold"]}
        prob_map[name] = test.y_prob.values
        thr_map[name] = res["test_metrics"]["threshold"]
        if y_test is None:
            y_test = test.y_true.values
        elif not np.array_equal(y_test, test.y_true.values):
            raise RuntimeError(f"{name}: test labels differ from the other models")

    # The original main() never called compare_models, so Table IV (DeLong,
    # McNemar) could not be produced by the pipeline.
    if reference in prob_map and len(prob_map) > 1:
        comp = compare_models(y_test, prob_map, thr_map, reference)
        results["reference"] = reference
        results["comparisons"] = comp["comparisons"]
    else:
        logger.info(f"reference model {reference!r} absent: no paired tests written")
    save_json(results, out / "metrics" / "all_models.json")


if __name__ == "__main__":
    main()
