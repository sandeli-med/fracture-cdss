#!/usr/bin/env python3
"""
derive_paper_numbers.py
=======================

Purpose
-------
Post hoc tables and helper tables for the figures of the manuscript.

The planned analyses of ANALYSIS_PLAN.md are computed by the pipeline and by
``scripts/journal_analysis.py`` (output: ``results/journal_summary.json``).
This script adds what the plan does not list, and prepares flat tables:

  1. a per-seed and an across-seed table of internal and external performance
     (three architectures x five training seeds), collected from the files of
     the pipeline;
  2. bootstrap intervals for the calibration measures and the points of the
     reliability diagrams (the point estimates equal those of the planned
     analysis);
  3. POST HOC: a sensitivity analysis that removes from the internal test
     partition every image that the near-duplicate audit paired with a
     training or validation image;
  4. the pre-specified external subgroups of the primary network, copied
     from ``results/journal_summary.json`` into a flat table;
  5. POST HOC: the pooled and within-stratum (cast, examination type) external
     ROC-AUC of all 15 runs;
  6. POST HOC: the operating points on the external cohort, including, for
     description only, the threshold that would have been Youden-optimal on
     the external data.

Nothing here trains a model or touches an image.  The only inputs are the
prediction tables (``predictions/*.csv``), the metrics files
(``metrics/*.json``) and the GRAZPEDWRI-DX metadata table copied by the
pipeline (``external_dataset.csv``).  The script is therefore fast (about one
minute on a laptop) and can be rerun by a reader who has only the ``results/``
folder of this repository.

Usage
-----
    python analysis/derive_paper_numbers.py --results results --out results/derived

Outputs (all inside ``--out``)
------------------------------
    seeds_per_run.csv              one row per architecture x training seed
    seeds_aggregate.csv            mean, SD, min, max across the five seeds
    calibration.csv                calibration metrics with bootstrap intervals
    calibration_curves.csv         binned reliability-curve points (for Fig. 4)
    near_duplicate_sensitivity.json
    external_subgroups.csv
    external_operating_points.json
    external_strata_all_runs.csv   pooled and within-stratum external ROC-AUC of all 15 runs
    paper_numbers.json             flat dictionary of the numbers quoted in the text

Statistical conventions (identical to the pipeline wherever both compute the
same thing)
--------------------------------------------------------------------------
* Internal test partition: images are treated as independent; intervals are
  95 % percentile intervals from 2,000 class-stratified bootstrap resamples.
* External cohort: several images belong to one patient, so the resampling
  unit is the patient (cluster bootstrap, 1,000 resamples).  It is implemented
  with integer resampling weights, which is algebraically the same as
  physically duplicating the rows of a resampled patient.
* All random draws use the fixed seed ``BOOT_SEED`` so that the tables are
  reproduced exactly.
"""
from __future__ import annotations

import argparse
import json
import ntpath
import os
from typing import Callable, Dict, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

ARCHS = ["efficientnet_b0", "resnet50", "vgg16"]   # the three CNNs that were trained
SEEDS = [42, 43, 44, 45, 46]                        # 42 = primary analysis, 43-46 = further training seeds
PRIMARY_SEED = 42
BOOT_SEED = 20261209                                # fixed seed of every bootstrap in this script
N_BOOT_INTERNAL = 2000
N_BOOT_EXTERNAL = 1000
EPS = 1e-7                                          # probabilities are clipped to [EPS, 1-EPS] before the logit


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def run_dir(arch: str, seed: int) -> str:
    """Folder name used by the pipeline for one architecture and one training seed."""
    return f"fracatlas_{arch}" + ("" if seed == PRIMARY_SEED else f"_seed{seed}")


def stem_of(path: str) -> str:
    """File stem of a Windows path stored in a prediction table (the runs were made on Windows)."""
    return os.path.splitext(ntpath.basename(str(path)))[0]


def load_json(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def binary_metrics(y: np.ndarray, p: np.ndarray, thr: float, w: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Sensitivity, specificity, accuracy and precision at a threshold (optionally weighted).

    A case is called positive when its probability is >= the threshold, the same
    rule the pipeline applies.
    """
    if w is None:
        w = np.ones_like(y, dtype=float)
    pred = p >= thr
    tp = float(np.sum(w * (pred & (y == 1))))
    tn = float(np.sum(w * (~pred & (y == 0))))
    fp = float(np.sum(w * (pred & (y == 0))))
    fn = float(np.sum(w * (~pred & (y == 1))))
    return {
        "sensitivity": tp / (tp + fn) if tp + fn else float("nan"),
        "specificity": tn / (tn + fp) if tn + fp else float("nan"),
        "accuracy": (tp + tn) / (tp + tn + fp + fn),
        "precision": tp / (tp + fp) if tp + fp else float("nan"),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def fit_logistic(x: Optional[np.ndarray], y: np.ndarray, offset: Optional[np.ndarray] = None,
                 w: Optional[np.ndarray] = None, n_iter: int = 50) -> np.ndarray:
    """Unpenalised logistic regression by Newton-Raphson (IRLS).

    ``x`` is a single covariate or ``None`` (intercept only); ``offset`` is added
    to the linear predictor with a coefficient fixed at one.  Returns the
    coefficient vector ``[intercept]`` or ``[intercept, slope]``.
    """
    n = len(y)
    X = np.ones((n, 1)) if x is None else np.column_stack([np.ones(n), x])
    off = np.zeros(n) if offset is None else offset
    w = np.ones(n) if w is None else w
    beta = np.zeros(X.shape[1])
    for _ in range(n_iter):
        eta = X @ beta + off
        mu = 1.0 / (1.0 + np.exp(-eta))
        grad = X.T @ (w * (y - mu))
        hess = (X * (w * mu * (1 - mu))[:, None]).T @ X
        step = np.linalg.solve(hess + 1e-12 * np.eye(len(beta)), grad)
        beta = beta + step
        if np.max(np.abs(step)) < 1e-10:
            break
    return beta


def calibration_metrics(y: np.ndarray, p: np.ndarray, w: Optional[np.ndarray] = None, n_bins: int = 10) -> Dict[str, float]:
    """Brier score, calibration intercept and slope, expected calibration error.

    * intercept ("calibration in the large"): logistic model of the outcome with
      logit(p) as an offset; 0 is ideal, a negative value means the
      probabilities are too high on average.
    * slope: logistic model of the outcome on logit(p); 1 is ideal, a value
      below 1 means the probabilities are too extreme.
    * ECE: weighted mean absolute gap between mean probability and observed
      fracture rate over ``n_bins`` equal-width probability bins.
    """
    if w is None:
        w = np.ones_like(y, dtype=float)
    lp = logit(p)
    brier = float(np.sum(w * (p - y) ** 2) / np.sum(w))
    citl = float(fit_logistic(None, y, offset=lp, w=w)[0])
    slope = float(fit_logistic(lp, y, w=w)[1])
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        wb = np.sum(w[m])
        if wb > 0:
            ece += wb / np.sum(w) * abs(np.sum(w[m] * p[m]) / wb - np.sum(w[m] * y[m]) / wb)
    return {"brier": brier, "calibration_intercept": citl, "calibration_slope": slope, "ece": float(ece),
            "mean_predicted": float(np.sum(w * p) / np.sum(w)), "observed_rate": float(np.sum(w * y) / np.sum(w))}


def reliability_points(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Points of the reliability diagram: equal-width bins, mean probability versus observed rate."""
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = idx == b
        if m.sum():
            rows.append({"bin": b, "bin_low": edges[b], "bin_high": edges[b + 1], "n": int(m.sum()),
                         "mean_predicted": float(p[m].mean()), "observed_rate": float(y[m].mean())})
    return pd.DataFrame(rows)


def percentile_ci(values, level: float = 0.95):
    a = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    lo, hi = np.percentile(a, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    return float(lo), float(hi)


def stratified_boot(y: np.ndarray, p: np.ndarray, stat: Callable, n_boot: int, rng: np.random.Generator):
    """Class-stratified bootstrap for independent images (internal test partition)."""
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    out = []
    for _ in range(n_boot):
        i = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        out.append(stat(y[i], p[i], None))
    return out


def cluster_boot(y: np.ndarray, p: np.ndarray, groups: np.ndarray, stat: Callable, n_boot: int, rng: np.random.Generator):
    """Cluster (patient-level) bootstrap implemented with integer weights.

    A patient drawn k times contributes each of his or her images with weight
    k.  Replicates that contain a single class are skipped (the statistic is
    undefined there); none occurred in the reported analyses.
    """
    uniq, inv = np.unique(groups, return_inverse=True)
    out = []
    for _ in range(n_boot):
        counts = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
        w = counts[inv].astype(float)
        if np.sum(w * y) == 0 or np.sum(w * (1 - y)) == 0:
            continue
        out.append(stat(y, p, w))
    return out


def auc_stat(y, p, w):
    return roc_auc_score(y, p, sample_weight=w)


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------
def load_internal(results: str, arch: str, seed: int) -> pd.DataFrame:
    """Validation and test predictions of one run (columns: split, stem, y_true, y_prob)."""
    df = pd.read_csv(os.path.join(results, run_dir(arch, seed), "predictions", f"{arch}.csv"))
    df["stem"] = df["path"].map(stem_of)
    return df[["split", "stem", "y_true", "y_prob"]]


def load_external(results: str, arch: str, seed: int, meta: pd.DataFrame) -> pd.DataFrame:
    """External predictions of one run joined to the GRAZPEDWRI-DX metadata table."""
    df = pd.read_csv(os.path.join(results, run_dir(arch, seed), "predictions", "external_grazpedwri_predictions.csv"))
    df["filestem"] = df["path"].map(stem_of)
    out = df[["filestem", "y_true", "y_prob"]].merge(meta, on="filestem", how="left", validate="one_to_one")
    assert out["patient_id"].notna().all(), "an external prediction has no metadata row"
    # the label used by the pipeline is 'fracture_visible == 1' (empty cells mean no visible fracture)
    assert (out["y_true"].values == (out["fracture_visible"] == 1).astype(int).values).all(), "label mismatch"
    return out


def internal_eval(results: str, arch: str, seed: int) -> dict:
    """Internal test metrics and bootstrap intervals of one run, as written by the pipeline."""
    if seed == PRIMARY_SEED:
        allm = load_json(os.path.join(results, run_dir("efficientnet_b0", PRIMARY_SEED), "metrics", "all_models.json"))
        return {"test_metrics": allm[arch]["metrics"], "bootstrap_ci": allm[arch]["ci"]}
    return load_json(os.path.join(results, run_dir(arch, seed), "metrics", f"{arch}_eval.json"))


# --------------------------------------------------------------------------
# analyses
# --------------------------------------------------------------------------
def seeds_tables(results: str):
    """Collect, for every run, what the pipeline wrote; then aggregate across training seeds."""
    rows = []
    for arch in ARCHS:
        for seed in SEEDS:
            tr = load_json(os.path.join(results, run_dir(arch, seed), "metrics", f"{arch}_training.json"))
            ev = internal_eval(results, arch, seed)
            ex = load_json(os.path.join(results, run_dir(arch, seed), "metrics", "external_grazpedwri_eval.json"))
            m, ci, xm, xci = ev["test_metrics"], ev["bootstrap_ci"], ex["test_metrics"], ex["bootstrap_ci"]
            rows.append({
                "architecture": arch, "train_seed": tr["train_seed"], "split_seed": tr["split_seed"],
                "best_epoch": tr["best_epoch"], "epochs_run": tr["epochs_run"], "best_val_auc": tr["best_val_auc"],
                "train_hours": tr["train_seconds"] / 3600.0,
                "threshold": m["threshold"],
                "int_auc": m["roc_auc"], "int_auc_lo": ci["roc_auc"]["ci_low"], "int_auc_hi": ci["roc_auc"]["ci_high"],
                "int_ap": m["pr_auc"], "int_sensitivity": m["recall_sensitivity"], "int_specificity": m["specificity"],
                "int_accuracy": m["accuracy"], "int_precision": m["precision"], "int_f1": m["f1"],
                "ext_auc": xm["roc_auc"], "ext_auc_lo": xci["roc_auc"]["ci_low"], "ext_auc_hi": xci["roc_auc"]["ci_high"],
                "ext_ap": xm["pr_auc"], "ext_sensitivity": xm["recall_sensitivity"], "ext_specificity": xm["specificity"],
                "ext_accuracy": xm["accuracy"],
                "delta_auc_ext_minus_int": ex["delta_roc_auc_external_minus_internal"],
            })
    per_run = pd.DataFrame(rows)
    cols = ["best_val_auc", "train_hours", "threshold", "int_auc", "int_ap", "int_sensitivity", "int_specificity",
            "ext_auc", "ext_ap", "ext_sensitivity", "ext_specificity", "delta_auc_ext_minus_int"]
    agg = per_run.groupby("architecture")[cols].agg(["mean", "std", "min", "max"])   # std = sample SD (n - 1)
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    return per_run, agg.reset_index()


def calibration_tables(results: str, meta: pd.DataFrame):
    """Calibration of the primary-seed networks on the internal test partition and the external cohort."""
    rng = np.random.default_rng(BOOT_SEED)
    rows, curves = [], []
    for arch in ARCHS:
        it = load_internal(results, arch, PRIMARY_SEED)
        it = it[it["split"] == "test"]
        y, p = it["y_true"].to_numpy(), it["y_prob"].to_numpy()
        point = calibration_metrics(y, p)
        boots = stratified_boot(y, p, lambda yy, pp, ww: calibration_metrics(yy, pp, ww), N_BOOT_INTERNAL, rng)
        row = {"architecture": arch, "cohort": "internal test", "n": len(y), **point}
        for k in ("brier", "calibration_intercept", "calibration_slope", "ece"):
            row[f"{k}_lo"], row[f"{k}_hi"] = percentile_ci([b[k] for b in boots])
        rows.append(row)
        c = reliability_points(y, p); c.insert(0, "cohort", "internal test"); c.insert(0, "architecture", arch); curves.append(c)

        ex = load_external(results, arch, PRIMARY_SEED, meta)
        y, p, g = ex["y_true"].to_numpy(), ex["y_prob"].to_numpy(), ex["patient_id"].to_numpy()
        point = calibration_metrics(y, p)
        boots = cluster_boot(y, p, g, lambda yy, pp, ww: calibration_metrics(yy, pp, ww), N_BOOT_EXTERNAL, rng)
        row = {"architecture": arch, "cohort": "external", "n": len(y), **point}
        for k in ("brier", "calibration_intercept", "calibration_slope", "ece"):
            row[f"{k}_lo"], row[f"{k}_hi"] = percentile_ci([b[k] for b in boots])
        rows.append(row)
        c = reliability_points(y, p); c.insert(0, "cohort", "external"); c.insert(0, "architecture", arch); curves.append(c)
    return pd.DataFrame(rows), pd.concat(curves, ignore_index=True)


def near_duplicate_sensitivity(results: str) -> dict:
    """Internal test performance after removing test images that have a near-identical twin outside the test partition.

    The pipeline's audit lists every cross-partition pair whose 64-bit dHash
    differs by at most 4 bits and whose 32 x 32 thumbnails correlate at 0.95 or
    more.  Pairs at 0.98 or more were treated as the same picture and kept in
    one partition before splitting, so the listed pairs lie between 0.95 and
    0.98.  Here every test image that appears in a listed pair with a training
    or validation image is dropped and the metrics are recomputed.
    """
    tr = load_json(os.path.join(results, run_dir("efficientnet_b0", PRIMARY_SEED), "metrics", "efficientnet_b0_training.json"))
    audit = tr["near_duplicate_audit"]
    flagged = set()
    for pair in audit["pairs_listed"]:
        a, b = pair["a"], pair["b"]
        for me, other in ((a, b), (b, a)):
            if me["split"] == "test" and other["split"] != "test":
                flagged.add(stem_of(me["filepath"]))
    rng = np.random.default_rng(BOOT_SEED)
    out = {"pairs_listed": audit["pairs_listed_n"], "listed_pairs_with_different_labels": audit["listed_pairs_with_different_labels"],
           "test_images_with_a_twin_in_train_or_val": len(flagged), "models": {}}
    for arch in ARCHS:
        it = load_internal(results, arch, PRIMARY_SEED)
        thr = internal_eval(results, arch, PRIMARY_SEED)["test_metrics"]["threshold"]
        te = it[it["split"] == "test"]
        keep = te[~te["stem"].isin(flagged)]
        y, p = keep["y_true"].to_numpy(), keep["y_prob"].to_numpy()
        lo, hi = percentile_ci(stratified_boot(y, p, auc_stat, N_BOOT_INTERNAL, rng))
        full_auc = roc_auc_score(te["y_true"], te["y_prob"])
        out["models"][arch] = {"n_all": int(len(te)), "auc_all": float(full_auc),
                               "n_kept": int(len(keep)), "n_positive_kept": int(y.sum()),
                               "auc_kept": float(roc_auc_score(y, p)), "auc_kept_lo": lo, "auc_kept_hi": hi,
                               **{f"{k}_kept": v for k, v in binary_metrics(y, p, thr).items() if k in ("sensitivity", "specificity")}}
    return out


def external_subgroups(results: str, meta: pd.DataFrame) -> pd.DataFrame:
    """Pre-specified subgroups of the external cohort, copied from results/journal_summary.json.

    The subgroup analysis is a planned analysis (ANALYSIS_PLAN.md).  It is computed by
    scripts/journal_analysis.py with 2,000 patient-level bootstrap resamples.  This function
    only turns its rows for the primary network into a flat table for Fig. 4 and for the
    supplement, so that there is one single source for these numbers.
    """
    path = os.path.join(results, "journal_summary.json")
    if not os.path.exists(path):
        raise SystemExit("results/journal_summary.json is missing: run scripts/journal_analysis.py first")
    out = []
    for r in load_json(path)["subgroups"]["external"]["efficientnet_b0"]:
        name, _, level = r["subgroup"].partition(": ")
        ci = r["roc_auc_ci"] or [float("nan"), float("nan")]
        out.append({"subgroup": name, "level": level or "all", "n_images": r["n"], "n_patients": r["n_patients"],
                    "n_fractured": r["n_fractured"], "prevalence": r["prevalence"],
                    "auc": r["roc_auc"], "auc_lo": ci[0], "auc_hi": ci[1],
                    "sensitivity": r["sensitivity"], "specificity": r["specificity"]})
    return pd.DataFrame(out)


def external_operating_points(results: str, meta: pd.DataFrame) -> dict:
    """Operating points of the primary network on the external cohort.

    The first two thresholds were fixed on the internal validation partition and
    are the only valid external results.  The third is the threshold that
    maximises Youden's J on the external data themselves; it uses external
    labels and is reported only to show how far a locally re-tuned threshold
    could move the operating point.
    """
    arch = "efficientnet_b0"
    ex = load_external(results, arch, PRIMARY_SEED, meta)
    y, p = ex["y_true"].to_numpy(), ex["y_prob"].to_numpy()
    ev = load_json(os.path.join(results, run_dir(arch, PRIMARY_SEED), "metrics", f"{arch}_eval.json"))
    t_youden = ev["test_metrics"]["threshold"]
    t_high = ev["high_sensitivity_operating_point"]["threshold"]
    fpr, tpr, thr = roc_curve(y, p)
    j = int(np.argmax(tpr - fpr))
    out = {"frozen_youden": {"threshold": t_youden, **binary_metrics(y, p, t_youden)},
           "frozen_high_sensitivity": {"threshold": t_high, **binary_metrics(y, p, t_high)},
           "oracle_youden_on_external_labels": {"threshold": float(thr[j]), **binary_metrics(y, p, float(thr[j]))}}
    for k in out:
        out[k]["flagged_positive_rate"] = float((p >= out[k]["threshold"]).mean())
    return out


def external_strata_all_runs(results: str, meta: pd.DataFrame) -> pd.DataFrame:
    """External ROC-AUC of every run within the two strata that matter most for the interpretation.

    A cast is applied after a fracture has been diagnosed, so an image with a
    cast is almost always labelled fractured.  A network can therefore reach a
    pooled ROC-AUC well above chance by recognising casts.  This table reports,
    for all 15 runs, the pooled value next to the values within images without
    a cast, with a cast, from initial examinations and from follow-up
    examinations (point estimates only).
    """
    rows = []
    for arch in ARCHS:
        for seed in SEEDS:
            ex = load_external(results, arch, seed, meta)
            y, p = ex["y_true"].to_numpy(), ex["y_prob"].to_numpy()
            cast = (ex["cast"] == 1).to_numpy()
            initial = (ex["initial_exam"] == 1).to_numpy()
            rows.append({"architecture": arch, "train_seed": seed,
                         "auc_all": roc_auc_score(y, p),
                         "auc_no_cast": roc_auc_score(y[~cast], p[~cast]),
                         "auc_cast": roc_auc_score(y[cast], p[cast]),
                         "auc_initial_exam": roc_auc_score(y[initial], p[initial]),
                         "auc_follow_up_exam": roc_auc_score(y[~initial], p[~initial]),
                         "mean_probability_cast": float(p[cast].mean()),
                         "mean_probability_no_cast": float(p[~cast].mean())})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True, help="results folder written by the pipeline")
    ap.add_argument("--out", required=True, help="folder for the derived tables")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    meta = pd.read_csv(os.path.join(args.results, "external_dataset.csv"), encoding="utf-8-sig")

    per_run, agg = seeds_tables(args.results)
    per_run.to_csv(os.path.join(args.out, "seeds_per_run.csv"), index=False)
    agg.to_csv(os.path.join(args.out, "seeds_aggregate.csv"), index=False)

    calib, curves = calibration_tables(args.results, meta)
    calib.to_csv(os.path.join(args.out, "calibration.csv"), index=False)
    curves.to_csv(os.path.join(args.out, "calibration_curves.csv"), index=False)

    nd = near_duplicate_sensitivity(args.results)
    with open(os.path.join(args.out, "near_duplicate_sensitivity.json"), "w", encoding="utf-8") as fh:
        json.dump(nd, fh, indent=1)

    sub = external_subgroups(args.results, meta)
    sub.to_csv(os.path.join(args.out, "external_subgroups.csv"), index=False)

    strata = external_strata_all_runs(args.results, meta)
    strata.to_csv(os.path.join(args.out, "external_strata_all_runs.csv"), index=False)

    ops = external_operating_points(args.results, meta)
    with open(os.path.join(args.out, "external_operating_points.json"), "w", encoding="utf-8") as fh:
        json.dump(ops, fh, indent=1)

    # one flat file with the derived numbers that the manuscript quotes
    a = agg.set_index("architecture")
    c = calib.set_index(["architecture", "cohort"])
    numbers = {
        "seeds": {arch: {k: float(a.loc[arch, k]) for k in a.columns} for arch in ARCHS},
        "calibration_efficientnet_b0_internal": c.loc[("efficientnet_b0", "internal test")].to_dict(),
        "calibration_efficientnet_b0_external": c.loc[("efficientnet_b0", "external")].to_dict(),
        "near_duplicate_sensitivity": nd,
        "external_operating_points": ops,
    }
    with open(os.path.join(args.out, "paper_numbers.json"), "w", encoding="utf-8") as fh:
        json.dump(numbers, fh, indent=1, default=float)
    print("derived tables written to", args.out)


if __name__ == "__main__":
    main()
