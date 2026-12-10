"""
Metrics and inferential statistics.

Methodology
-----------
* Point estimates alone are not reportable. Every headline metric is
  accompanied by a percentile bootstrap CI (default 2000 resamples, 95%).
* Operating threshold is chosen on the VALIDATION set and then applied,
  frozen, to test. Selecting it on test inflates sensitivity/specificity.
* DeLong's test is used for paired AUC comparison (correlated ROC curves on
  the same test set). A naive two-sample t-test on AUCs is invalid here
  because the models are evaluated on identical cases.
"""
from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score, roc_curve,
    precision_recall_curve,
)


def select_threshold(y_true: np.ndarray, y_prob: np.ndarray, strategy: str = "youden",
                     fixed: float = 0.5) -> float:
    """Pick an operating point. MUST be called on validation data only."""
    if strategy == "fixed":
        return float(fixed)
    if strategy == "youden":
        fpr, tpr, thr = roc_curve(y_true, y_prob)
        return float(thr[int(np.argmax(tpr - fpr))])
    if strategy == "f1":
        prec, rec, thr = precision_recall_curve(y_true, y_prob)
        f1 = 2 * prec * rec / (prec + rec + 1e-12)
        return float(thr[int(np.argmax(f1[:-1]))])
    raise ValueError(f"unknown strategy {strategy!r}")


def select_threshold_at_sensitivity(y_true: np.ndarray, y_prob: np.ndarray,
                                    target: float = 0.95) -> dict:
    """Highest threshold whose sensitivity reaches ``target``. VALIDATION only.

    Youden's J weights a missed fracture and a false alarm equally. In triage
    the first costs more, so a second, high-sensitivity operating point is
    reported. Like the primary threshold it is chosen on validation data and
    then frozen; the sensitivity actually obtained on test is whatever it is,
    and is reported with its interval.
    """
    if not 0 < target <= 1:
        raise ValueError("target sensitivity must be in (0, 1]")
    y_true = np.asarray(y_true).astype(int)
    if len(np.unique(y_true)) < 2:
        raise ValueError("need both classes to select a threshold")
    # drop_intermediate=False keeps every candidate threshold, so the highest
    # one that reaches the target is returned exactly.
    fpr, tpr, thr = roc_curve(y_true, y_prob, drop_intermediate=False)
    i = int(np.flatnonzero(tpr >= target - 1e-12)[0])
    return {"target_sensitivity": float(target), "threshold": float(thr[i]),
            "val_sensitivity": float(tpr[i]), "val_specificity": float(1.0 - fpr[i])}


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    """Full metric panel at a fixed threshold."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    spec = tn / (tn + fp) if (tn + fp) else float("nan")

    out = {
        "threshold": float(threshold),
        "n": int(len(y_true)),
        "n_positive": int(y_true.sum()),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall_sensitivity": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(spec),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
    # AUC is undefined for a single-class ground truth.
    if len(np.unique(y_true)) == 2:
        out["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        out["pr_auc"] = float(average_precision_score(y_true, y_prob))
        out["prevalence"] = float(y_true.mean())
    else:
        out["roc_auc"] = out["pr_auc"] = None
    return out


def bootstrap_ci(y_true: np.ndarray, y_prob: np.ndarray, threshold: float,
                 n_boot: int = 2000, ci: float = 0.95, seed: int = 42,
                 groups: np.ndarray | None = None) -> dict:
    """Percentile bootstrap CIs; cluster bootstrap when ``groups`` is given.

    With ``groups`` (e.g. patient ids), whole patients are resampled, because
    images of one patient are correlated and an image-level bootstrap then
    understates the variance. GRAZPEDWRI-DX averages ~3.3 images per patient.
    """
    if groups is not None:
        return _cluster_bootstrap_ci(y_true, y_prob, threshold, n_boot, ci, seed,
                                     np.asarray(groups))
    return _stratified_bootstrap_ci(y_true, y_prob, threshold, n_boot, ci, seed)


_CI_KEYS = ["accuracy", "precision", "recall_sensitivity", "specificity",
            "f1", "roc_auc", "pr_auc"]


def _summarise(acc: dict, n_boot: int, ci: float) -> dict:
    alpha = (1 - ci) / 2
    out = {}
    for k, vals in acc.items():
        if vals:
            a = np.asarray(vals)
            out[k] = {"mean": float(a.mean()),
                      "ci_low": float(np.percentile(a, 100 * alpha)),
                      "ci_high": float(np.percentile(a, 100 * (1 - alpha))),
                      "n_valid": len(vals)}
    out["n_bootstrap"] = n_boot
    out["ci_level"] = ci
    return out


def _cluster_bootstrap_ci(y_true, y_prob, threshold, n_boot, ci, seed, groups) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    if len(np.unique(y_true)) < 2:
        return {"error": "single-class ground truth; CIs undefined"}
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == g) for g in range(len(uniq))]
    acc: dict[str, list[float]] = {k: [] for k in _CI_KEYS}
    skipped = 0
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([members[g] for g in pick])
        if len(np.unique(y_true[idx])) < 2:
            skipped += 1
            continue
        m = compute_metrics(y_true[idx], y_prob[idx], threshold)
        for k in _CI_KEYS:
            v = m.get(k)
            if v is not None and not np.isnan(v):
                acc[k].append(v)
    out = _summarise(acc, n_boot, ci)
    out["resampling_unit"] = f"cluster ({len(uniq)} groups)"
    out["single_class_replicates_skipped"] = skipped
    return out


def _stratified_bootstrap_ci(y_true: np.ndarray, y_prob: np.ndarray, threshold: float,
                             n_boot: int = 2000, ci: float = 0.95, seed: int = 42) -> dict:
    """Stratified percentile bootstrap CIs for every scalar metric.

    Stratified resampling preserves class prevalence across replicates, which
    matters at FracAtlas's ~18% positive rate: unstratified resampling can
    produce single-class replicates where AUC is undefined.
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(y_true == 1)
    neg_idx = np.flatnonzero(y_true == 0)
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        return {"error": "single-class ground truth; CIs undefined"}

    keys = ["accuracy", "precision", "recall_sensitivity", "specificity",
            "f1", "roc_auc", "pr_auc"]
    acc: dict[str, list[float]] = {k: [] for k in keys}

    for _ in range(n_boot):
        idx = np.concatenate([
            rng.choice(pos_idx, len(pos_idx), replace=True),
            rng.choice(neg_idx, len(neg_idx), replace=True),
        ])
        m = compute_metrics(y_true[idx], y_prob[idx], threshold)
        for k in keys:
            v = m.get(k)
            if v is not None and not np.isnan(v):
                acc[k].append(v)

    alpha = (1 - ci) / 2
    out = {}
    for k, vals in acc.items():
        if vals:
            a = np.asarray(vals)
            out[k] = {
                "mean": float(a.mean()),
                "ci_low": float(np.percentile(a, 100 * alpha)),
                "ci_high": float(np.percentile(a, 100 * (1 - alpha))),
                "n_valid": len(vals),
            }
    out["n_bootstrap"] = n_boot
    out["ci_level"] = ci
    return out


# ---------------------------------------------------------------- DeLong ----
def _midrank(x: np.ndarray) -> np.ndarray:
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(N, dtype=float)
    out[J] = T
    return out


def delong_roc_test(y_true: np.ndarray, prob_a: np.ndarray, prob_b: np.ndarray) -> dict:
    """Two-sided DeLong test for two correlated ROC AUCs.

    Returns AUCs, their difference, z and p. Reference: DeLong et al.,
    Biometrics 44(3):837-845, 1988; fast implementation after Sun & Xu,
    IEEE Signal Processing Letters 21(11):1389-1393, 2014.
    """
    y_true = np.asarray(y_true).astype(int)
    order = np.argsort(-y_true)  # positives first
    label = y_true[order]
    m = int(label.sum())
    n = len(label) - m
    if m == 0 or n == 0:
        return {"error": "need both classes"}

    preds = np.vstack([np.asarray(prob_a)[order], np.asarray(prob_b)[order]])
    k = preds.shape[0]
    tx = np.empty([k, m]); ty = np.empty([k, n]); tz = np.empty([k, m + n])
    for r in range(k):
        tx[r] = _midrank(preds[r, :m])
        ty[r] = _midrank(preds[r, m:])
        tz[r] = _midrank(preds[r, :])
    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.cov(v01); sy = np.cov(v10)
    delongcov = sx / m + sy / n

    L = np.array([[1, -1]])
    # NumPy >= 2.0 refuses float() on a (1,1) array; .item() is the portable form.
    var = float(np.asarray(L @ delongcov @ L.T).item())
    diff = float(aucs[0] - aucs[1])
    if var <= 0:
        return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]),
                "difference": diff, "z": None, "p_value": None,
                "note": "degenerate variance"}
    z = diff / np.sqrt(var)
    return {
        "auc_a": float(aucs[0]), "auc_b": float(aucs[1]),
        "difference": diff, "z": float(z),
        "p_value": float(2 * stats.norm.sf(abs(z))),
        "test": "DeLong (paired, two-sided)",
    }


def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    """Exact McNemar test on paired binary predictions."""
    y_true = np.asarray(y_true).astype(int)
    a_ok = (np.asarray(pred_a).astype(int) == y_true)
    b_ok = (np.asarray(pred_b).astype(int) == y_true)
    b01 = int(np.sum(a_ok & ~b_ok))
    b10 = int(np.sum(~a_ok & b_ok))
    if b01 + b10 == 0:
        return {"b01": 0, "b10": 0, "p_value": 1.0, "test": "McNemar (exact)"}
    p = float(stats.binomtest(b01, b01 + b10, 0.5).pvalue)
    return {"b01": b01, "b10": b10, "p_value": p, "test": "McNemar (exact)"}
