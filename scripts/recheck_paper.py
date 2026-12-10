"""Independent recheck of the numbers printed in the filled paper.

Recomputes the headline values from the raw prediction file and the training
records with plain scikit-learn and SciPy (not with src.statistics, which
produced them), and checks that each value appears in the text of the compiled
PDF. Exit code 1 if any value is missing or disagrees.

Usage
-----
    python scripts/recheck_paper.py --results results/fracatlas_efficientnet_b0 \
        --r50 results/fracatlas_resnet50 --pdf paper_filled.pdf
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score


def delong_p(y, a, b) -> float:
    """DeLong (1988) from its O(mn) definition; independent of src.statistics."""
    def comps(p):
        x, z = p[y == 1], p[y == 0]
        psi = (x[:, None] > z[None, :]) + 0.5 * (x[:, None] == z[None, :])
        return psi.mean(1), psi.mean(0), psi.mean()
    v10a, v01a, auc_a = comps(a)
    v10b, v01b, auc_b = comps(b)
    s10, s01 = np.cov(np.vstack([v10a, v10b])), np.cov(np.vstack([v01a, v01b]))
    var = ((s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / len(v10a)
           + (s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]) / len(v01a))
    return float(2 * norm.sf(abs((auc_a - auc_b) / np.sqrt(var))))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--r50", required=True)
    ap.add_argument("--pdf", required=True)
    a = ap.parse_args()
    res, r50 = Path(a.results), Path(a.r50)
    text = subprocess.run(["pdftotext", a.pdf, "-"], capture_output=True, text=True).stdout
    flat = re.sub(r"-\n", "", text)
    flat = re.sub(r"\s+", " ", flat)

    allm = json.loads((res / "metrics" / "all_models.json").read_text())
    df = pd.read_csv(res / "predictions" / "all.csv")
    test = df[df.split == "test"]
    checks: list[tuple[str, str, bool]] = []

    def expect(label: str, value: str):
        checks.append((label, value, value in flat))

    preds = {}
    for m, g in test.groupby("model"):
        g = g.sort_values("path")
        y, p = g.y_true.values, g.y_prob.values
        thr = allm[m]["threshold"]
        yhat = (p >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
        preds[m] = (g.path.values, y, p, yhat)
        auc = roc_auc_score(y, p)
        expect(f"{m} ROC-AUC", f"{auc:.3f}")
        expect(f"{m} accuracy", f"{(tp + tn) / len(y):.3f}")
        expect(f"{m} sensitivity", f"{tp / (tp + fn):.3f}")
        expect(f"{m} specificity", f"{tn / (tn + fp):.3f}")
        if m == "efficientnet_b0":
            expect("confusion TP", f"TP {tp}")
            expect("confusion TN", f"TN {tn}")
            expect("confusion FP", f"FP {fp}")
            expect("confusion FN", f"FN {fn}")
            expect("precision", f"{tp / (tp + fp):.3f}")
            expect("F1", f"{2 * tp / (2 * tp + fp + fn):.3f}")
            expect("average precision", f"{average_precision_score(y, p):.3f}")
            expect("threshold", f"{thr:.3f}")
            expect("test size", f"On {len(y)} internal test images")

    # McNemar recomputed from the paired decisions.
    ref = preds["efficientnet_b0"]
    for m in ("LogisticRegression", "RandomForest", "resnet50"):
        o = preds[m]
        assert (o[0] == ref[0]).all()
        ra, rb = ref[3] == ref[1], o[3] == o[1]
        b01, b10 = int((ra & ~rb).sum()), int((~ra & rb).sum())
        pv = binomtest(min(b01, b10), b01 + b10, 0.5).pvalue if b01 + b10 else 1.0
        expect(f"McNemar p {m}", "< 0.001" if pv < 0.001 else f"{pv:.3f}")
        dp = delong_p(ref[1], ref[2], o[2])
        expect(f"DeLong p {m}", "< 0.001" if dp < 0.001 else f"{dp:.3f}")
        d = roc_auc_score(ref[1], ref[2]) - roc_auc_score(o[1], o[2])
        expect(f"delta AUC {m}", f"+{d:.3f}" if d >= 0 else f"{d:.3f}")

    for arch, d in (("efficientnet_b0", res), ("resnet50", r50)):
        tr = json.loads((d / "metrics" / f"{arch}_training.json").read_text())
        if arch == "efficientnet_b0":
            expect("epochs run", f"Training ran {tr['epochs_run']} epochs")
            expect("best val AUC", f"{tr['best_val_auc']:.4f}")
            expect("best epoch (1-based)", f"at epoch {tr['best_epoch'] + 1}")
            cb = tr["class_balance"]
            for s in ("train", "val", "test"):
                expect(f"{s} n", f"{cb[s]['n']:,}")
            a_ = tr["data_audit"]
            expect("images kept", f"{a_['n_included']:,} images")
            expect("undecodable", f"{len(a_['excluded_unreadable'])} could not be decoded")
            expect("groups", f"{a_['same_picture_groups']} groups")
            expect("flagged pairs", f"flagged {tr['near_duplicate_audit']['flagged_pairs']} cross-partition")

    tim = json.loads((res / "metrics" / "inference_timing.json").read_text())
    expect("latency EfficientNet-B0", f"{tim['efficientnet_b0']['mean_ms']:.1f} ms")
    expect("latency ResNet-50", f"{tim['resnet50']['mean_ms']:.1f}")

    meta_hw = json.loads((res / "metrics" / "hardware_subgroup.json").read_text())
    expect("AUC without hardware", f"{meta_hw['efficientnet_b0']['without_hardware']['roc_auc']:.3f}")

    bad = [c for c in checks if not c[2]]
    for label, value, ok in checks:
        print(f"{'ok ' if ok else 'MISSING'}  {label:28s} {value}")
    print(f"\n{len(checks) - len(bad)} of {len(checks)} recomputed values found in the PDF")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
