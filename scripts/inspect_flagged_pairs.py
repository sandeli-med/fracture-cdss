"""Second look at the cross-partition pairs listed by the near-duplicate audit.

The audit compares 32 x 32 thumbnails, so a border artefact can push a true
copy just below the same-picture cutoff. This script compares each listed pair
at full resolution (central 80 %, shifts up to 4 pixels), names the pairs whose
interior correlation reaches --copy-corr, and re-scores the test set without
the test-side member of those pairs.

Usage
-----
    python scripts/inspect_flagged_pairs.py --results results/fracatlas_efficientnet_b0 \
        --root /path/to/FracAtlas
Writes metrics/flagged_pairs_full_resolution.json and
metrics/sensitivity_cross_partition_copy.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.statistics import delong_roc_test  # noqa: E402


def interior_correlation(a: np.ndarray, b: np.ndarray, shift: int = 4) -> float | None:
    if a.shape != b.shape:
        return None
    h, w = a.shape
    m = int(0.1 * min(h, w))
    best = -1.0
    ref = b[m:h - m, m:w - m].ravel()
    for dy in range(-shift, shift + 1, 2):
        for dx in range(-shift, shift + 1, 2):
            cur = a[m + dy:h - m + dy, m + dx:w - m + dx].ravel()
            best = max(best, float(np.corrcoef(cur, ref)[0, 1]))
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--arch", default="efficientnet_b0")
    ap.add_argument("--copy-corr", type=float, default=0.99)
    args = ap.parse_args()
    res, root = Path(args.results), Path(args.root)
    tr = json.loads((res / "metrics" / f"{args.arch}_training.json").read_text())
    pairs = tr["near_duplicate_audit"]["pairs_listed"]

    def load(fp: str) -> np.ndarray:
        p = Path(fp)
        p = p if p.is_absolute() else root / p
        return np.asarray(Image.open(p).convert("L"), dtype=float)

    rows = []
    for p in pairs:
        c = interior_correlation(load(p["a"]["filepath"]), load(p["b"]["filepath"]))
        rows.append({"a": Path(p["a"]["filepath"]).stem, "a_split": p["a"]["split"],
                     "a_label": p["a"].get("label"), "b": Path(p["b"]["filepath"]).stem,
                     "b_split": p["b"]["split"], "b_label": p["b"].get("label"),
                     "hamming": p["hamming"], "thumbnail_correlation": p.get("correlation"),
                     "full_resolution_correlation": c})
    rows.sort(key=lambda r: -(r["full_resolution_correlation"] or -2))
    copies = [r for r in rows if (r["full_resolution_correlation"] or -2) >= args.copy_corr]
    gap_next = rows[len(copies)]["full_resolution_correlation"] if len(rows) > len(copies) else None
    (res / "metrics" / "flagged_pairs_full_resolution.json").write_text(json.dumps(
        {"pairs_checked": len(rows), "copy_corr": args.copy_corr, "copies": copies,
         "highest_correlation_below_cutoff": gap_next, "pairs": rows}, indent=1))

    test_ids = {r[s] for r in copies for s in ("a", "b") if r[f"{s}_split"] == "test"}
    df = pd.read_csv(res / "predictions" / "all.csv")
    t = df[df.split == "test"].copy()
    t["id"] = t.path.map(lambda s: Path(s).stem)
    out = {"removed_test_images": sorted(test_ids)}
    for key, s in (("all", t), ("without_copies", t[~t.id.isin(test_ids)])):
        block = {"n": int(s.id.nunique())}
        for m, g in s.groupby("model"):
            block[m] = float(roc_auc_score(g.y_true, g.y_prob))
        e = s[s.model == "efficientnet_b0"].sort_values("path")
        r = s[s.model == "resnet50"].sort_values("path")
        if len(e) and len(r):
            assert (e.path.values == r.path.values).all()
            block["delong_efficientnet_b0_vs_resnet50"] = delong_roc_test(
                e.y_true.values, e.y_prob.values, r.y_prob.values)
        out[key] = block
    (res / "metrics" / "sensitivity_cross_partition_copy.json").write_text(
        json.dumps(out, indent=1, default=float))
    print(f"{len(copies)} copy pair(s) at full-resolution r >= {args.copy_corr}; "
          f"next highest r = {gap_next}")
    for k in ("all", "without_copies"):
        print(k, {m: round(v, 4) for m, v in out[k].items() if isinstance(v, float)})


if __name__ == "__main__":
    main()
