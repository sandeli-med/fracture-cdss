"""The post hoc analyses reported in the paper are programs, so they are tested."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ifp = _load("inspect_flagged_pairs")
hws = _load("hardware_subgroup")


def test_interior_correlation_separates_a_recropped_copy_from_another_exposure():
    rng = np.random.default_rng(1)
    base = rng.normal(size=(120, 100)).cumsum(0).cumsum(1)
    copy = base.copy()
    copy[-6:, :] = 255.0                      # a different border only
    copy[:, -6:] = 0.0
    other = base + rng.normal(scale=base.std(), size=base.shape)
    assert ifp.interior_correlation(base, copy) > 0.999
    assert ifp.interior_correlation(base, other) < 0.9
    assert ifp.interior_correlation(base, base[:-1]) is None


def test_hardware_subgroup_rescores_without_implants(tmp_path, monkeypatch):
    res = tmp_path / "run"
    (res / "metrics").mkdir(parents=True)
    (res / "predictions").mkdir()
    rng = np.random.default_rng(0)
    ids = [f"IMG{i:07d}" for i in range(80)]
    y = np.array([1] * 20 + [0] * 60)
    hw = np.array([1] * 5 + [0] * 75)        # five implants, all fractured
    rows = []
    for m in ("efficientnet_b0", "resnet50"):
        p = np.clip(0.3 * y + 0.7 * hw + rng.uniform(0, 0.6, 80), 0, 1)
        rows += [{"model": m, "split": "test", "path": f"/x/{i}.jpg", "y_true": int(t),
                  "y_prob": float(q)} for i, t, q in zip(ids, y, p)]
    pd.DataFrame(rows).to_csv(res / "predictions" / "all.csv", index=False)
    (res / "metrics" / "all_models.json").write_text(json.dumps(
        {"efficientnet_b0": {"threshold": 0.5}, "resnet50": {"threshold": 0.5}}))
    pd.DataFrame({"image_id": [f"{i}.jpg" for i in ids], "hardware": hw,
                  "fractured": y}).to_csv(tmp_path / "dataset.csv", index=False)
    monkeypatch.setattr(sys, "argv", ["x", "--results", str(res),
                                      "--csv", str(tmp_path / "dataset.csv"), "--n-boot", "100"])
    hws.main()
    out = json.loads((res / "metrics" / "hardware_subgroup.json").read_text())
    assert out["test_counts"] == {"with_hardware": 5, "with_hardware_fractured": 5,
                                  "without_hardware": 75, "without_hardware_fractured": 15}
    e = out["efficientnet_b0"]
    assert e["all"]["n"] == 80 and e["without_hardware"]["n"] == 75
    assert e["without_hardware"]["roc_auc"] < e["all"]["roc_auc"]
