"""Regression tests for the defects found in the November 2026 review.

Each test fails on the code as it was submitted for review and passes after
the fix, so a reintroduced defect is caught.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from src.config import Config
from src.dataset import load_radiograph, near_duplicate_audit
from src.models import build_model
from src.statistics import bootstrap_ci


def _png16(path, seed=0):
    rng = np.random.default_rng(seed)
    a = (np.linspace(0, 65535, 64 * 64).reshape(64, 64)
         + rng.normal(0, 500, (64, 64))).clip(0, 65535).astype(np.uint16)
    Image.fromarray(a).save(path)
    return path


# ------------------------------------------------------------ 16-bit images
def test_16bit_png_is_rescaled_not_clipped(tmp_path):
    """GRAZPEDWRI-DX is 16-bit; PIL's convert('RGB') clips it to white."""
    p = _png16(tmp_path / "a.png")
    assert Image.open(p).mode.startswith("I")
    a = np.asarray(load_radiograph(p))[..., 0]
    assert (a == 255).mean() < 0.05, "16-bit image saturated to white"
    assert a.std() > 40, "dynamic range lost"


def test_8bit_image_is_unchanged(tmp_path):
    a = (np.arange(64 * 64) % 256).reshape(64, 64).astype(np.uint8)
    Image.fromarray(a, mode="L").save(tmp_path / "b.png")
    out = np.asarray(load_radiograph(tmp_path / "b.png"))[..., 0]
    assert np.array_equal(out, a)


def test_texture_baseline_reads_16bit(tmp_path):
    from src.baselines import load_gray
    g = load_gray(str(_png16(tmp_path / "c.png")), 32)
    assert (g == 255).mean() < 0.05


# ------------------------------------------------------------ VGG head
def test_vgg_head_is_global_average_pooled():
    """Paper: every CNN shares GAP -> Dense(128) -> Dropout -> 1."""
    net = build_model("vgg16", pretrained=False)
    assert net.classifier.net[0].in_features == 512
    assert net(torch.randn(1, 3, 64, 64)).shape == (1, 1)


# ------------------------------------------------------------ bootstrap
def test_cluster_bootstrap_is_wider_for_correlated_images():
    """Duplicating each case 4x must not shrink a patient-level interval."""
    rng = np.random.default_rng(0)
    y = rng.binomial(1, 0.5, 80)
    p = np.clip(0.5 + 0.25 * (y - 0.5) + rng.normal(0, 0.25, 80), 0, 1)
    yy, pp, g = np.repeat(y, 4), np.repeat(p, 4), np.repeat(np.arange(80), 4)
    img = bootstrap_ci(yy, pp, 0.5, 300, 0.95, 1)["roc_auc"]
    clu = bootstrap_ci(yy, pp, 0.5, 300, 0.95, 1, groups=g)["roc_auc"]
    assert (clu["ci_high"] - clu["ci_low"]) > 1.5 * (img["ci_high"] - img["ci_low"])


# ------------------------------------------------------------ near-duplicates
def test_near_duplicate_audit_finds_a_copied_image(tmp_path):
    a = (np.random.default_rng(1).random((64, 64)) * 255).astype(np.uint8)
    b = (np.random.default_rng(2).random((64, 64)) * 255).astype(np.uint8)
    for n, arr in (("x.png", a), ("y.png", a), ("z.png", b)):
        Image.fromarray(arr, mode="L").save(tmp_path / n)
    rep = near_duplicate_audit({"train": pd.DataFrame({"filepath": ["x.png"]}),
                                "test": pd.DataFrame({"filepath": ["y.png", "z.png"]})},
                               tmp_path)
    assert rep["cross_partition_pairs"]["train&test"] == 1


# ------------------------------------------------------------ early stopping
def _tiny_dataset(tmp_path, n=40):
    rng = np.random.default_rng(3)
    rows = []
    for i in range(n):
        arr = (rng.random((32, 32)) * 255).astype(np.uint8)
        Image.fromarray(arr, mode="L").save(tmp_path / f"{i}.png")
        rows.append({"filepath": f"{i}.png", "label": i % 2, "patient_id": i})
    return pd.DataFrame(rows)


def test_early_stopping_never_fires_before_backbone_is_unfrozen(tmp_path):
    """Patience 1 < 4 head-only epochs: the old loop stopped in stage 1."""
    from src.train import train
    cfg = Config()
    cfg.data.image_size = 32
    cfg.model.architecture = "smallcnn"
    cfg.model.pretrained = True        # makes the run staged (smallcnn has no weights)
    cfg.train.epochs = 6
    cfg.train.head_only_epochs = 4
    cfg.train.early_stopping_patience = 1
    cfg.train.batch_size = 8
    cfg.train.num_workers = 0
    res = train(cfg, _tiny_dataset(tmp_path), tmp_path, tmp_path / "out")
    assert res["summary"]["epochs_run"] > cfg.train.head_only_epochs
    pred = pd.read_csv(tmp_path / "out" / "predictions" / "smallcnn.csv")
    assert set(pred.split) == {"val", "test"}
    assert "near_duplicate_audit" in res["summary"]


# ------------------------------------------------------------ integration
def test_evaluate_writes_paired_comparisons(tmp_path, monkeypatch):
    """The original evaluate.main never called compare_models."""
    import src.evaluate as ev
    rng = np.random.default_rng(4)
    rows = []
    for split, n in (("val", 60), ("test", 60)):
        y = rng.binomial(1, 0.4, n)
        for m, noise in (("efficientnet_b0", 0.2), ("resnet50", 0.3), ("RandomForest", 0.4)):
            p = np.clip(y * 0.5 + 0.25 + rng.normal(0, noise, n), 0, 1)
            rows.append(pd.DataFrame({"model": m, "split": split,
                                      "path": [f"{i:03d}" for i in range(n)],
                                      "y_true": y, "y_prob": p}))
    pd.concat(rows).to_csv(tmp_path / "all.csv", index=False)
    (tmp_path / "c.yaml").write_text(
        f"output_dir: {tmp_path/'o'}\neval:\n  bootstrap_n: 50\n")
    monkeypatch.setattr(sys, "argv", ["x", "--config", str(tmp_path / "c.yaml"),
                                      "--predictions", str(tmp_path / "all.csv")])
    ev.main()
    out = json.loads((tmp_path / "o" / "metrics" / "all_models.json").read_text())
    assert out["reference"] == "efficientnet_b0"
    assert set(out["comparisons"]) == {"efficientnet_b0_vs_resnet50",
                                       "efficientnet_b0_vs_RandomForest"}
    assert "metrics" in out["resnet50"] and "ci" in out["resnet50"]


def test_collect_refuses_misaligned_predictions():
    from src.collect_predictions import check_alignment
    a = pd.DataFrame({"model": "A", "split": "test", "path": ["1", "2"], "y_true": [0, 1]})
    b = pd.DataFrame({"model": "B", "split": "test", "path": ["1", "3"], "y_true": [0, 1]})
    with pytest.raises(RuntimeError):
        check_alignment(pd.concat([a, b]))


# ------------------------------------------------------------ external test
def test_external_test_end_to_end_on_16bit_patient_data(tmp_path, monkeypatch):
    """Runs src.external_test.main: 16-bit images, several images per patient.

    Guards three review defects at once: 16-bit loading, the missing
    predictions/ folder (crash), and patient-clustered intervals (M45).
    """
    import src.external_test as ext
    root = tmp_path / "graz"
    (root / "images").mkdir(parents=True)
    rng = np.random.default_rng(5)
    rows = []
    for pid in range(12):
        f = int(rng.random() < 0.6)
        for n in range(3):
            stem = f"{pid:04d}_{100 + pid}_{n:02d}_WRI-R1_AP"
            a = (rng.random((32, 32)) * 65535).astype(np.uint16)
            Image.fromarray(a).save(root / "images" / f"{stem}.png")
            rows.append({"filestem": stem, "fracture_visible": f if f else np.nan})
    pd.DataFrame(rows).to_csv(root / "dataset.csv", index=False)
    net = build_model("smallcnn", pretrained=False)
    torch.save({"state_dict": net.state_dict(), "arch": "smallcnn", "epoch": 0},
               tmp_path / "ck.pt")
    (tmp_path / "int.json").write_text(json.dumps(
        {"test_metrics": {"threshold": 0.5, "roc_auc": 0.7, "prevalence": 0.2}}))
    (tmp_path / "c.yaml").write_text(
        f"output_dir: {tmp_path/'o'}\ndata:\n  image_size: 32\n"
        "model:\n  architecture: smallcnn\n  pretrained: false\n"
        "train:\n  num_workers: 0\n  batch_size: 8\neval:\n  bootstrap_n: 50\n")
    monkeypatch.setattr(sys, "argv", [
        "x", "--config", str(tmp_path / "c.yaml"), "--checkpoint", str(tmp_path / "ck.pt"),
        "--external-root", str(root), "--internal-eval", str(tmp_path / "int.json")])
    ext.main()
    res = json.loads((tmp_path / "o" / "metrics" / "external_grazpedwri_eval.json").read_text())
    assert res["n_patients"] == 12
    assert res["bootstrap_ci"]["resampling_unit"].startswith("cluster (12")
    assert (tmp_path / "o" / "predictions" / "external_grazpedwri_predictions.csv").exists()
