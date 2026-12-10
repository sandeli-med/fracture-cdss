"""Regression tests for the defects found in the November 2026 execution audit.

None of these defects was visible to the 79 earlier tests, to the 46-mutant
campaign or to the synthetic end-to-end run. They concern what the PUBLIC
RELEASES actually contain and what a GPU machine actually does:

* FracAtlas ships JPEG files whose stream is truncated (they open, then fail
  to decode) and two images that sit in both class folders;
* the multi-seed stage of run_all.sh called options that train.py did not have;
* latency was timed on "cuda if available" and reported as CPU inference;
* a checkpoint holding a NumPy scalar cannot be reloaded by torch >= 2.6;
* a PNG not listed in the GRAZPEDWRI-DX dataset.csv was read as a negative.

Each test fails on the code as uploaded and passes after the fix.
"""
from __future__ import annotations

import http.server
import importlib.util
import inspect
import json
import socketserver
import sys
import threading
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from src.config import Config
from src.dataset import (is_readable, load_fracatlas_manifest,
                         load_grazpedwri_manifest, near_duplicate_audit)
from src.statistics import compute_metrics, select_threshold_at_sensitivity

ROOT = Path(__file__).resolve().parents[1]


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------ FracAtlas ----
def _fracatlas_like(tmp_path: Path, with_csv: bool = True, n: int = 12,
                    n_pos: int = 3) -> Path:
    """Default: 12 images, 0-2 fractured, 3-11 not. IMG5 also sits in Fractured/,
    IMG7 is truncated, IMG9 sits in Non_fractured/ while the CSV says fractured.
    (With other sizes the three defects sit at n_pos+2, n_pos+4, n_pos+6.)"""
    root = tmp_path / "FracAtlas"
    for sub in ("Fractured", "Non_fractured"):
        (root / "images" / sub).mkdir(parents=True)
    rng = np.random.default_rng(0)
    rows = []
    both, trunc, clash = (f"IMG{n_pos + k:07d}.jpg" for k in (2, 4, 6))
    for i in range(n):
        frac = i < n_pos
        name = f"IMG{i:07d}.jpg"
        arr = (rng.random((96, 96)) * 255).astype(np.uint8)
        Image.fromarray(arr, mode="L").save(
            root / "images" / ("Fractured" if frac else "Non_fractured") / name, quality=95)
        rows.append({"image_id": name, "hand": 1, "leg": 0, "fractured": int(frac)})
    neg = root / "images" / "Non_fractured"
    (root / "images" / "Fractured" / both).write_bytes((neg / both).read_bytes())
    raw = (neg / trunc).read_bytes()
    (neg / trunc).write_bytes(raw[: len(raw) // 2])
    rows[n_pos + 6]["fractured"] = 1                 # folder says 0, CSV says 1
    if with_csv:
        pd.DataFrame(rows).to_csv(root / "dataset.csv", index=False)
    return root


def test_truncated_jpeg_opens_but_does_not_decode(tmp_path):
    """The reason a header check is not enough."""
    root = _fracatlas_like(tmp_path)
    bad = root / "images" / "Non_fractured" / "IMG0000007.jpg"
    Image.open(bad)                                   # header parses: no error
    ok, err = is_readable(bad)
    assert not ok and "truncated" in err.lower()
    assert is_readable(root / "images" / "Non_fractured" / "IMG0000006.jpg")[0]


def test_fracatlas_excludes_unreadable_images_and_lists_them(tmp_path):
    """Kills M47. The uploaded loader kept the file; training died in epoch 0."""
    m = load_fracatlas_manifest(_fracatlas_like(tmp_path))
    audit = m.attrs["audit"]
    assert "IMG0000007" not in set(m.image_id)
    assert [u["image_id"] for u in audit["excluded_unreadable"]] == ["IMG0000007"]
    assert audit["excluded_unreadable"][0]["label"] == 0
    assert audit["excluded_unreadable_positive"] == 0
    for p in m.filepath:                              # everything kept decodes
        assert is_readable(tmp_path / "FracAtlas" / p)[0]


def test_fracatlas_image_in_both_class_folders_is_kept_once_with_csv_label(tmp_path):
    """Kills M48. Globbing both folders kept one positive and one negative copy."""
    m = load_fracatlas_manifest(_fracatlas_like(tmp_path))
    audit = m.attrs["audit"]
    assert m.image_id.is_unique
    row = m[m.image_id == "IMG0000005"]
    assert len(row) == 1 and int(row.label.iloc[0]) == 0
    assert row.filepath.iloc[0].replace("\\", "/") == "images/Non_fractured/IMG0000005.jpg"
    assert audit["in_both_class_folders"] == ["IMG0000005"]
    assert audit["label_source"].startswith("dataset.csv")
    assert audit["files_found"] == 13 and audit["unique_image_ids"] == 12


def test_fracatlas_folder_csv_conflict_is_excluded_not_guessed(tmp_path):
    m = load_fracatlas_manifest(_fracatlas_like(tmp_path))
    audit = m.attrs["audit"]
    assert "IMG0000009" not in set(m.image_id)
    assert audit["excluded_folder_csv_conflict"] == ["IMG0000009"]
    assert audit["n_excluded"] == 2 and audit["n_included"] == len(m) == 10
    assert audit["included_positive"] == 3 == int(m.label.sum())


def test_fracatlas_without_csv_drops_the_ambiguous_image(tmp_path):
    m = load_fracatlas_manifest(_fracatlas_like(tmp_path, with_csv=False))
    audit = m.attrs["audit"]
    assert audit["label_source"].startswith("class folders")
    assert audit["excluded_ambiguous_label"] == ["IMG0000005"]
    assert "IMG0000005" not in set(m.image_id) and m.image_id.is_unique


def test_real_fracatlas_csv_schema_is_understood(tmp_path):
    """The loader must read the column names of the real release
    (image_id with extension, fractured as 0/1)."""
    root = _fracatlas_like(tmp_path)
    cols = list(pd.read_csv(root / "dataset.csv").columns)
    assert "image_id" in cols and "fractured" in cols
    m = load_fracatlas_manifest(root)
    assert set(m.label.unique()) == {0, 1} and "hand" in m.columns


# ---------------------------------------------------------------- split ----
def test_image_level_split_is_stratified_by_label_as_the_paper_states():
    """Kills M54. FracAtlas has no patient id, so every image is its own group.
    GroupShuffleSplit then drew an UNSTRATIFIED split (16.2% positives in
    training, 20.7% in test) although the paper says "stratified by label"."""
    from src.dataset import grouped_split
    n, pos = 4083, 717                                   # the published class counts
    df = pd.DataFrame({"filepath": [f"IMG{i:07d}.jpg" for i in range(n)],
                       "label": [1] * pos + [0] * (n - pos)})
    df["patient_id"] = df["filepath"].str[:-4]           # one image per "patient"
    tr, va, te = grouped_split(df, 0.15, 0.15, 42, "patient_id")
    rates = [d.label.mean() for d in (tr, va, te)]
    assert max(rates) - min(rates) < 0.003, f"not stratified: {rates}"
    assert len(tr) + len(va) + len(te) == n
    assert abs(len(te) / n - 0.15) < 0.002 and abs(len(va) / n - 0.15) < 0.002
    assert not (set(tr.filepath) & set(te.filepath)) and not (set(va.filepath) & set(te.filepath))


def test_grouping_still_applies_when_a_patient_has_several_images():
    """The stratified branch must not swallow a genuine grouped split."""
    from src.dataset import grouped_split
    rng = np.random.default_rng(8)
    pid = np.repeat(np.arange(200), 3)
    df = pd.DataFrame({"filepath": [f"{i}.png" for i in range(600)],
                       "label": rng.binomial(1, 0.4, 600), "patient_id": pid})
    tr, va, te = grouped_split(df, 0.15, 0.15, 0, "patient_id")
    assert not (set(tr.patient_id) & set(te.patient_id))
    assert not (set(tr.patient_id) & set(va.patient_id))
    assert not (set(va.patient_id) & set(te.patient_id))


def test_grouped_split_rejects_a_partition_with_a_single_class():
    """Kills M04 on the grouped branch, where the guard is the only protection
    (the stratified branch is refused by scikit-learn itself)."""
    from src.dataset import grouped_split
    df = pd.DataFrame({"filepath": [f"i{i}.png" for i in range(60)],
                       "label": [1, 1] + [0] * 58,       # one positive patient
                       "patient_id": [f"p{i // 2}" for i in range(60)]})
    with pytest.raises(ValueError, match="single class"):
        grouped_split(df, 0.2, 0.2, 0, "patient_id")


# ------------------------------------------------------ near duplicates ----
def test_near_duplicate_audit_lists_the_pairs_it_counts(tmp_path):
    """The paper says the flagged pairs were inspected; a bare count cannot be."""
    a = (np.random.default_rng(1).random((64, 64)) * 255).astype(np.uint8)
    b = (np.random.default_rng(2).random((64, 64)) * 255).astype(np.uint8)
    for n, arr in (("x.png", a), ("y.png", a), ("z.png", b)):
        Image.fromarray(arr, mode="L").save(tmp_path / n)
    rep = near_duplicate_audit(
        {"train": pd.DataFrame({"filepath": ["x.png"], "label": [1]}),
         "test": pd.DataFrame({"filepath": ["y.png", "z.png"], "label": [0, 0]})}, tmp_path)
    assert rep["total"] == 1 and rep["pairs_listed_n"] == 1
    pr = rep["pairs_listed"][0]
    assert pr["hamming"] == 0 and rep["identical_hash_pairs"] == 1
    assert (pr["a"]["filepath"], pr["b"]["filepath"]) == ("x.png", "y.png")
    assert (pr["a"]["split"], pr["b"]["split"]) == ("train", "test")
    assert rep["listed_pairs_with_different_labels"] == 1


# ------------------------------------------- high-sensitivity threshold ----
def test_high_sensitivity_threshold_reaches_target_and_is_the_highest_one():
    """Kills M49."""
    rng = np.random.default_rng(3)
    y = rng.binomial(1, 0.3, 400)
    p = np.clip(rng.normal(0.35 + 0.3 * y, 0.18), 0, 1)
    r = select_threshold_at_sensitivity(y, p, 0.95)
    m = compute_metrics(y, p, r["threshold"])
    assert m["recall_sensitivity"] >= 0.95
    assert abs(m["recall_sensitivity"] - r["val_sensitivity"]) < 1e-12
    assert abs(m["specificity"] - r["val_specificity"]) < 1e-12
    assert m["specificity"] > 0.05, "threshold degenerated to 'everything positive'"
    higher = np.nextafter(r["threshold"], 1.0)
    assert compute_metrics(y, p, higher)["recall_sensitivity"] < 0.95


def test_high_sensitivity_point_is_selected_on_validation_not_test(tmp_path):
    """Kills M50. Behavioural: validation and test are drawn so that the two
    candidate thresholds differ."""
    import src.evaluate as ev
    rng = np.random.default_rng(4)
    y_val = rng.binomial(1, 0.4, 300)
    p_val = np.clip(rng.normal(0.30 + 0.30 * y_val, 0.15), 0, 1)
    y_te = rng.binomial(1, 0.4, 300)
    p_te = np.clip(rng.normal(0.45 + 0.30 * y_te, 0.15), 0, 1)     # shifted scores
    cfg = Config(); cfg.eval.bootstrap_n = 20
    r = ev.evaluate_model("m", y_val, p_val, y_te, p_te, cfg, tmp_path)
    hs = r["high_sensitivity_operating_point"]
    from_val = select_threshold_at_sensitivity(y_val, p_val, 0.95)["threshold"]
    from_test = select_threshold_at_sensitivity(y_te, p_te, 0.95)["threshold"]
    assert abs(from_val - from_test) > 1e-3, "test is vacuous if the thresholds agree"
    assert hs["threshold"] == pytest.approx(from_val)
    assert "validation" in hs["threshold_source"]
    assert hs["test_metrics"]["threshold"] == pytest.approx(from_val)
    assert "recall_sensitivity" in hs["bootstrap_ci"]
    saved = json.loads((tmp_path / "metrics" / "m_eval.json").read_text())
    assert saved["high_sensitivity_operating_point"]["threshold"] == pytest.approx(from_val)


# -------------------------------------------------------- external test ----
def _graz_like(root: Path, corrupt: bool) -> None:
    (root / "images").mkdir(parents=True)
    rng = np.random.default_rng(5)
    rows = []
    for pid in range(10):
        f = int(pid % 2 == 0)
        for n in range(2):
            stem = f"{pid:04d}_{100 + pid}_{n:02d}_WRI-R1_AP"
            a = (rng.random((32, 32)) * 65535).astype(np.uint16)
            Image.fromarray(a).save(root / "images" / f"{stem}.png")
            rows.append({"filestem": stem, "fracture_visible": f if f else np.nan})
    pd.DataFrame(rows).to_csv(root / "dataset.csv", index=False)
    if corrupt:
        victim = root / "images" / "0003_103_01_WRI-R1_AP.png"
        victim.write_bytes(victim.read_bytes()[:60])


def _run_external(tmp_path, monkeypatch, root):
    import src.external_test as ext
    from src.models import build_model
    net = build_model("smallcnn", pretrained=False)
    torch.save({"state_dict": net.state_dict(), "arch": "smallcnn", "epoch": 0},
               tmp_path / "ck.pt")
    (tmp_path / "int.json").write_text(json.dumps({
        "test_metrics": {"threshold": 0.5, "roc_auc": 0.7, "prevalence": 0.2},
        "high_sensitivity_operating_point": {"threshold": 0.3}}))
    (tmp_path / "c.yaml").write_text(
        f"output_dir: {tmp_path/'o'}\ndata:\n  image_size: 32\n"
        "model:\n  architecture: smallcnn\n  pretrained: false\n"
        "train:\n  num_workers: 0\n  batch_size: 8\neval:\n  bootstrap_n: 30\n")
    monkeypatch.setattr(sys, "argv", [
        "x", "--config", str(tmp_path / "c.yaml"), "--checkpoint", str(tmp_path / "ck.pt"),
        "--external-root", str(root), "--internal-eval", str(tmp_path / "int.json")])
    ext.main()
    return json.loads((tmp_path / "o" / "metrics" / "external_grazpedwri_eval.json").read_text())


def test_external_test_excludes_and_lists_an_undecodable_image(tmp_path, monkeypatch):
    """Kills M51. One corrupt file must neither stop the cohort nor be scored."""
    root = tmp_path / "graz"
    _graz_like(root, corrupt=True)
    res = _run_external(tmp_path, monkeypatch, root)
    assert res["n_images_in_release"] == 20 and res["n_images"] == 19
    assert len(res["excluded_unreadable"]) == 1
    assert res["excluded_unreadable"][0].endswith("0003_103_01_WRI-R1_AP.png")
    assert res["test_metrics"]["n"] == 19
    pred = pd.read_csv(tmp_path / "o" / "predictions" / "external_grazpedwri_predictions.csv")
    assert len(pred) == 19 and pred.y_true.isin([0, 1]).all()


def test_external_test_applies_the_frozen_high_sensitivity_threshold(tmp_path, monkeypatch):
    root = tmp_path / "graz"
    _graz_like(root, corrupt=False)
    res = _run_external(tmp_path, monkeypatch, root)
    hs = res["high_sensitivity_operating_point"]
    assert hs["threshold"] == 0.3 and "FROZEN" in hs["threshold_source"]
    assert hs["bootstrap_ci"]["resampling_unit"].startswith("cluster (10")
    assert res["excluded_unreadable"] == []


def test_grazpedwri_ignores_png_files_that_dataset_csv_does_not_list(tmp_path):
    """Kills M54. An unlisted PNG got an empty label cell and became a negative."""
    root = tmp_path / "graz"
    _graz_like(root, corrupt=False)
    Image.new("L", (32, 32), 80).save(root / "images" / "notebook_figure.png")
    m = load_grazpedwri_manifest(root)
    assert len(m) == 20 and "notebook_figure" not in set(m.image_id)
    assert int(m.label.sum()) == 10


# ------------------------------------------------------- training driver ----
def _tiny(tmp_path, n=48):
    rng = np.random.default_rng(6)
    rows = []
    for i in range(n):
        Image.fromarray((rng.random((32, 32)) * 255).astype(np.uint8), mode="L").save(
            tmp_path / f"{i}.png")
        rows.append({"filepath": f"{i}.png", "label": i % 2, "patient_id": i})
    return pd.DataFrame(rows)


def _tiny_cfg():
    cfg = Config()
    cfg.data.image_size = 32
    cfg.model.architecture = "smallcnn"; cfg.model.pretrained = False
    cfg.train.epochs = 2; cfg.train.head_only_epochs = 0
    cfg.train.batch_size = 8; cfg.train.num_workers = 0
    return cfg


def test_training_seed_changes_the_model_but_never_the_partition(tmp_path):
    """Kills M53. A multi-seed study on moving test sets measures nothing."""
    from src.train import train
    man = _tiny(tmp_path)
    a = train(_tiny_cfg(), man, tmp_path, tmp_path / "s42")
    b = train(_tiny_cfg(), man, tmp_path, tmp_path / "s43", train_seed=43)
    pa = pd.read_csv(tmp_path / "s42" / "predictions" / "smallcnn.csv")
    pb = pd.read_csv(tmp_path / "s43" / "predictions" / "smallcnn.csv")
    assert pa[["split", "path", "y_true"]].equals(pb[["split", "path", "y_true"]])
    assert not np.allclose(pa.y_prob, pb.y_prob), "the seed had no effect on the model"
    assert (a["summary"]["train_seed"], b["summary"]["train_seed"]) == (42, 43)
    assert a["summary"]["split_seed"] == b["summary"]["split_seed"] == 42


def test_train_cli_accepts_the_options_run_multiseed_passes(tmp_path, monkeypatch):
    """run_all.sh died at the multi-seed stage: train.py had no --seed option,
    so the figures and the latency file were never written."""
    import src.train as tr
    man = _tiny(tmp_path)
    man.to_csv(tmp_path / "manifest.csv", index=False)
    (tmp_path / "c.yaml").write_text(
        f"output_dir: {tmp_path/'run'}\ndata:\n  root: {tmp_path}\n  image_size: 32\n"
        "model:\n  architecture: smallcnn\n  pretrained: false\n"
        "train:\n  epochs: 1\n  head_only_epochs: 0\n  batch_size: 8\n  num_workers: 0\n")
    monkeypatch.setattr(sys, "argv", ["x", "--config", str(tmp_path / "c.yaml"),
                                      "--manifest", str(tmp_path / "manifest.csv"),
                                      "--seed", "44", "--output-suffix", "seed44"])
    tr.main()
    rec = json.loads((tmp_path / "run_seed44" / "metrics" / "smallcnn_training.json").read_text())
    assert rec["train_seed"] == 44 and rec["split_seed"] == 42


def test_checkpoint_reloads_under_the_torch_default(tmp_path):
    """torch >= 2.6 loads with weights_only=True unless told otherwise, and that
    mode rejects a NumPy scalar. The checkpoint must hold plain Python numbers."""
    from src.train import train
    train(_tiny_cfg(), _tiny(tmp_path), tmp_path, tmp_path / "o")
    ck = torch.load(tmp_path / "o" / "smallcnn_best.pt", weights_only=True)
    assert type(ck["val_auc"]) is float and type(ck["epoch"]) is int


def test_training_record_carries_the_data_audit(tmp_path):
    from src.train import train
    root = _fracatlas_like(tmp_path, n=60, n_pos=20)
    man = load_fracatlas_manifest(root)
    cfg = _tiny_cfg(); cfg.train.epochs = 1
    res = train(cfg, man, root, tmp_path / "o")
    audit = res["summary"]["data_audit"]
    assert audit["n_excluded"] == 2 and audit["n_included"] == 58
    assert len(audit["excluded_unreadable"]) == 1
    assert res["summary"]["split_level"].startswith("image")


# ------------------------------------------------------------- latency ----
def test_latency_is_timed_on_the_cpu_whatever_the_machine_has():
    """The paper reports CPU latency. 'cuda if available' timed the GPU."""
    src_txt = (ROOT / "scripts" / "generate_figures.py").read_text()
    block = src_txt[src_txt.index("# The paper reports CPU latency"):
                    src_txt.index('save_json(timings, M / "inference_timing.json")')]
    assert 'cpu = torch.device("cpu")' in block
    assert "measure_inference_time(m.to(cpu), cpu" in block
    assert "cuda" not in block.split('cpu = torch.device("cpu")')[1]


def test_latency_record_names_device_and_threads():
    from src.evaluate import measure_inference_time
    from src.models import build_model
    from src.utils import describe_cpu
    t = measure_inference_time(build_model("smallcnn", pretrained=False),
                               torch.device("cpu"), 32, 1, 3)
    assert t["device"] == "cpu" and t["torch_threads"] >= 1 and t["n_warmup"] == 1
    assert describe_cpu() not in ("", "x86_64")


# ------------------------------------------------------------ multi-seed ----
def test_multiseed_summary_reports_the_spread_on_one_partition(tmp_path, monkeypatch):
    ms = _script("summarise_multiseed")
    rng = np.random.default_rng(7)
    y_val, y_te = rng.binomial(1, 0.4, 40), rng.binomial(1, 0.4, 40)
    base = tmp_path / "run"
    for seed, d in ((42, base), (43, tmp_path / "run_seed43"), (44, tmp_path / "run_seed44")):
        (d / "predictions").mkdir(parents=True); (d / "metrics").mkdir()
        rows = [pd.DataFrame({"model": "smallcnn", "split": s,
                              "path": [f"{s}{i:02d}" for i in range(40)], "y_true": y,
                              "y_prob": np.clip(0.3 + 0.4 * y + rng.normal(0, 0.2, 40), 0, 1)})
                for s, y in (("val", y_val), ("test", y_te))]
        pd.concat(rows).to_csv(d / "predictions" / "smallcnn.csv", index=False)
        (d / "metrics" / "smallcnn_training.json").write_text(json.dumps(
            {"train_seed": seed, "split_seed": 42, "best_val_auc": 0.8, "epochs_run": 3}))
    (tmp_path / "c.yaml").write_text(
        f"output_dir: {base}\nmodel:\n  architecture: smallcnn\n  pretrained: false\n")
    monkeypatch.setattr(sys, "argv", ["x", "--config", str(tmp_path / "c.yaml")])
    ms.main()
    out = json.loads((base / "metrics" / "multiseed_summary.json").read_text())
    assert out["n_seeds"] == 3 and out["train_seeds"] == [42, 43, 44]
    vals = out["test_roc_auc"]["values"]
    assert out["test_roc_auc"]["mean"] == pytest.approx(np.mean(vals))
    assert out["test_roc_auc"]["sd"] == pytest.approx(np.std(vals, ddof=1))


# -------------------------------------------------------------- download ----
class _Figshare(http.server.BaseHTTPRequestHandler):
    """Minimal stand-in for the figshare API and file host, with Range support."""
    files: dict[str, bytes] = {}
    listing: list[dict] = []

    def log_message(self, *a):  # silence
        pass

    def do_GET(self):
        if "/v2/articles/" in self.path:
            body = json.dumps(self.listing).encode()
            self.send_response(200); self.send_header("Content-Length", str(len(body)))
            self.end_headers(); self.wfile.write(body); return
        data = self.files.get(self.path.rsplit("/", 1)[-1])
        if data is None:
            self.send_response(404); self.end_headers(); return
        rng = self.headers.get("Range")
        if rng:
            start = int(rng.split("=")[1].rstrip("-"))
            body = data[start:]
            self.send_response(206)
        else:
            body = data
            self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers(); self.wfile.write(body)


@pytest.fixture
def figshare(tmp_path):
    import hashlib
    src = tmp_path / "src"
    for sub in ("Fractured", "Non_fractured"):
        (src / "FracAtlas" / "images" / sub).mkdir(parents=True)
    for i in range(6):
        Image.new("L", (40, 40), 30 * i).save(
            src / "FracAtlas" / "images" / ("Fractured" if i < 2 else "Non_fractured")
            / f"IMG{i:07d}.jpg")
    pd.DataFrame({"image_id": [f"IMG{i:07d}.jpg" for i in range(6)],
                  "fractured": [1, 1, 0, 0, 0, 0]}).to_csv(
        src / "FracAtlas" / "dataset.csv", index=False)
    fz = tmp_path / "FracAtlas.zip"
    with zipfile.ZipFile(fz, "w") as z:
        for p in (src / "FracAtlas").rglob("*"):
            if p.is_file():
                z.write(p, p.relative_to(src))
    stems = [f"{pid:04d}_{pid}_01_WRI-L1_M010" for pid in range(4)]
    parts = {}
    for k, chunk in enumerate((stems[:2], stems[2:]), 1):
        zp = tmp_path / f"images_part{k}.zip"
        with zipfile.ZipFile(zp, "w") as z:
            for s in chunk:
                f = tmp_path / f"{s}.png"
                Image.fromarray((np.arange(1024).reshape(32, 32) * 60).astype(np.uint16)).save(f)
                z.write(f, f"images_part{k}/{s}.png")
        parts[zp.name] = zp.read_bytes()
    extra = tmp_path / "folder_structure.zip"
    with zipfile.ZipFile(extra, "w") as z:
        f = tmp_path / "preview.png"; Image.new("L", (8, 8), 1).save(f)
        z.write(f, "folder_structure/notebooks/preview.png")
    csv_bytes = pd.DataFrame({"filestem": stems, "fracture_visible": [1, np.nan, 1, np.nan]}
                             ).to_csv(index=False).encode()
    _Figshare.files = {"FracAtlas.zip": fz.read_bytes(), **parts,
                       extra.name: extra.read_bytes(), "dataset.csv": csv_bytes}
    srv = socketserver.TCPServer(("127.0.0.1", 0), _Figshare)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def listing(names):
        return [{"name": n, "size": len(_Figshare.files[n]),
                 "download_url": f"http://127.0.0.1:{port}/files/{n}",
                 "computed_md5": hashlib.md5(_Figshare.files[n]).hexdigest()} for n in names]
    yield {"api": f"http://127.0.0.1:{port}/v2", "listing": listing}
    srv.shutdown(); srv.server_close()


def test_download_lays_out_fracatlas_and_verifies_md5(tmp_path, figshare):
    dl = _script("download_data")
    _Figshare.listing = figshare["listing"](["FracAtlas.zip"])
    n = dl.prepare_fracatlas(tmp_path / "data", figshare["api"])
    assert n == {"Fractured": 2, "Non_fractured": 4}
    m = load_fracatlas_manifest(tmp_path / "data" / "FracAtlas")
    assert len(m) == 6 and int(m.label.sum()) == 2
    rec = json.loads((tmp_path / "data" / "FracAtlas" / "DOWNLOAD_RECORD.json").read_text())
    assert rec["files"][0]["md5_verified"] is True


def test_download_rejects_an_archive_whose_md5_differs(tmp_path, figshare):
    dl = _script("download_data")
    lst = figshare["listing"](["FracAtlas.zip"])
    lst[0]["computed_md5"] = "0" * 32
    _Figshare.listing = lst
    with pytest.raises(RuntimeError, match="MD5 mismatch"):
        dl.prepare_fracatlas(tmp_path / "data", figshare["api"])


def test_download_resumes_a_partial_file(tmp_path, figshare):
    dl = _script("download_data")
    data = _Figshare.files["images_part1.zip"]
    f = figshare["listing"](["images_part1.zip"])[0]
    dest = tmp_path / "raw" / "images_part1.zip"
    dest.parent.mkdir()
    (tmp_path / "raw" / "images_part1.zip.part").write_bytes(data[:100])
    dl.download(f["download_url"], dest, f["size"])
    assert dest.read_bytes() == data


def test_download_lays_out_grazpedwri_and_sets_unlisted_png_aside(tmp_path, figshare):
    dl = _script("download_data")
    _Figshare.listing = figshare["listing"](
        ["dataset.csv", "folder_structure.zip", "images_part1.zip", "images_part2.zip"])
    r = dl.prepare_grazpedwri(tmp_path / "data", figshare["api"])
    assert r == {"png": 4, "csv_rows": 4, "stray": 1}
    root = tmp_path / "data" / "GRAZPEDWRI-DX"
    assert (root / "_not_in_dataset_csv" / "preview.png").exists()
    m = load_grazpedwri_manifest(root)
    assert len(m) == 4 and int(m.label.sum()) == 2 and m.patient_id.nunique() == 4
    assert dl.prepare_grazpedwri(tmp_path / "data", figshare["api"])["png"] == 4  # idempotent
