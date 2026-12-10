"""The analyses of ANALYSIS_PLAN.md that are computed after the run."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.statistics import compute_metrics, select_threshold

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("journal_analysis", ROOT / "scripts" / "journal_analysis.py")
ja = importlib.util.module_from_spec(spec)
sys.modules["journal_analysis"] = ja
spec.loader.exec_module(ja)


def test_holm_adjustment_matches_a_worked_example():
    adj = ja.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})
    assert ja.holm({"x": 0.6, "y": 0.9}) == pytest.approx({"x": 1.0, "y": 1.0})
    assert ja.holm({"only": 0.2}) == {"only": 0.2}


def test_operating_metrics_counts_and_negative_predictive_value():
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    p = np.array([0.9, 0.8, 0.2, 0.7, 0.1, 0.1, 0.2, 0.3])
    m = ja.operating_metrics(y, p, 0.5)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (2, 1, 1, 4)
    assert m["npv"] == pytest.approx(4 / 5) and m["precision"] == pytest.approx(2 / 3)
    assert m["recall_sensitivity"] == pytest.approx(2 / 3) and m["specificity"] == pytest.approx(4 / 5)


def _two_models(n_patients=150, per=3, seed=0):
    rng = np.random.default_rng(seed)
    patient = np.repeat(np.arange(n_patients), per)
    y = np.repeat(rng.integers(0, 2, n_patients), per)             # label shared inside a patient
    noise = np.repeat(rng.normal(0, 1, n_patients), per)           # so are the errors
    good = y * 1.5 + noise + rng.normal(0, 0.3, len(y))
    weak = y * 0.4 + noise + rng.normal(0, 0.3, len(y))
    return y, good, weak, patient


def test_auc_difference_is_zero_for_identical_models_and_clear_for_different_ones():
    y, good, weak, patient = _two_models()
    same = ja.auc_difference(y, good, good, patient, n_boot=200)
    assert same["difference"] == 0 and same["p_value"] == 1.0 and same["ci"] == [0.0, 0.0]
    d = ja.auc_difference(y, good, weak, patient, n_boot=400)
    assert d["difference"] > 0.1 and d["ci"][0] > 0 and d["p_value"] < 0.01
    assert d["resampling_unit"] == "patient" and d["p_value"] >= 1 / 401
    rev = ja.auc_difference(y, weak, good, patient, n_boot=400)
    assert rev["difference"] == pytest.approx(-d["difference"]) and rev["ci"][1] < 0


def test_resampling_patients_gives_a_wider_interval_than_resampling_images():
    y, good, _, patient = _two_models()
    by_image = ja.interval(ja.cluster_bootstrap(lambda i: ja._auc(y[i], good[i]), len(y), None, 600))
    by_patient = ja.interval(ja.cluster_bootstrap(lambda i: ja._auc(y[i], good[i]), len(y), patient, 600))
    assert (by_patient[1] - by_patient[0]) > 1.3 * (by_image[1] - by_image[0])
    again = ja.cluster_bootstrap(lambda i: ja._auc(y[i], good[i]), len(y), patient, 50)
    assert np.array_equal(again, ja.cluster_bootstrap(lambda i: ja._auc(y[i], good[i]), len(y), patient, 50))


def test_calibration_recovers_a_known_shift_and_a_known_overconfidence():
    rng = np.random.default_rng(1)
    z = rng.normal(0, 1.5, 40000)
    y = (rng.random(len(z)) < 1 / (1 + np.exp(-z))).astype(int)
    sig = lambda v: 1 / (1 + np.exp(-v))
    ok = ja.calibration(y, sig(z))
    assert abs(ok["slope"] - 1) < 0.05 and abs(ok["intercept"]) < 0.05 and abs(ok["calibration_in_the_large"]) < 0.05
    high = ja.calibration(y, sig(z + 1.0))                       # predictions too high by 1 logit
    assert abs(high["calibration_in_the_large"] + 1.0) < 0.06 and abs(high["slope"] - 1) < 0.05
    sharp = ja.calibration(y, sig(2 * z))                        # twice too confident
    assert abs(sharp["slope"] - 0.5) < 0.03
    assert ok["brier"] < high["brier"] and ok["expected_calibration_error"] < high["expected_calibration_error"]
    assert sum(b["n"] for b in ok["bins"]) == len(z)


def test_subgroup_auc_is_withheld_below_ten_images_per_class():
    rng = np.random.default_rng(2)
    y = np.array([1] * 9 + [0] * 40)
    p = rng.random(len(y))
    row = ja.subgroup_row(y, p, 0.5, None, "small", n_boot=50)
    assert row["roc_auc"] is None and row["n"] == 49 and row["n_fractured"] == 9
    assert row["sensitivity"] == pytest.approx((p[:9] >= 0.5).mean())
    y2 = np.array([1] * 10 + [0] * 40)
    row2 = ja.subgroup_row(y2, rng.random(50), 0.5, np.arange(50) // 2, "enough", n_boot=50)
    assert row2["roc_auc"] is not None and len(row2["roc_auc_ci"]) == 2 and row2["n_patients"] == 25
    empty = ja.subgroup_row(np.array([], int), np.array([]), 0.5, None, "none", n_boot=10)
    assert empty["n"] == 0 and empty["sensitivity"] is None and empty["specificity"] is None


def test_rate_with_interval_and_empty_input():
    r = ja.rate_with_ci([1, 0, 0, 1, 1, 0, 0, 0], None, n_boot=200)
    assert r["rate"] == pytest.approx(3 / 8) and r["events"] == 3 and r["ci"][0] <= 3 / 8 <= r["ci"][1]
    assert ja.rate_with_ci([], None)["rate"] is None


# ----------------------------------------------------- whole analysis on a small fixture
def _fixture(root: Path, tamper: str | None = None):
    rng = np.random.default_rng(5)
    n_val, n_test, n_pat = 120, 160, 70
    for arch, strength in (("efficientnet_b0", 2.0), ("resnet50", 1.2)):
        for seed in (42, 43):
            d = root / (f"fracatlas_{arch}" + ("" if seed == 42 else f"_seed{seed}"))
            (d / "metrics").mkdir(parents=True)
            (d / "predictions").mkdir()
            rows = []
            for split, n in (("val", n_val), ("test", n_test)):
                r2 = np.random.default_rng(100 + (split == "test"))
                y = (r2.random(n) < 0.3).astype(int)
                p = 1 / (1 + np.exp(-(strength * (y - 0.5) + rng.normal(0, 1, n))))
                rows += [{"model": arch, "split": split, "path": f"/d/IMG{split}{i:04d}.jpg",
                          "y_true": int(a), "y_prob": float(b)} for i, (a, b) in enumerate(zip(y, p))]
            df = pd.DataFrame(rows)
            df.to_csv(d / "predictions" / f"{arch}.csv", index=False)
            val = df[df.split == "val"]
            thr = float(select_threshold(val.y_true.values, val.y_prob.values, "youden"))
            (d / "metrics" / f"{arch}_training.json").write_text(json.dumps(
                {"train_seed": seed, "best_val_auc": 0.9, "best_epoch": 3, "epochs_run": 9, "train_seconds": 60}))
            r3 = np.random.default_rng(7)
            pid = np.repeat(np.arange(n_pat), 3)
            ye = np.repeat((r3.random(n_pat) < 0.65).astype(int), 3)
            pe = 1 / (1 + np.exp(-(strength * (ye - 0.5) + rng.normal(0, 1, len(ye)))))
            stems = [f"{q:04d}_{1000 + q}_{k:02d}_WRI-L1_M010" for q, k in zip(pid, np.tile(np.arange(3), n_pat))]
            pd.DataFrame({"path": [f"/c/{s}.png" for s in stems], "y_true": ye, "y_prob": pe}).to_csv(
                d / "predictions" / "external_grazpedwri_predictions.csv", index=False)
            m = compute_metrics(ye, pe, thr)
            if tamper == "threshold" and arch == "resnet50" and seed == 43:
                thr += 0.01
            (d / "metrics" / "external_grazpedwri_eval.json").write_text(json.dumps(
                {"threshold": thr, "test_metrics": m, "bootstrap_ci": {}, "n_patients": n_pat,
                 "excluded_unreadable": []}))
    em = pd.DataFrame({"filestem": stems, "patient_id": pid + 1, "gender": np.where(pid % 2, "F", "M"),
                       "age": 3 + (pid % 14), "projection": 1 + (np.arange(len(pid)) % 2),
                       "cast": np.where(pid % 4 == 0, 1.0, np.nan), "metal": np.where(pid % 9 == 0, 1.0, np.nan),
                       "osteopenia": np.nan, "initial_exam": np.where(np.arange(len(pid)) % 3 == 0, 1.0, np.nan),
                       "fracture_visible": np.where(ye == 1, 1.0, np.nan)})
    em.to_csv(root / "external_dataset.csv", index=False)
    meta = pd.DataFrame({"image_id": [f"IMG{s}{i:04d}.jpg" for s, n in (("val", n_val), ("test", n_test))
                                      for i in range(n)]})
    meta["fractured"] = 0
    meta["hardware"] = (np.arange(len(meta)) % 11 == 0).astype(int)
    for k, region in enumerate(("hand", "leg", "hip", "shoulder")):
        meta[region] = (np.arange(len(meta)) % 4 == k).astype(int)
    meta.to_csv(root / "fracatlas.csv", index=False)
    return root


def test_whole_analysis_on_a_small_results_folder(tmp_path):
    res = _fixture(tmp_path)
    s = ja.analyse(res, res / "fracatlas.csv", n_boot=60)
    assert s["architectures"] == {"efficientnet_b0": [42, 43], "resnet50": [42, 43]}
    assert s["reference_model"] == "efficientnet_b0" and s["primary_seed"] == 42
    assert all(c["ok"] for c in s["checks"]) and len(s["checks"]) >= 9
    seeds = s["seeds"]["resnet50"]["external"]["roc_auc"]
    assert seeds["n"] == 2 and seeds["min"] <= seeds["mean"] <= seeds["max"] and seeds["sd"] is None   # two seeds: no standard deviation
    comp = s["external_comparisons"]["resnet50"]["auc"]
    assert comp["resampling_unit"] == "patient" and comp["ci"][0] <= comp["difference"] <= comp["ci"][1]
    labels = [r["subgroup"] for r in s["subgroups"]["external"]["efficientnet_b0"]]
    for want in ("all", "sex: male", "sex: female", "age: under 6 years", "age: 6 to under 12 years",
                 "age: 12 years and over", "projection: 1", "projection: 2", "cast: yes", "cast: no",
                 "metal: yes", "metal: no", "initial_exam: yes", "initial_exam: no"):
        assert want in labels
    rows = {r["subgroup"]: r for r in s["subgroups"]["external"]["efficientnet_b0"]}
    assert rows["sex: male"]["n"] + rows["sex: female"]["n"] == rows["all"]["n"] == 210
    assert (rows["age: under 6 years"]["n"] + rows["age: 6 to under 12 years"]["n"]
            + rows["age: 12 years and over"]["n"]) == 210
    internal = {r["subgroup"]: r for r in s["subgroups"]["internal"]["efficientnet_b0"]}
    assert internal["hardware: yes"]["n"] + internal["hardware: no"]["n"] == internal["all"]["n"] == 160
    sc = s["external_shortcuts"]["efficientnet_b0"]["cast"]
    assert sc["false_positive_rate_with"]["n"] + sc["false_positive_rate_without"]["n"] == int(
        (pd.read_csv(res / "external_dataset.csv").fracture_visible.isna()).sum())
    assert s["external_release"]["patients"] == 70 and s["external_release"]["fracture_visible"] > 0
    assert set(s["calibration"]["resnet50"]) == {"internal", "external"}


def test_a_threshold_that_is_not_the_frozen_one_stops_the_analysis(tmp_path):
    res = _fixture(tmp_path, tamper="threshold")
    with pytest.raises(SystemExit, match="external threshold is the frozen one"):
        ja.analyse(res, None, n_boot=20)


def test_file_stem_is_read_from_linux_and_windows_paths():
    assert ja.stem("/kaggle/temp/cache/images/0001_1297860395_01_WRI-L1_M014.png") == "0001_1297860395_01_WRI-L1_M014"
    assert ja.stem(r"C:\fracture_run\external_cache\images\0001_1297860395_01_WRI-L1_M014.png") == "0001_1297860395_01_WRI-L1_M014"
    assert ja.stem(r"D:\data\FracAtlas\images\Fractured\IMG0000019.jpg") == "IMG0000019"
    assert ja.stem("IMG0000019") == "IMG0000019"


def test_whole_analysis_accepts_predictions_written_on_windows(tmp_path):
    res = _fixture(tmp_path)
    for f in res.glob("fracatlas_*/predictions/*.csv"):
        df = pd.read_csv(f)
        df["path"] = df.path.str.replace("/c/", "C:\\run\\external_cache\\images\\", regex=False).str.replace(
            "/d/", "C:\\run\\data\\FracAtlas\\images\\Fractured\\", regex=False)
        df.to_csv(f, index=False)
    s = ja.analyse(res, res / "fracatlas.csv", n_boot=30)
    rows = {r["subgroup"]: r for r in s["subgroups"]["external"]["efficientnet_b0"]}
    assert rows["all"]["n"] == 210 and rows["all"]["n_patients"] == 70
    assert rows["sex: male"]["n"] + rows["sex: female"]["n"] == 210
    internal = {r["subgroup"]: r for r in s["subgroups"]["internal"]["efficientnet_b0"]}
    assert internal["hardware: yes"]["n"] + internal["hardware: no"]["n"] == 160


def test_whole_analysis_reads_external_metadata_written_by_a_spreadsheet_program(tmp_path):
    """The run copies dataset.csv as it is. If that file carries a byte-order
    mark, semicolons or capitalised column names, the analysis must give the
    same subgroups as from a plain file."""
    res = _fixture(tmp_path)
    plain = ja.analyse(res, res / "fracatlas.csv", n_boot=30)
    text = (res / "external_dataset.csv").read_text()
    header, rest = text.split("\n", 1)
    exported = (header.replace("gender", "Gender").replace("cast", "Cast") + "\n" + rest).replace(",", ";")
    (res / "external_dataset.csv").write_bytes(b"\xef\xbb\xbf" + exported.encode())
    again = ja.analyse(res, res / "fracatlas.csv", n_boot=30)
    for arch in ("efficientnet_b0", "resnet50"):
        a = [(r["subgroup"], r["n"], r.get("n_patients")) for r in plain["subgroups"]["external"][arch]]
        b = [(r["subgroup"], r["n"], r.get("n_patients")) for r in again["subgroups"]["external"][arch]]
        assert a == b and any(sub.startswith("sex: male") for sub, _, _ in b)
        assert any(sub.startswith("cast: yes") for sub, _, _ in b)
    assert again["external_release"] == plain["external_release"]


def test_spread_over_seeds_gives_a_standard_deviation_from_three_seeds_on():
    """A run stopped for lack of time can hold two seeds for one network."""
    assert ja.spread([0.9])["sd"] is None and ja.spread([0.9])["n"] == 1
    two = ja.spread([0.90, 0.92])
    assert two["sd"] is None and two["mean"] == pytest.approx(0.91) and (two["min"], two["max"]) == (0.90, 0.92)
    three = ja.spread([0.90, 0.92, 0.94])
    assert three["sd"] == pytest.approx(0.02) and three["n"] == 3
