"""Automated tests for the fracture-detection pipeline.

Run: pytest -v tests/
These are correctness tests, not performance tests. They must pass before any
experimental result is trusted.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config, Config, DataConfig
from src.dataset import RadiographDataset, grouped_split, verify_no_leakage
from src.models import build_model, get_target_layer, count_parameters, set_backbone_trainable
from src.preprocessing import build_transforms, PerImageZScore
from src.statistics import (compute_metrics, bootstrap_ci, select_threshold,
                            delong_roc_test, mcnemar_test)
from src.explainability import GradCAM, disable_inplace_activations, select_representative_cases


# ------------------------------------------------------------------ config --
def test_config_rejects_unknown_keys(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("data:\n  not_a_real_key: 1\n")
    with pytest.raises(ValueError, match="Unknown keys"):
        load_config(p)


def test_config_rejects_impossible_splits(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("data:\n  val_fraction: 0.6\n  test_fraction: 0.5\n")
    with pytest.raises(ValueError):
        load_config(p)


def test_config_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        load_config("does/not/exist.yaml")


# ---------------------------------------------------------------- splitting --
@pytest.fixture
def manifest():
    rng = np.random.RandomState(0)
    n = 300
    return pd.DataFrame({
        "filepath": [f"img_{i}.png" for i in range(n)],
        "label": rng.binomial(1, 0.18, n),
        "patient_id": [f"p{i // 3}" for i in range(n)],  # 3 views per patient
    })


def test_grouped_split_has_no_patient_leakage(manifest):
    tr, va, te = grouped_split(manifest, 0.15, 0.15, 42, "patient_id")
    rep = verify_no_leakage({"train": tr, "val": va, "test": te}, "patient_id")
    assert rep["clean"], rep["overlaps"]
    assert set(tr.patient_id).isdisjoint(te.patient_id)


def test_split_sizes_are_approximately_right(manifest):
    tr, va, te = grouped_split(manifest, 0.15, 0.15, 42, "patient_id")
    assert len(tr) + len(va) + len(te) == len(manifest)
    assert 0.05 < len(te) / len(manifest) < 0.30


def test_split_is_deterministic_given_seed(manifest):
    a = grouped_split(manifest, 0.15, 0.15, 7, "patient_id")
    b = grouped_split(manifest, 0.15, 0.15, 7, "patient_id")
    for x, y in zip(a, b):
        pd.testing.assert_frame_equal(x, y)


def test_every_split_contains_both_classes(manifest):
    for part in grouped_split(manifest, 0.15, 0.15, 42, "patient_id"):
        assert part.label.nunique() == 2


# ------------------------------------------------------------------ dataset --
def test_dataset_rejects_missing_columns():
    with pytest.raises(ValueError, match="missing required columns"):
        RadiographDataset(pd.DataFrame({"filepath": ["a.png"]}))


def test_dataset_returns_correct_tensor_shape(tmp_path):
    from PIL import Image
    for i in range(4):
        Image.new("L", (300, 260), color=120).save(tmp_path / f"i{i}.png")
    df = pd.DataFrame({"filepath": [f"i{i}.png" for i in range(4)],
                       "label": [0, 1, 0, 1]})
    ds = RadiographDataset(df, build_transforms(224, False, "zscore"), tmp_path)
    x, y, path = ds[0]
    assert x.shape == (3, 224, 224)
    assert y.dtype == torch.float32
    assert len(ds) == 4


def test_dataset_raises_informative_error_on_bad_image(tmp_path):
    (tmp_path / "broken.png").write_text("not an image")
    df = pd.DataFrame({"filepath": ["broken.png"], "label": [1]})
    ds = RadiographDataset(df, None, tmp_path)
    with pytest.raises(RuntimeError, match="Failed to read image"):
        _ = ds[0]


# ------------------------------------------------------------ preprocessing --
def test_zscore_normalisation_produces_zero_mean_unit_std():
    t = torch.rand(3, 64, 64) * 7 + 3
    z = PerImageZScore()(t)
    assert abs(float(z.mean())) < 1e-4
    assert abs(float(z.std()) - 1.0) < 1e-3


def test_train_transforms_include_augmentation():
    assert len(build_transforms(224, True).transforms) > \
           len(build_transforms(224, False).transforms)


# ------------------------------------------------------------------- models --
@pytest.mark.parametrize("arch", ["smallcnn", "efficientnet_b0", "resnet50", "vgg16"])
def test_model_output_shape_is_single_logit(arch):
    m = build_model(arch, pretrained=False)
    out = m(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, 1)


def test_unknown_architecture_raises():
    with pytest.raises(ValueError, match="architecture must be one of"):
        build_model("not_a_model", pretrained=False)


def test_freezing_backbone_reduces_trainable_params():
    m = build_model("smallcnn", pretrained=False)
    before = count_parameters(m)["trainable"]
    set_backbone_trainable(m, False)
    after = count_parameters(m)["trainable"]
    assert after < before


def test_backward_pass_produces_gradients():
    m = build_model("smallcnn", pretrained=False)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        m(torch.randn(2, 3, 224, 224)).squeeze(1), torch.tensor([0.0, 1.0]))
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.parameters())


# --------------------------------------------------------------- statistics --
def test_perfect_classifier_gives_auc_one():
    y = np.array([0, 0, 1, 1]); p = np.array([0.1, 0.2, 0.8, 0.9])
    assert compute_metrics(y, p, 0.5)["roc_auc"] == pytest.approx(1.0)


def test_confusion_matrix_entries_sum_to_n():
    rng = np.random.default_rng(0)
    y = rng.binomial(1, 0.3, 200); p = rng.random(200)
    cm = compute_metrics(y, p, 0.5)["confusion_matrix"]
    assert sum(cm.values()) == 200


def test_metrics_undefined_auc_on_single_class():
    y = np.ones(20, dtype=int)
    assert compute_metrics(y, np.random.rand(20), 0.5)["roc_auc"] is None


def test_sensitivity_and_specificity_are_consistent_with_cm():
    rng = np.random.default_rng(1)
    y = rng.binomial(1, 0.4, 300); p = rng.random(300)
    m = compute_metrics(y, p, 0.5); cm = m["confusion_matrix"]
    assert m["recall_sensitivity"] == pytest.approx(cm["tp"] / (cm["tp"] + cm["fn"]))
    assert m["specificity"] == pytest.approx(cm["tn"] / (cm["tn"] + cm["fp"]))


def test_bootstrap_ci_brackets_point_estimate():
    rng = np.random.default_rng(2)
    y = rng.binomial(1, 0.3, 250)
    p = np.clip(rng.normal(0.3 + 0.4 * y, 0.2), 0, 1)
    point = compute_metrics(y, p, 0.5)["roc_auc"]
    ci = bootstrap_ci(y, p, 0.5, n_boot=300, seed=0)["roc_auc"]
    assert ci["ci_low"] <= point <= ci["ci_high"]
    assert ci["ci_low"] < ci["ci_high"]


def test_delong_identical_models_give_zero_difference():
    rng = np.random.default_rng(3)
    y = rng.binomial(1, 0.3, 200); p = rng.random(200)
    assert delong_roc_test(y, p, p)["difference"] == pytest.approx(0.0, abs=1e-9)


def test_delong_detects_a_clearly_better_model():
    rng = np.random.default_rng(4)
    y = rng.binomial(1, 0.4, 400)
    good = np.clip(rng.normal(0.2 + 0.6 * y, 0.12), 0, 1)
    bad = rng.random(400)
    r = delong_roc_test(y, good, bad)
    assert r["difference"] > 0 and r["p_value"] < 0.01


def test_mcnemar_identical_predictions_give_p_one():
    y = np.array([0, 1, 1, 0, 1]); pr = np.array([0, 1, 0, 0, 1])
    assert mcnemar_test(y, pr, pr)["p_value"] == 1.0


def test_threshold_selection_returns_value_in_range():
    rng = np.random.default_rng(5)
    y = rng.binomial(1, 0.3, 200)
    p = np.clip(rng.normal(0.3 + 0.4 * y, 0.2), 0, 1)
    for strat in ("youden", "f1", "fixed"):
        thr = select_threshold(y, p, strat)
        assert 0.0 <= thr <= 1.0


# ------------------------------------------------------------ explainability --
@pytest.mark.parametrize("arch", ["smallcnn", "efficientnet_b0"])
def test_gradcam_returns_normalised_map_matching_input(arch):
    m = build_model(arch, pretrained=False)
    with GradCAM(m, get_target_layer(m, arch)) as gc:
        cam, prob = gc(torch.randn(1, 3, 224, 224))
    assert cam.shape == (224, 224)
    assert 0.0 <= cam.min() and cam.max() <= 1.0
    assert 0.0 <= prob <= 1.0


def test_disable_inplace_activations_changes_modules():
    m = build_model("resnet50", pretrained=False)
    assert disable_inplace_activations(m) > 0
    assert all(not getattr(x, "inplace", False) for x in m.modules())


def test_representative_case_selection_picks_correct_categories():
    y = np.array([1, 1, 0, 0]); p = np.array([0.9, 0.1, 0.8, 0.2])
    s = select_representative_cases(y, p, 0.5)
    assert s["true_positive"] == 0 and s["false_negative"] == 1
    assert s["false_positive"] == 2 and s["true_negative"] == 3


# ------------------------------------------------- external cohort loading --
from src.dataset import load_grazpedwri_manifest


def _make_grazpedwri(tmp_path, with_csv: bool):
    """Build a miniature GRAZPEDWRI-DX-shaped tree.

    Filenames follow the release convention <patient>_<study>_<n>_<proj>.png,
    so patient grouping can be exercised.
    """
    from PIL import Image
    img = tmp_path / "images"; lbl = tmp_path / "labels"
    img.mkdir(); lbl.mkdir()
    stems = ["0001_1_1_lat", "0001_1_2_ap", "0002_1_1_lat", "0003_1_1_ap"]
    for s in stems:
        Image.new("L", (60, 60), color=90).save(img / f"{s}.png")
    # class 3 == fracture in the YOLO label files
    (lbl / "0001_1_1_lat.txt").write_text("3 0.5 0.5 0.2 0.2\n")
    (lbl / "0001_1_2_ap.txt").write_text("8 0.1 0.1 0.05 0.05\n")   # text only
    (lbl / "0002_1_1_lat.txt").write_text("0 0.4 0.4 0.1 0.1\n3 0.6 0.6 0.1 0.1\n")
    # 0003 has no label file at all -> negative
    if with_csv:
        pd.DataFrame({
            "filestem": stems,
            "fracture_visible": [1, 0, 1, 0],
        }).to_csv(tmp_path / "dataset.csv", index=False)
    return tmp_path


def test_grazpedwri_derives_labels_from_yolo_when_no_csv(tmp_path):
    root = _make_grazpedwri(tmp_path, with_csv=False)
    m = load_grazpedwri_manifest(root, fracture_class_id=3)
    assert len(m) == 4
    got = dict(zip(m.image_id, m.label))
    assert got["0001_1_1_lat"] == 1      # has a class-3 box
    assert got["0001_1_2_ap"] == 0       # only class 8 (text)
    assert got["0002_1_1_lat"] == 1      # class 3 present among several
    assert got["0003_1_1_ap"] == 0       # no label file


def test_grazpedwri_prefers_dataset_csv_over_yolo(tmp_path):
    root = _make_grazpedwri(tmp_path, with_csv=True)
    m = load_grazpedwri_manifest(root)
    assert m.label.tolist() == [1, 0, 1, 0]


def test_grazpedwri_groups_images_by_patient(tmp_path):
    root = _make_grazpedwri(tmp_path, with_csv=False)
    m = load_grazpedwri_manifest(root)
    # two views of patient 0001 must share a patient_id
    assert m[m.image_id.str.startswith("0001")].patient_id.nunique() == 1
    assert m.patient_id.nunique() == 3


def test_grazpedwri_wrong_class_id_changes_labels(tmp_path):
    """Guards the documented risk: a wrong class index silently flips labels."""
    root = _make_grazpedwri(tmp_path, with_csv=False)
    correct = load_grazpedwri_manifest(root, fracture_class_id=3).label.tolist()
    wrong = load_grazpedwri_manifest(root, fracture_class_id=8).label.tolist()
    assert correct != wrong, "class id must actually affect the derived labels"


def test_grazpedwri_missing_root_raises():
    with pytest.raises(FileNotFoundError):
        load_grazpedwri_manifest("/nonexistent/GRAZPEDWRI-DX")


# ---------------------------------------------------- threshold discipline --
def test_threshold_is_frozen_not_recomputed_on_external_data():
    """External testing must reuse the internal threshold.

    Re-selecting on external labels turns an external test into a second
    internal test. This checks the two paths genuinely differ, so a regression
    that silently re-tunes would be caught.
    """
    rng = np.random.default_rng(11)
    y_ext = rng.binomial(1, 0.25, 300)
    p_ext = np.clip(rng.normal(0.3 + 0.35 * y_ext, 0.2), 0, 1)

    frozen = 0.42                                    # came from internal validation
    retuned = select_threshold(y_ext, p_ext, "youden")   # the forbidden operation

    m_frozen = compute_metrics(y_ext, p_ext, frozen)
    m_retuned = compute_metrics(y_ext, p_ext, retuned)
    assert abs(frozen - retuned) > 1e-6, "test is vacuous if thresholds coincide"
    # Re-tuning on the test labels can only help; that is exactly why it is banned.
    assert m_retuned["f1"] >= m_frozen["f1"] - 1e-9


def test_auc_is_threshold_independent():
    """Sanity: ranking metrics must not move when the threshold moves."""
    rng = np.random.default_rng(12)
    y = rng.binomial(1, 0.3, 200)
    p = np.clip(rng.normal(0.3 + 0.4 * y, 0.2), 0, 1)
    a = compute_metrics(y, p, 0.3)["roc_auc"]
    b = compute_metrics(y, p, 0.7)["roc_auc"]
    assert a == pytest.approx(b)


def test_delong_marginal_difference_is_not_significant():
    """A trivial AUC gap must NOT reach significance.

    Catches variance UNDER-estimation. The existing tests only probe the
    'clearly better' direction, where too-small a variance still passes
    (it makes p smaller). Underestimated variance produces false claims of
    significance, which is the dangerous direction for a paper.
    """
    rng = np.random.default_rng(21)
    y = rng.binomial(1, 0.3, 300)
    base = np.clip(rng.normal(0.3 + 0.35 * y, 0.2), 0, 1)
    nudged = np.clip(base + rng.normal(0, 0.002, len(base)), 0, 1)
    r = delong_roc_test(y, base, nudged)
    assert abs(r["difference"]) < 0.02, "setup should produce a tiny gap"
    assert r["p_value"] > 0.05, (
        f"near-identical models declared significantly different "
        f"(p={r['p_value']:.4g}); DeLong variance is likely underestimated")


def test_delong_null_calibration():
    """Under the null, |z| must follow a half-normal distribution.

    If two exchangeable predictors are compared, z ~ N(0,1), so E|z| = sqrt(2/pi)
    = 0.798. This is a far sharper probe of the variance estimate than a tail
    rejection rate, because the mean converges much faster than the 5% tail.

    Measured on this implementation: correct code gives E|z| = 0.800 and a 4.5%
    false-positive rate at alpha = 0.05. Dropping the negative-class covariance
    term inflates E|z| to 0.967 and doubles the false-positive rate to 9.8%,
    which this test catches and a tail-rate test at loose tolerance does not.
    """
    rng = np.random.default_rng(22)
    zs = []
    for _ in range(300):
        y = rng.binomial(1, 0.3, 200)
        a = np.clip(rng.normal(0.3 + 0.35 * y, 0.25), 0, 1)
        b = np.clip(rng.normal(0.3 + 0.35 * y, 0.25), 0, 1)
        r = delong_roc_test(y, a, b)
        if r.get("z") is not None:
            zs.append(abs(r["z"]))
    mean_abs_z = float(np.mean(zs))
    expected = np.sqrt(2 / np.pi)
    assert abs(mean_abs_z - expected) < 0.10, (
        f"E|z| = {mean_abs_z:.3f}, expected {expected:.3f} under the null. "
        "A value above expectation means the DeLong variance is underestimated "
        "and reported p-values are anti-conservative."
    )


def test_delong_is_symmetric_under_model_order():
    """Swapping arguments flips the sign but leaves |z| and p unchanged."""
    rng = np.random.default_rng(23)
    y = rng.binomial(1, 0.35, 250)
    a = np.clip(rng.normal(0.25 + 0.45 * y, 0.18), 0, 1)
    b = np.clip(rng.normal(0.30 + 0.25 * y, 0.22), 0, 1)
    ab, ba = delong_roc_test(y, a, b), delong_roc_test(y, b, a)
    assert ab["difference"] == pytest.approx(-ba["difference"])
    assert abs(ab["z"]) == pytest.approx(abs(ba["z"]))
    assert ab["p_value"] == pytest.approx(ba["p_value"])


# ===================================================================
# Tests added to kill surviving mutants (see scripts/mutation_test.py).
# Each targets a defect the suite previously failed to detect.
# ===================================================================

def test_verify_no_leakage_actually_detects_overlap():
    """Kills M02: a leakage check that always reports clean is worthless."""
    shared = pd.DataFrame({"filepath": ["a.png", "b.png"], "label": [0, 1],
                           "patient_id": ["p1", "p2"]})
    other = pd.DataFrame({"filepath": ["b.png", "c.png"], "label": [1, 0],
                          "patient_id": ["p2", "p3"]})   # p2/b.png overlap
    rep = verify_no_leakage({"train": shared, "test": other}, "patient_id")
    assert rep["clean"] is False
    assert any("p" in k or "filepath" in k for k in rep["overlaps"])
    assert rep["overlaps"], "overlaps dict must name the offending pairs"


def test_split_rejects_manifest_that_cannot_populate_both_classes():
    """Kills M04: a degenerate split must raise, not pass silently."""
    df = pd.DataFrame({
        "filepath": [f"i{i}.png" for i in range(60)],
        "label": [1] + [0] * 59,          # a single positive cannot fill 3 splits
        "patient_id": [f"p{i}" for i in range(60)],
    })
    with pytest.raises(ValueError, match="single class"):
        grouped_split(df, 0.2, 0.2, 0, "patient_id")


def test_bootstrap_resamples_the_positive_class_with_replacement():
    """Kills M06: without replacement the positive resample is a permutation,
    so every sensitivity replicate is identical and its interval collapses."""
    rng = np.random.default_rng(31)
    y = rng.binomial(1, 0.3, 200)
    p = np.clip(rng.normal(0.3 + 0.4 * y, 0.2), 0, 1)
    ci = bootstrap_ci(y, p, 0.5, n_boot=200, seed=0)
    sens = ci["recall_sensitivity"]
    assert sens["ci_high"] > sens["ci_low"], (
        "sensitivity interval has zero width; the positive class is not being "
        "resampled with replacement")


def test_bootstrap_preserves_class_prevalence():
    """Kills M07: unstratified resampling produces single-class replicates.

    Stratification matters precisely at low prevalence, which is the regime
    this project operates in (FracAtlas is about 17.6% positive, and rarer
    still once the test partition is taken). This uses a deliberately extreme
    case, 3 positives in 300, so the failure mode is unambiguous.

    Stratified: every replicate contains exactly 3 positives, so ROC-AUC is
    always defined and n_valid equals n_boot exactly.
    Unstratified: a replicate has no positive with probability (297/300)^300
    = 4.9%, so roughly 25 of 500 replicates are discarded and n_valid drops.
    """
    y = np.zeros(300, dtype=int)
    y[:3] = 1
    rng = np.random.default_rng(33)
    p = np.clip(rng.normal(0.3 + 0.4 * y, 0.2), 0, 1)
    n_boot = 500
    ci = bootstrap_ci(y, p, 0.5, n_boot=n_boot, seed=0)
    assert "error" not in ci
    assert ci["roc_auc"]["n_valid"] == n_boot, (
        f"{n_boot - ci['roc_auc']['n_valid']} replicates were discarded for an "
        "undefined AUC; resampling is not stratified by class")


def test_mcnemar_detects_asymmetric_disagreement():
    """Kills M10: using one discordant cell twice makes every test p = 1."""
    y = np.array([1] * 50 + [0] * 50)
    a = y.copy()
    b = y.copy()
    b[:20] = 1 - b[:20]          # b wrong on 20 that a gets right
    a[80:83] = 1 - a[80:83]      # a wrong on 3 that b gets right
    r = mcnemar_test(y, a, b)
    assert r["b01"] != r["b10"], "setup must be asymmetric"
    assert r["p_value"] < 0.01, (
        f"clear asymmetry (b01={r['b01']}, b10={r['b10']}) not detected; "
        "check that both discordant cells are used")


def test_no_vertical_flip_in_training_augmentation():
    """Kills M18: a vertical flip produces anatomically impossible views."""
    names = [type(t).__name__ for t in build_transforms(224, train=True).transforms]
    assert "RandomVerticalFlip" not in names, (
        "vertical flipping is not a valid radiographic augmentation")
    assert "RandomHorizontalFlip" in names


def test_gradcam_map_is_non_negative_before_normalisation():
    """Kills M19: the ReLU must remove negative evidence from the map."""
    m = build_model("smallcnn", pretrained=False)
    with GradCAM(m, get_target_layer(m, "smallcnn")) as gc:
        gc(torch.randn(1, 3, 224, 224))
        raw = gc.last_raw_cam
    assert raw is not None
    assert float(np.min(raw)) >= 0.0, (
        "pre-normalisation Grad-CAM map contains negative values; "
        "the ReLU in Eq. 2 has been dropped")


def test_gradcam_map_is_normalised_to_unit_peak():
    """Kills M20: a normalised map peaks at exactly 1 (or is identically 0)."""
    for arch in ("smallcnn", "resnet50"):
        m = build_model(arch, pretrained=False)
        with GradCAM(m, get_target_layer(m, arch)) as gc:
            cam, _ = gc(torch.randn(1, 3, 224, 224))
        mx = float(cam.max())
        assert mx == pytest.approx(1.0) or mx == pytest.approx(0.0), (
            f"{arch}: normalised CAM peaks at {mx}, expected 1.0 or 0.0")
        assert float(cam.min()) == pytest.approx(0.0)


def test_case_selection_picks_the_worst_false_negative():
    """Kills M22: the figure must show the worst error, not the mildest."""
    y = np.array([1, 1, 1, 0])
    p = np.array([0.45, 0.05, 0.40, 0.10])   # three FNs at threshold 0.5
    s = select_representative_cases(y, p, 0.5)
    assert s["false_negative"] == 1, (
        "false negative should be the LOWEST-probability miss (the most "
        "confidently wrong case), not the borderline one")


def test_case_selection_picks_the_worst_false_positive():
    """Companion to the above: the FP shown must be the most confident one."""
    y = np.array([0, 0, 0, 1])
    p = np.array([0.55, 0.95, 0.60, 0.90])
    s = select_representative_cases(y, p, 0.5)
    assert s["false_positive"] == 1


# ===================================================================
# Coverage for the driver modules (train / evaluate / external_test /
# baselines / utils). These were unguarded: all 12 mutants injected
# into them initially survived.
# ===================================================================
import inspect
import src.evaluate as evaluate_mod
import src.external_test as external_mod
import src.train as train_mod
from src.baselines import logistic_regression_baseline, random_forest_baseline
from src.evaluate import measure_inference_time
from src.utils import capture_environment, set_global_seed


# ---------------------------------------------------- threshold provenance --
def test_evaluate_selects_threshold_from_validation_not_test():
    """Kills M29. Selecting the operating point on test data leaks the test
    labels into the reported sensitivity and specificity, which is the single
    most consequential silent error in this pipeline."""
    src_txt = inspect.getsource(evaluate_mod.evaluate_model)
    call = src_txt[src_txt.index("select_threshold("):]
    call = call[:call.index(")") + 1]
    assert "y_val" in call and "p_val" in call, (
        f"threshold selected from {call!r}; it must use the validation arrays")
    assert "y_test" not in call and "p_test" not in call, (
        "test arrays appear in the threshold-selection call")


def test_external_test_reads_frozen_threshold_from_internal_eval():
    """Kills M31. Re-deriving the threshold on the external cohort converts an
    external test into a second internal one."""
    src_txt = inspect.getsource(external_mod.main)
    assert 'internal["test_metrics"]["threshold"]' in src_txt, (
        "external threshold must be read from the internal evaluation file")
    assert "select_threshold(" not in src_txt, (
        "external testing must not call select_threshold at all")


def test_evaluate_records_threshold_provenance_in_output():
    """The reported result must say where its operating point came from."""
    cfg = load_config_from_dict()
    rng = np.random.default_rng(41)
    y_val = rng.binomial(1, 0.3, 150); p_val = np.clip(rng.normal(0.3 + 0.4*y_val, 0.2), 0, 1)
    y_te = rng.binomial(1, 0.3, 150);  p_te = np.clip(rng.normal(0.3 + 0.4*y_te, 0.2), 0, 1)
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        r = evaluate_mod.evaluate_model("m", y_val, p_val, y_te, p_te, cfg, Path(d))
    assert "validation" in r["threshold_source"].lower()


def load_config_from_dict():
    """Minimal in-memory Config for driver tests."""
    from src.config import Config
    return Config()


# -------------------------------------------------------- inference timing --
def test_inference_timing_discards_warmup_passes():
    """Kills M30. The first passes allocate buffers and are not representative."""
    src_txt = inspect.getsource(measure_inference_time)
    assert "range(n_warmup)" in src_txt, "warm-up loop removed"
    m = build_model("smallcnn", pretrained=False)
    t = measure_inference_time(m, torch.device("cpu"), 64, n_warmup=2, n_runs=5)
    assert t["n_runs"] == 5 and t["mean_ms"] > 0
    assert t["p95_ms"] >= t["median_ms"]


# ------------------------------------------------------------- baselines ----
def test_baselines_are_class_balanced():
    """Kills M32 and M33. Silently unbalancing a baseline manufactures a win
    for the proposed model, which is the reviewer's first suspicion."""
    lr = logistic_regression_baseline(0).named_steps["clf"]
    rf = random_forest_baseline(0).named_steps["clf"]
    assert lr.class_weight == "balanced", "LR baseline lost class balancing"
    assert rf.class_weight == "balanced", "RF baseline lost class balancing"


def test_random_forest_baseline_is_not_crippled():
    """A baseline reduced to a handful of trees is not a fair comparison."""
    rf = random_forest_baseline(0).named_steps["clf"]
    assert rf.n_estimators >= 100, (
        f"RF baseline has only {rf.n_estimators} trees; too few to be fair")


# ---------------------------------------------------- reproducibility -------
def test_seeding_makes_numpy_reproducible():
    """Kills M34."""
    set_global_seed(123)
    a = np.random.rand(5)
    set_global_seed(123)
    b = np.random.rand(5)
    assert np.allclose(a, b), "NumPy RNG is not seeded; runs are not reproducible"


def test_seeding_makes_torch_reproducible():
    """Kills M35."""
    set_global_seed(123)
    a = torch.randn(5)
    set_global_seed(123)
    b = torch.randn(5)
    assert torch.allclose(a, b), "PyTorch RNG is not seeded; runs are not reproducible"


def test_seeding_makes_model_initialisation_reproducible():
    """End-to-end: two identically seeded models must start identical."""
    set_global_seed(7)
    m1 = build_model("smallcnn", pretrained=False)
    set_global_seed(7)
    m2 = build_model("smallcnn", pretrained=False)
    for (n1, p1), (n2, p2) in zip(m1.named_parameters(), m2.named_parameters()):
        assert torch.allclose(p1, p2), f"parameter {n1} differs across identical seeds"


def test_environment_capture_records_library_versions():
    """Kills M36. CLAIM item 23 requires named versions for every library."""
    env = capture_environment()
    for k in ("python", "torch", "numpy", "sklearn"):
        assert env.get(k), f"environment capture is missing '{k}'"
        assert isinstance(env[k], str) and env[k][0].isdigit(), \
            f"'{k}' is not a version string: {env[k]!r}"
    for k in ("platform", "cpu_count", "cuda_available"):
        assert k in env, f"environment capture is missing '{k}'"


# ------------------------------------------------------- training driver ----
def test_training_aborts_on_detected_leakage():
    """Kills M25. A detected leak must stop the run, not be logged and ignored."""
    src_txt = inspect.getsource(train_mod.make_loaders)
    assert "raise RuntimeError" in src_txt, (
        "make_loaders must raise when verify_no_leakage reports an overlap")
    idx_check = src_txt.index("verify_no_leakage")
    assert "raise" in src_txt[idx_check:], "the raise must follow the leakage check"


def test_training_applies_positive_class_weighting():
    """Kills M26. Without it the loss drifts to the majority class."""
    src_txt = inspect.getsource(train_mod.train)
    assert "pos_weight=pos_w" in src_txt, "BCE loss is not receiving pos_weight"
    assert "(len(yb) - yb.sum()) / yb.sum()" in src_txt, (
        "positive weight is not the negative-to-positive ratio")


def test_checkpoint_is_selected_on_best_validation_auc():
    """Kills M27 and M28. Keeping the last epoch reports an overfit model."""
    src_txt = inspect.getsource(train_mod.train)
    assert "if val_auc > best_auc:" in src_txt, (
        "checkpointing must be conditional on an improved validation AUC")
    assert "patience >= cfg.train.early_stopping_patience" in src_txt, (
        "early stopping condition removed")


# ------------------------------------------------------------- figures -----
import src.figures as figures_mod
from src.figures import fig_roc, fig_confusion, fig_model_comparison


def test_roc_figure_plots_fpr_on_the_x_axis():
    """Kills M37. A mirrored ROC curve looks plausible and is wrong."""
    src_txt = inspect.getsource(fig_roc)
    assert "ax.plot(fpr, tpr" in src_txt, "ROC must plot fpr against tpr, in that order"
    assert "ax.plot(tpr, fpr" not in src_txt


def test_model_comparison_figure_carries_error_bars():
    """Kills M38. A bar chart of point estimates without intervals is exactly
    the reporting style this manuscript argues against."""
    src_txt = inspect.getsource(fig_model_comparison)
    assert "yerr=" in src_txt, "comparison bars must show bootstrap CIs"


def test_confusion_figure_labels_are_not_reversed():
    """Kills M39. Reversed display labels transpose the matrix silently."""
    src_txt = inspect.getsource(fig_confusion)
    assert "display_labels=list(labels)" in src_txt
    assert "reversed(labels)" not in src_txt


def test_roc_and_confusion_figures_actually_render(tmp_path):
    """The figure functions must produce a non-trivial file, not just not crash."""
    rng = np.random.default_rng(51)
    y = rng.binomial(1, 0.3, 200)
    p = np.clip(rng.normal(0.3 + 0.4 * y, 0.2), 0, 1)
    f1 = fig_roc(y, {"model": p}, tmp_path / "roc.png")
    f2 = fig_confusion(y, (p >= 0.5).astype(int), tmp_path / "cm.png")
    for f in (f1, f2):
        assert f.exists() and f.stat().st_size > 5000, f"{f.name} looks empty"
