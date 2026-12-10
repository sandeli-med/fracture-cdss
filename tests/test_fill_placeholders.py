"""The paper is filled by a program, so the program is tested.

A generated sentence that contradicts its own table is worse than an empty
placeholder. Each rule that turns numbers into words is checked here against
hand-written result files covering the cases that change the wording.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("fill_placeholders",
                                              ROOT / "scripts" / "fill_placeholders.py")
fp = importlib.util.module_from_spec(spec)
sys.modules["fill_placeholders"] = fp
spec.loader.exec_module(fp)


def _ci(lo, hi):
    return {"ci_low": lo, "ci_high": hi, "mean": (lo + hi) / 2, "n_valid": 2000}


def _metrics(acc, sens, spec_, auc, n=604, pos=108, thr=0.41):
    tp = round(sens * pos); fn = pos - tp
    tn = round(spec_ * (n - pos)); fp_ = (n - pos) - tn
    return {"threshold": thr, "n": n, "n_positive": pos, "accuracy": acc, "precision": 0.6,
            "recall_sensitivity": sens, "specificity": spec_, "f1": 0.7, "roc_auc": auc,
            "pr_auc": 0.75, "prevalence": pos / n,
            "confusion_matrix": {"tp": tp, "fn": fn, "tn": tn, "fp": fp_}}


def _cis(auc_lo, auc_hi):
    return {k: _ci(0.5, 0.9) for k in ("accuracy", "precision", "recall_sensitivity",
                                        "specificity", "f1", "pr_auc")} | {"roc_auc": _ci(auc_lo, auc_hi)}


def _results(tmp_path: Path, *, eff_auc=0.90, eff_ci=(0.87, 0.93), ext_auc=0.61,
             ext_ci=(0.60, 0.62), ext_sens=0.30, ext_spec=0.85, device="cpu",
             p_vgg=0.21, p_res=0.40, d_res=-0.01, unreadable=59, both=2, multiseed=False) -> Path:
    M = tmp_path / "run" / "metrics"
    M.mkdir(parents=True)
    audit = {"label_source": "dataset.csv column 'fractured'", "files_found": 4085,
             "unique_image_ids": 4083,
             "in_both_class_folders": [f"IMG{i}" for i in range(both)],
             "excluded_ambiguous_label": [], "excluded_folder_csv_conflict": [],
             "excluded_unreadable": [{"image_id": str(i), "label": 0} for i in range(unreadable)],
             "excluded_unreadable_positive": 0, "n_excluded": unreadable,
             "n_included": 4083 - unreadable}
    (M / "efficientnet_b0_training.json").write_text(json.dumps({
        "class_balance": {"train": {"n": 2816, "positive": 501, "negative": 2315, "positive_rate": 0.1779},
                          "val": {"n": 604, "positive": 108, "negative": 496, "positive_rate": 0.1788},
                          "test": {"n": 604, "positive": 108, "negative": 496, "positive_rate": 0.1788}},
        "epochs_run": 27, "best_epoch": 18, "best_val_auc": 0.91234, "train_seconds": 754.2,
        "environment": {"gpu": "Tesla T4", "cpu_model": "Intel(R) Xeon(R) CPU @ 2.20GHz",
                        "torch": "2.9.0+cu126"},
        "near_duplicate_audit": {"total": 137}, "data_audit": audit}))
    hs = {"target_sensitivity": 0.95, "threshold": 0.12, "val_sensitivity": 0.954,
          "val_specificity": 0.61, "test_metrics": _metrics(0.66, 0.93, 0.60, eff_auc, thr=0.12),
          "bootstrap_ci": _cis(*eff_ci)}
    (M / "efficientnet_b0_eval.json").write_text(json.dumps({
        "test_metrics": _metrics(0.85, 0.80, 0.86, eff_auc), "bootstrap_ci": _cis(*eff_ci),
        "high_sensitivity_operating_point": hs}))

    def blk(auc):
        return {"metrics": _metrics(0.7, 0.7, 0.7, auc), "ci": _cis(auc - 0.03, auc + 0.03)}

    def cmp(diff, p):
        return {"delong": {"difference": diff, "p_value": p}, "mcnemar": {"p_value": p}}
    (M / "all_models.json").write_text(json.dumps({
        "efficientnet_b0": blk(eff_auc), "LogisticRegression": blk(0.62),
        "RandomForest": blk(0.70), "vgg16": blk(eff_auc - 0.02), "resnet50": blk(eff_auc - d_res),
        "reference": "efficientnet_b0",
        "comparisons": {"efficientnet_b0_vs_LogisticRegression": cmp(eff_auc - 0.62, 1e-9),
                        "efficientnet_b0_vs_RandomForest": cmp(eff_auc - 0.70, 1e-7),
                        "efficientnet_b0_vs_vgg16": cmp(0.02, p_vgg),
                        "efficientnet_b0_vs_resnet50": cmp(d_res, p_res)}}))
    (M / "flagged_pairs_full_resolution.json").write_text(json.dumps(_copy_record(1)))
    (M / "sensitivity_cross_partition_copy.json").write_text(json.dumps(
        {"removed_test_images": ["IMG0004072"], "all": {"efficientnet_b0": eff_auc},
         "without_copies": {"efficientnet_b0": eff_auc - 0.001}}))
    hwb = {"without_hardware": {"n": 584, "roc_auc": eff_auc - 0.01, "roc_auc_ci": [0.8, 0.9],
                                "sensitivity": 0.8, "specificity": 0.88}}
    (M / "hardware_subgroup.json").write_text(json.dumps(
        {"release_hardware_by_label": {"hardware=1": {"fractured=0": 2, "fractured=1": 97}},
         "test_counts": {"with_hardware": 19, "with_hardware_fractured": 19,
                         "without_hardware": 584, "without_hardware_fractured": 89},
         "efficientnet_b0": hwb, "resnet50": hwb}))
    t = {"device": device, "n_runs": 30, "mean_ms": 41.26, "std_ms": 1.52, "p95_ms": 44.1,
         "torch_threads": 2, "cpu_model": "Intel(R) Xeon(R) CPU @ 2.20GHz"}
    (M / "inference_timing.json").write_text(json.dumps(
        {"efficientnet_b0": t, "resnet50": {**t, "mean_ms": 120.0}, "vgg16": {**t, "mean_ms": 300.0}}))
    (M / "external_grazpedwri_eval.json").write_text(json.dumps({
        "n_images": 20327, "n_patients": 6091, "external_prevalence": 0.6666,
        "test_metrics": _metrics(0.5, ext_sens, ext_spec, ext_auc, n=20327, pos=13550),
        "bootstrap_ci": _cis(*ext_ci), "excluded_unreadable": [],
        "delta_roc_auc_external_minus_internal": ext_auc - eff_auc,
        "high_sensitivity_operating_point": {"threshold": 0.12,
                                             "test_metrics": _metrics(0.6, 0.7, 0.4, ext_auc),
                                             "bootstrap_ci": _cis(*ext_ci)}}))
    if multiseed:
        (M / "multiseed_summary.json").write_text(json.dumps(
            {"n_seeds": 5, "test_roc_auc": {"mean": 0.9012, "sd": 0.0071, "min": 0.893, "max": 0.911}}))
    return tmp_path / "run"


# ------------------------------------------------------------------ numbers
def test_values_are_read_not_rounded_by_hand(tmp_path):
    v, notes = fp.build_map(_results(tmp_path))
    assert notes == []
    assert (v["R1"], v["R2"], v["R3b"]) == ("4,024", "717", "17.8%")
    assert v["R17"] == "0.900" and v["R17ci"] == "0.870 to 0.930"
    assert v["R9"] == "0.9123" and v["R10"] == "12.6 min" and v["R11"] == "one Tesla T4 GPU"
    assert v["R29n"] == "20,327" and v["R29pat"] == "6,091" and v["R29prev"] == "66.7%"
    assert v["R30"] == "-0.290" and v["R31"] == "137"
    assert v["R25b"] == "< 0.001" and v["R25f"] == "0.210"


def test_best_epoch_is_reported_one_based(tmp_path):
    """The training record stores a 0-based index; 'epoch 18' would be wrong."""
    v, _ = fp.build_map(_results(tmp_path))
    assert v["R7"] == "27" and v["R8"] == "19"


def test_latency_is_filled_only_from_a_cpu_measurement(tmp_path):
    v, notes = fp.build_map(_results(tmp_path))
    assert v["R28"] == "41.3 ms" and v["R28e"] == "41.3 +/- 1.5 ms"
    assert v["R28d"] == "two threads of an Intel Xeon CPU @ 2.20GHz (PyTorch 2.9.0)"
    v2, notes2 = fp.build_map(_results(tmp_path / "gpu", device="cuda"))
    assert "R28" not in v2 and "R28e" not in v2 and "R28d" not in v2
    assert any("not measured on the CPU" in n for n in notes2)


# ---------------------------------------------------------------- sentences
def test_holm_adjustment_is_step_down_and_monotone():
    adj = fp.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.005})
    assert adj == pytest.approx({"d": 0.02, "a": 0.03, "c": 0.06, "b": 0.06})
    assert fp.holm({"x": 0.5, "y": 0.9})["y"] == 1.0


def test_significance_sentence_separates_significant_from_not(tmp_path):
    v, _ = fp.build_map(_results(tmp_path))
    s = v["R25note"]
    assert "over the four DeLong comparisons" in s
    assert "significantly higher than that of logistic regression and the random forest" in s
    assert "adjusted $p<0.001$" in s
    assert "its difference from VGG16 and ResNet-50 was not significant" in s
    assert "adjusted $p\\geq0.420$" in s            # Holm: min(2 * 0.21, 1), then max with 0.40
    assert "The highest point estimate was that of ResNet-50 (0.910)." in s


def test_significance_sentence_reports_a_baseline_that_beats_the_model(tmp_path):
    v, _ = fp.build_map(_results(tmp_path, d_res=-0.04, p_res=0.001))
    s = v["R25note"]
    assert "it was significantly lower than that of ResNet-50 (adjusted $p=0.002$)" in s
    assert "its difference from VGG16 was not significant (adjusted $p=0.210$)" in s


def test_significance_sentence_when_nothing_is_significant():
    allm = {"efficientnet_b0": {"metrics": {"roc_auc": 0.7}},
            "vgg16": {"metrics": {"roc_auc": 0.69}}, "resnet50": {"metrics": {"roc_auc": 0.68}},
            "comparisons": {"efficientnet_b0_vs_vgg16": {"delong": {"difference": 0.01, "p_value": 0.6}},
                            "efficientnet_b0_vs_resnet50": {"delong": {"difference": 0.02, "p_value": 0.3}}}}
    s = fp.sentence_significance(allm)
    assert "over the two DeLong comparisons" in s
    assert "no difference in ROC-AUC between the proposed model and any baseline was significant" in s
    assert "highest point estimate was" not in s


def test_exclusion_sentence_states_measured_counts(tmp_path):
    v, _ = fp.build_map(_results(tmp_path))
    s = v["X1"]
    assert "4{,}085 image files for 4{,}083 distinct images" in s
    assert "Of these, 59 could not be decoded" in s and "all in the non-fractured class" in s
    assert "The two images stored in both class folders were kept once, under their" in s


def test_exclusion_sentence_reports_copies_of_one_radiograph():
    base = {"files_found": 4085, "unique_image_ids": 4083, "in_both_class_folders": [],
            "excluded_ambiguous_label": [], "excluded_folder_csv_conflict": [],
            "excluded_unreadable": []}
    s = fp.sentence_exclusions({**base, "same_picture_groups": 93,
                                "images_in_same_picture_groups": 198,
                                "same_picture_groups_with_both_labels": 5})
    assert ("198 images form 93 groups of one radiograph stored more than once or exposed "
            "again almost identically; each group was kept in one partition, and five of "
            "them carry both labels.") in s
    s1 = fp.sentence_exclusions({**base, "same_picture_groups": 1,
                                 "images_in_same_picture_groups": 2})
    assert "Two images form one group of one radiograph" in s1 and "both labels" not in s1
    assert "No radiograph is stored twice." in fp.sentence_exclusions(
        {**base, "same_picture_groups": 0, "images_in_same_picture_groups": 0})
    assert "stored more than once" not in fp.sentence_exclusions(base)   # older record


def test_exclusion_sentence_flags_a_label_count_that_differs_from_the_paper():
    base = {"files_found": 4085, "unique_image_ids": 4083, "in_both_class_folders": [],
            "excluded_ambiguous_label": [], "excluded_folder_csv_conflict": [],
            "excluded_unreadable": [], "label_source": "dataset.csv column 'fractured'"}
    s = fp.sentence_exclusions({**base, "included_positive": 719,
                                "excluded_unreadable_positive": 0})
    assert "marks 719 images as fractured, against 717 in~\\cite{fracatlas}." in s
    s2 = fp.sentence_exclusions({**base, "included_positive": 717,
                                 "excluded_unreadable_positive": 0})
    assert "against 717" not in s2


def test_exclusion_sentence_when_the_release_is_clean(tmp_path):
    v, _ = fp.build_map(_results(tmp_path, unreadable=0, both=0))
    assert v["X1"].endswith("Every image could be decoded and none was excluded.")
    assert "could not be decoded" not in v["X1"] and "both class folders" not in v["X1"]
    v1, _ = fp.build_map(_results(tmp_path / "one", unreadable=1, both=1))
    assert "Of these, one could not be decoded" in v1["X1"] and "and was excluded" in v1["X1"]
    assert "The one image stored in both class folders was kept once, under its" in v1["X1"]


def test_discussion_sentences_follow_the_numbers(tmp_path):
    v, _ = fp.build_map(_results(tmp_path))
    assert v["D1"].startswith("The interval excludes 0.5")
    assert "second-highest point estimate among the five models" in v["D1"]
    assert "lower than internal by 0.290 (0.610 against 0.900)" in v["D3"]
    assert "do not overlap" in v["D3"] and "includes 0.5" not in v["D3"]
    assert "from 0.800 internally to 0.300 externally" in v["D4"]
    assert "recalibrated locally" in v["D4"]
    assert "triage threshold of 0.120" in v["D2"] and "was not met on the test partition" in v["D2"]
    assert "On 604 internal test images" in v["D5"] and "a change of $-$0.290" in v["D5"]
    assert v["SEEDNOTE"] == "Training used a single seed."


def test_discussion_sentences_do_not_claim_what_the_intervals_do_not_show(tmp_path):
    v, _ = fp.build_map(_results(tmp_path, eff_auc=0.55, eff_ci=(0.47, 0.63), ext_auc=0.553,
                                 ext_ci=(0.49, 0.61), ext_sens=0.78, ext_spec=0.84,
                                 multiseed=True))
    assert v["D1"].startswith("The interval includes 0.5, so discrimination above chance is not")
    assert "differed by less than 0.01" in v["D3"] and "overlap, so" in v["D3"]
    assert "external interval includes 0.5" in v["D3"]
    assert "moved by less than 0.10 on either axis" in v["D4"] and "recalibrated" not in v["D4"]
    assert v["SEEDNOTE"].startswith("Across five training seeds on the same partition")
    assert "0.901 $\\pm$ 0.007" in v["SEEDNOTE"]


def test_rank_phrase_covers_first_and_last():
    def allm(e, others):
        d = {"efficientnet_b0": {"metrics": {"roc_auc": e}}}
        d.update({f"m{i}": {"metrics": {"roc_auc": a}} for i, a in enumerate(others)})
        return d
    assert "the highest point estimate among the three" in fp.rank_phrase(allm(0.9, [0.8, 0.7]))
    assert "the lowest point estimate among the three" in fp.rank_phrase(allm(0.6, [0.8, 0.7]))
    assert fp.rank_phrase({"efficientnet_b0": {"metrics": {"roc_auc": 0.9}}}) is None


# ---------------------------------------------------------------- the file
TEMPLATE = r"""\newcommand{\FILL}[1]{[#1]}
%%MUTATION-MACROS-BEGIN
\newcommand{\MUTTESTS}{1}
%%MUTATION-MACROS-END
\begin{document}
Prevalence \FILL{R3b}, device \FILL{R11}, p \FILL{R25b}. \FILL{R25note}
%%> guidance for the author
Seen: \FILL{R27} at \FILL{URL}.
\end{document}
"""


def test_fill_escapes_plain_values_and_keeps_generated_latex(tmp_path):
    res = _results(tmp_path)
    tex = tmp_path / "p.tex"; tex.write_text(TEMPLATE)
    notes = tmp_path / "notes.json"
    notes.write_text(json.dumps({"R27": "100% of maps & more", "URL": "https://example.org/a_b"}))
    values, _ = fp.build_map(res, notes)
    filled, unresolved = fp.fill_tex(tex, values, tmp_path / "out.tex", False, None)
    out = (tmp_path / "out.tex").read_text()
    assert unresolved == [] and filled == 6
    assert "Prevalence 17.8\\%" in out and "p $<$ 0.001" in out
    assert "$\\alpha=0.05$" in out                      # generated LaTeX not escaped again
    assert "100\\% of maps \\& more" in out and "\\url{https://example.org/a_b}" in out
    assert "\\newcommand{\\FILL}[1]{[#1]}" in out      # the macro definition is untouched
    assert "%%> guidance" not in out                    # stripped once nothing is missing
    assert fp.check(tmp_path / "out.tex") == 0


def test_signed_numbers_get_a_true_minus_sign():
    assert fp.tex_escape("-0.290") == "$-$0.290" and fp.tex_escape("+0.027") == "$+$0.027"
    assert fp.tex_escape("0.290") == "0.290" and fp.tex_escape("x-ray") == "x-ray"
    assert fp.tex_signed(-0.2904) == "$-$0.290"


def test_fill_leaves_what_it_cannot_source_and_says_so(tmp_path):
    res = _results(tmp_path)
    tex = tmp_path / "p.tex"; tex.write_text(TEMPLATE)
    values, _ = fp.build_map(res, None)                  # no manual notes
    _, unresolved = fp.fill_tex(tex, values, tmp_path / "out.tex", False, None)
    out = (tmp_path / "out.tex").read_text()
    assert unresolved == ["R27", "URL"]
    assert "\\FILL{R27}" in out and "%%> guidance" in out
    assert fp.check(tmp_path / "out.tex") == 1


def test_todo_notes_are_not_accepted_as_text(tmp_path):
    notes = tmp_path / "n.json"
    notes.write_text(json.dumps({"R27": "TODO describe the maps", "AFFIL": "  "}))
    values, _ = fp.build_map(_results(tmp_path), notes)
    assert "R27" not in values and "AFFIL" not in values


def test_mutation_macros_come_from_the_record_and_survivors_are_flagged(tmp_path):
    rec = {"tests_in_suite": 120, "valid": 54, "killed": 54, "survived": 0, "modules": 13,
           "by_module": {m: {"killed": 2, "total": 2} for m in fp.MODULE_MACRO}}
    path = tmp_path / "mutation.json"; path.write_text(json.dumps(rec))
    text, problems = fp.apply_mutation_macros(TEMPLATE, path)
    assert problems == []
    assert "\\newcommand{\\MUTTESTS}{120}" in text and "\\newcommand{\\MTOTAL}{54/54}" in text
    assert "\\newcommand{\\MDATA}{2/2}" in text and "\\MUTTESTS}{1}" not in text
    rec.update(killed=53, survived=1, survivors=["M20"])
    path.write_text(json.dumps(rec))
    _, problems = fp.apply_mutation_macros(TEMPLATE, path)
    assert any("SURVIVED" in p and "M20" in p for p in problems)


def test_old_mutation_record_does_not_overwrite_the_macros(tmp_path):
    path = tmp_path / "old.json"
    path.write_text(json.dumps({"mutants_total": 46, "killed": 46, "survived": 0}))
    text, problems = fp.apply_mutation_macros(TEMPLATE, path)
    assert text == TEMPLATE and any("predates" in p for p in problems)


# ------------------------------------------------ post hoc sentences X2, X3
def _copy_record(copies):
    return {"pairs_checked": 111, "highest_correlation_below_cutoff": 0.9706,
            "copies": [{"a": "IMG0002646", "a_split": "train", "a_label": 1,
                        "b": "IMG0004072", "b_split": "test", "b_label": 1,
                        "thumbnail_correlation": 0.98,
                        "full_resolution_correlation": 0.99996}][:copies]}


def test_copy_sentence_names_the_copy_and_the_effect_on_the_test_auc():
    sens = {"removed_test_images": ["IMG0004072"],
            "all": {"efficientnet_b0": 0.92686}, "without_copies": {"efficientnet_b0": 0.92618}}
    s = fp.sentence_copies(_copy_record(1), sens)
    assert "one of the 111 listed pairs is the same radiograph" in s
    assert "IMG0004072, test" in s and "both fractured" in s
    assert "from 0.927 to 0.926" in s and "0.971" in s


def test_copy_sentence_when_no_copy_remains_claims_none():
    s = fp.sentence_copies(_copy_record(0), None)
    assert "none of the 111 listed pairs" in s and "0.971" in s


def test_hardware_sentence_reports_release_counts_and_both_networks():
    blk = lambda auc, lo, hi, se: {"without_hardware": {"n": 584, "roc_auc": auc,
                                                        "roc_auc_ci": [lo, hi],
                                                        "sensitivity": se, "specificity": 0.88}}
    hw = {"release_hardware_by_label": {"hardware=1": {"fractured=0": 2, "fractured=1": 97}},
          "test_counts": {"with_hardware": 19, "with_hardware_fractured": 19,
                          "without_hardware": 584, "without_hardware_fractured": 89},
          "efficientnet_b0": blk(0.9156, 0.883, 0.945, 0.798),
          "resnet50": blk(0.8817, 0.837, 0.923, 0.764)}
    s = fp.sentence_hardware(hw)
    assert "97 of the 99 images" in s and "19 such images (19 fractured)" in s
    assert "EfficientNet-B0 reached an ROC-AUC of 0.916 (0.883 to 0.945)" in s
    assert "ResNet-50 reached an ROC-AUC of 0.882" in s
    assert fp.sentence_hardware(None) is None
