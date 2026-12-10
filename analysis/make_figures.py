#!/usr/bin/env python3
"""
make_figures.py
===============

Draws every figure of the manuscript and of the supplementary file from the
result files only (no image data and no model are needed).

    python analysis/make_figures.py --results results --derived results/derived --out paper/figures

Run ``analysis/derive_paper_numbers.py`` first: three figures read its tables.

Main-text figures
    Fig1.pdf  flow of images from the two public releases to the analysis
    Fig2.pdf  ROC curves, (a) internal test partition, (b) external cohort
    Fig3.pdf  internal and external ROC-AUC of every run (3 architectures x 5 training seeds)
    Fig4.pdf  (a) reliability diagram, (b) external ROC-AUC by subgroup
    Fig5.png  Grad-CAM examples (the pipeline's own panel with its heading line cropped off)
Supplementary figures
    FigS1.pdf training curves
    FigS2.pdf precision-recall curves
    FigS3.pdf reliability diagrams of the three networks

House rules followed (Journal of Medical Systems, Springer): no title inside a
figure, sans-serif lettering of 8 to 10 pt at the final width of 174 mm,
lower-case panel letters, and every series distinguishable without colour
(line style or marker shape differ as well).
"""
from __future__ import annotations

import argparse
import json
import ntpath
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from sklearn.metrics import precision_recall_curve, roc_curve

FULL_WIDTH_IN = 6.85          # 174 mm, the full text width of the journal page
BASE, SMALL, TICK = 10, 9, 8  # the three type sizes used (points)

# One colour, one line style and one marker per model, reused in every figure.
# The colours are from the Okabe-Ito colour-blind-safe set.
STYLE = {
    "efficientnet_b0":    dict(label="EfficientNet-B0",     color="#0072B2", ls="-",            marker="o"),
    "vgg16":              dict(label="VGG16",               color="#009E73", ls=(0, (5, 1.5)),  marker="s"),
    "resnet50":           dict(label="ResNet-50",           color="#D55E00", ls=(0, (1, 1)),    marker="^"),
    "RandomForest":       dict(label="Random forest",       color="#555555", ls=(0, (6, 2, 1, 2)), marker="D"),
    "LogisticRegression": dict(label="Logistic regression", color="#999999", ls=(0, (2, 2)),    marker="v"),
}
CNNS = ["efficientnet_b0", "vgg16", "resnet50"]
PRIMARY = "fracatlas_efficientnet_b0"   # folder of the primary analysis (training seed 42)


def set_style() -> None:
    """Matplotlib settings shared by all figures."""
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": BASE, "axes.labelsize": BASE, "axes.titlesize": BASE,
        "legend.fontsize": SMALL, "xtick.labelsize": TICK, "ytick.labelsize": TICK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
        "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600, "savefig.bbox": "tight",
        "lines.linewidth": 1.5,
    })


def letter(ax, s: str) -> None:
    """Bold lower-case panel letter outside the top-left corner of an axes."""
    ax.text(-0.16, 1.03, s, transform=ax.transAxes, fontsize=BASE + 1, fontweight="bold", va="bottom", ha="left")


def read_json(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


# --------------------------------------------------------------------------
def fig1_flow(results: str):
    """Flow diagram.  Every count is read from the training and external result files."""
    tr = read_json(os.path.join(results, PRIMARY, "metrics", "efficientnet_b0_training.json"))
    ex = read_json(os.path.join(results, PRIMARY, "metrics", "external_grazpedwri_eval.json"))
    au, cb = tr["data_audit"], tr["class_balance"]
    fig, ax = plt.subplots(figsize=(FULL_WIDTH_IN, 5.3))
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
    ink = "#333333"

    def box(x, y, w, h, text, face="#F2F2F2"):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=1.0",
                                    fc=face, ec=ink, lw=0.8))
        ax.text(x, y, text, ha="center", va="center", fontsize=TICK, linespacing=1.3)

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8, lw=0.9, color=ink,
                                     shrinkA=0, shrinkB=0))

    def line(xs, ys):
        ax.plot(xs, ys, color=ink, lw=0.9, solid_capstyle="butt")

    # ---- development cohort (left) ----
    ax.text(30, 99, "Development cohort", ha="center", va="top", fontsize=SMALL, fontweight="bold")
    box(30, 87, 48, 11, f"FracAtlas public release\n{au['unique_image_ids']:,} radiographs, "
                         f"{au['included_positive']:,} labelled fractured")
    box(54, 70.5, 20, 14, f"Excluded: {au['n_excluded']}\nfile truncated,\nnot decodable\n(all not fractured)", face="#FFFFFF")
    box(30, 54, 48, 13, f"Analysed\n{au['n_included']:,} radiographs\n{au['included_positive']:,} fractured, "
                         f"{au['included_negative']:,} not fractured")
    arrow(30, 81.5, 30, 60.5); arrow(30, 70.5, 44, 70.5)
    line([30, 30], [47.5, 38]); line([10, 50], [38, 38])
    ax.text(32.5, 43.6, "split at image level, stratified by label;\ncopies of one picture kept together",
            ha="left", va="center", fontsize=TICK, style="italic")
    for x, key, name in [(10, "train", "Training"), (30, "val", "Validation"), (50, "test", "Internal test")]:
        c = cb[key]
        box(x, 22.5, 18, 18, f"{name}\n{c['n']:,} images\n{c['positive']:,} fractured\n({100 * c['positive'] / c['n']:.1f}%)")
        arrow(x, 38, x, 31.5)
    ax.text(20, 6, "weights fitted on training;\ncheckpoint and threshold\nchosen on validation", ha="center", va="center", fontsize=TICK)
    ax.text(50, 6, "threshold applied\nunchanged", ha="center", va="center", fontsize=TICK)

    # ---- external cohort (right) ----
    m = ex["test_metrics"]
    ax.plot([67.5, 67.5], [2, 98], color="#999999", lw=0.8, ls=(0, (3, 3)))
    ax.text(84, 99, "External cohort", ha="center", va="top", fontsize=SMALL, fontweight="bold")
    box(84, 87, 27, 13, f"GRAZPEDWRI-DX\npublic release\n{ex['n_images_in_release']:,} radiographs")
    box(84, 54, 27, 13, f"Analysed\n{ex['n_images']:,} radiographs\n{ex['n_patients']:,} patients")
    box(84, 22.5, 27, 18, f"External test\n{m['n']:,} images\n{m['n_positive']:,} fractured\n({100 * m['n_positive'] / m['n']:.1f}%)")
    arrow(84, 80.5, 84, 60.5); arrow(84, 47.5, 84, 31.5)
    ax.text(85.5, 70.5, "none excluded", ha="left", va="center", fontsize=TICK, style="italic")
    ax.text(84, 6, "frozen network and\nfrozen threshold", ha="center", va="center", fontsize=TICK)
    return fig


def fig2_roc(results: str):
    """ROC curves of the primary analysis (training seed 42)."""
    allp = pd.read_csv(os.path.join(results, PRIMARY, "predictions", "all.csv"))
    test = allp[allp["split"] == "test"]
    fig, axes = plt.subplots(1, 2, figsize=(FULL_WIDTH_IN, 3.45), sharey=True)
    ax = axes[0]
    for key in ["efficientnet_b0", "vgg16", "resnet50", "RandomForest", "LogisticRegression"]:
        d = test[test["model"] == key]
        fpr, tpr, _ = roc_curve(d["y_true"], d["y_prob"])
        s = STYLE[key]
        ax.plot(fpr, tpr, color=s["color"], ls=s["ls"], label=s["label"])
    ax.set_xlabel("1 − specificity"); ax.set_ylabel("Sensitivity")
    letter(ax, "a")
    ax = axes[1]
    for key in CNNS:
        folder = f"fracatlas_{key}"
        d = pd.read_csv(os.path.join(results, folder, "predictions", "external_grazpedwri_predictions.csv"))
        fpr, tpr, _ = roc_curve(d["y_true"], d["y_prob"])
        s = STYLE[key]
        ax.plot(fpr, tpr, color=s["color"], ls=s["ls"])
        if key == "efficientnet_b0":   # the operating point produced by the frozen threshold
            thr = read_json(os.path.join(results, PRIMARY, "metrics", "external_grazpedwri_eval.json"))["threshold"]
            pred = d["y_prob"] >= thr
            sens = (pred & (d["y_true"] == 1)).sum() / (d["y_true"] == 1).sum()
            fpr0 = (pred & (d["y_true"] == 0)).sum() / (d["y_true"] == 0).sum()
            ax.plot([fpr0], [sens], marker="o", ms=6.5, mfc="white", mec=s["color"], mew=1.6, ls="none", zorder=5)
            ax.annotate("frozen threshold\n(EfficientNet-B0)", (fpr0, sens), xytext=(0.27, sens), fontsize=TICK,
                        ha="center", va="center", arrowprops=dict(arrowstyle="-", lw=0.6, color="#333333", shrinkB=5))
    ax.set_xlabel("1 − specificity")
    letter(ax, "b")
    for ax in axes:
        ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02); ax.set_aspect("equal")
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1]); ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    # one legend for both panels, below them, so that it never covers a curve
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=TICK, handlelength=2.6, columnspacing=1.2, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(wspace=0.12, bottom=0.24)
    return fig


def fig3_seeds(derived: str):
    """ROC-AUC of every run with its 95 % interval: filled = internal test, open = external."""
    d = pd.read_csv(os.path.join(derived, "seeds_per_run.csv"))
    fig, ax = plt.subplots(figsize=(FULL_WIDTH_IN * 0.72, 3.5))
    offs = np.linspace(-0.26, 0.26, 5)
    for i, key in enumerate(CNNS):
        s = STYLE[key]
        g = d[d["architecture"] == key].sort_values("train_seed")
        x = i + offs
        ax.errorbar(x, g["int_auc"], yerr=[g["int_auc"] - g["int_auc_lo"], g["int_auc_hi"] - g["int_auc"]],
                    fmt=s["marker"], color=s["color"], ms=5.5, lw=0.9, capsize=0)
        ax.errorbar(x, g["ext_auc"], yerr=[g["ext_auc"] - g["ext_auc_lo"], g["ext_auc_hi"] - g["ext_auc"]],
                    fmt=s["marker"], color=s["color"], mfc="white", ms=5.5, lw=0.9, capsize=0)
    ax.set_xticks(range(3)); ax.set_xticklabels([STYLE[k]["label"] for k in CNNS], fontsize=BASE)
    ax.set_ylabel("ROC-AUC (95% CI)"); ax.set_ylim(0.65, 1.0); ax.set_xlim(-0.5, 2.5)
    ax.tick_params(axis="x", length=0)
    ax.text(2.46, 0.985, "internal test (filled markers)", ha="right", va="center", fontsize=SMALL)
    ax.text(2.46, 0.668, "external cohort (open markers)", ha="right", va="center", fontsize=SMALL)
    return fig


def fig4_calibration_subgroups(derived: str):
    """(a) reliability diagram of the primary network; (b) its external ROC-AUC within the pre-specified subgroups."""
    cur = pd.read_csv(os.path.join(derived, "calibration_curves.csv"))
    sub = pd.read_csv(os.path.join(derived, "external_subgroups.csv"))
    H = 3.5
    fig = plt.figure(figsize=(FULL_WIDTH_IN, H))
    side = 0.35                                              # panel a is square: same length in inches on both axes
    ax = fig.add_axes([0.085, 0.17, side, side * FULL_WIDTH_IN / H])
    c = STYLE["efficientnet_b0"]["color"]
    for cohort, mk, mfc, lab in [("internal test", "o", c, "internal test"), ("external", "s", "white", "external cohort")]:
        g = cur[(cur["architecture"] == "efficientnet_b0") & (cur["cohort"] == cohort)]
        ax.plot(g["mean_predicted"], g["observed_rate"], marker=mk, mfc=mfc, mec=c, color=c, ms=5.5,
                ls="-" if cohort == "internal test" else (0, (4, 2)), label=lab)
    ax.plot([0, 1], [0, 1], color="#BBBBBB", lw=0.8, zorder=0)
    ax.set_xlabel("Predicted probability of fracture"); ax.set_ylabel("Observed fraction fractured")
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1]); ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.legend(loc="lower right", borderaxespad=0.3, handlelength=2.4, fontsize=TICK)
    letter(ax, "a")

    ax = fig.add_axes([0.655, 0.17, 0.245, side * FULL_WIDTH_IN / H])   # same height as panel a
    rows = [("all", "all", "All images"),
            ("initial_exam", "yes", "Initial examination"), ("initial_exam", "no", "Follow-up examination"),
            ("cast", "no", "No cast"), ("cast", "yes", "Cast present"),
            ("metal", "no", "No metal"), ("metal", "yes", "Metal present"),
            ("osteopenia", "no", "No osteopenia"), ("osteopenia", "yes", "Osteopenia"),
            ("sex", "female", "Female"), ("sex", "male", "Male"),
            ("age", "under 6 years", "Age under 6 years"), ("age", "6 to under 12 years", "Age 6 to under 12 years"),
            ("age", "12 years and over", "Age 12 years and over")]
    y, labels, pos, last_group = [], [], 0.0, None
    for group, level, lab in rows:
        if last_group is not None and group != last_group:
            pos += 0.5                                    # small gap between subgroup families
        r = sub[(sub["subgroup"] == group) & (sub["level"] == level)].iloc[0]
        ax.errorbar(r["auc"], pos, xerr=[[r["auc"] - r["auc_lo"]], [r["auc_hi"] - r["auc"]]], fmt="D" if group == "all" else "s",
                    color=c, mfc=c if group == "all" else "white", ms=5, lw=1.0, capsize=0)
        ax.text(1.03, pos, f"{int(r['n_images']):,}", transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=TICK)
        y.append(pos); labels.append(lab)
        last_group = group; pos += 1
    ax.text(1.03, -1.0, "images", transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=TICK)
    ax.axvline(0.5, color="#888888", lw=0.8, ls=(0, (3, 2)), zorder=0)
    ax.text(0.492, -1.0, "chance", ha="right", va="center", fontsize=TICK, color="#555555")
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=TICK)
    ax.set_ylim(max(y) + 0.8, -1.5)
    ax.set_xlim(0.33, 0.80); ax.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8]); ax.set_xlabel("External ROC-AUC (95% CI)")
    ax.tick_params(axis="y", length=0)
    fig.text(0.47, 0.17 + side * FULL_WIDTH_IN / H * 1.03, "b", fontsize=BASE + 1, fontweight="bold", va="bottom", ha="left")
    return fig


def fig5_gradcam(results: str, out_png: str) -> None:
    """Crop the heading line off the Grad-CAM panel written by the pipeline (journal rule: no title in a figure)."""
    from PIL import Image
    im = Image.open(os.path.join(results, PRIMARY, "figures", "fig8_gradcam_examples.png")).convert("RGB")
    a = np.asarray(im).astype(int)
    nonwhite = (a.sum(axis=2) < 3 * 250).any(axis=1)          # rows that contain ink
    rows = np.flatnonzero(nonwhite)
    # the first block of inked rows is the heading; cut just before the second block starts
    gaps = np.flatnonzero(np.diff(rows) > 12)
    top = rows[gaps[0] + 1] - 12 if len(gaps) else 0
    im.crop((0, max(top, 0), im.width, im.height)).save(out_png, dpi=(400, 400))


def figS1_training(results: str):
    fig, axes = plt.subplots(1, 2, figsize=(FULL_WIDTH_IN, 3.0), gridspec_kw=dict(wspace=0.32))
    ax = axes[0]
    for key in CNNS:
        tr = read_json(os.path.join(results, f"fracatlas_{key}", "metrics", f"{key}_training.json"))
        h = pd.DataFrame(tr["history"]); s = STYLE[key]
        ax.plot(h["epoch"], h["val_auc"], color=s["color"], ls=s["ls"], label=s["label"])
        ax.plot([tr["best_epoch"]], [h.loc[h["epoch"] == tr["best_epoch"], "val_auc"].iloc[0]], marker=s["marker"],
                color=s["color"], ms=6, ls="none")
    ax.axvline(9.5, color="#888888", lw=0.8, ls=(0, (3, 2)), zorder=0)
    ax.text(8.9, 0.985, "backbone\nunfrozen", fontsize=TICK, va="top", ha="right", color="#555555")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Validation ROC-AUC"); ax.set_ylim(0.70, 0.99)
    ax.legend(loc="lower right", fontsize=TICK); letter(ax, "a")
    ax = axes[1]
    tr = read_json(os.path.join(results, PRIMARY, "metrics", "efficientnet_b0_training.json"))
    h = pd.DataFrame(tr["history"]); c = STYLE["efficientnet_b0"]["color"]
    ax.plot(h["epoch"], h["train_loss"], color=c, ls="-", label="training (class-weighted)")
    ax.plot(h["epoch"], h["val_loss"], color=c, ls=(0, (4, 2)), label="validation")
    ax.axvline(tr["best_epoch"], color="#888888", lw=0.8, ls=(0, (1, 1.5)), zorder=0)
    ax.text(tr["best_epoch"] + 0.4, 0.80, "retained\ncheckpoint", fontsize=TICK, va="top", ha="left", color="#555555")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Binary cross-entropy loss"); ax.set_ylim(0, 1.45)
    ax.legend(loc="upper right", fontsize=TICK); letter(ax, "b")
    return fig


def figS2_pr(results: str):
    allp = pd.read_csv(os.path.join(results, PRIMARY, "predictions", "all.csv"))
    test = allp[allp["split"] == "test"]
    fig, axes = plt.subplots(1, 2, figsize=(FULL_WIDTH_IN, 3.45), sharey=True)
    ax = axes[0]
    for key in ["efficientnet_b0", "vgg16", "resnet50", "RandomForest", "LogisticRegression"]:
        d = test[test["model"] == key]; s = STYLE[key]
        p, r, _ = precision_recall_curve(d["y_true"], d["y_prob"])
        ax.plot(r, p, color=s["color"], ls=s["ls"], label=s["label"])
    prev = test[test["model"] == "efficientnet_b0"]["y_true"].mean()
    ax.axhline(prev, color="#BBBBBB", lw=0.8, zorder=0); ax.text(0.01, prev - 0.075, "prevalence", ha="left", fontsize=TICK, color="#555555")
    ax.set_xlabel("Sensitivity (recall)"); ax.set_ylabel("Precision")
    letter(ax, "a")
    ax = axes[1]
    for key in CNNS:
        d = pd.read_csv(os.path.join(results, f"fracatlas_{key}", "predictions", "external_grazpedwri_predictions.csv")); s = STYLE[key]
        p, r, _ = precision_recall_curve(d["y_true"], d["y_prob"])
        ax.plot(r, p, color=s["color"], ls=s["ls"])
    prev = d["y_true"].mean()
    ax.axhline(prev, color="#BBBBBB", lw=0.8, zorder=0); ax.text(0.01, prev - 0.055, "prevalence", ha="left", fontsize=TICK, color="#555555")
    ax.set_xlabel("Sensitivity (recall)")
    letter(ax, "b")
    for ax in axes:
        ax.set_xlim(-0.02, 1.02); ax.set_ylim(0, 1.03)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=TICK, handlelength=2.6, columnspacing=1.2, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(wspace=0.12, bottom=0.26)
    return fig


def figS3_reliability(derived: str):
    cur = pd.read_csv(os.path.join(derived, "calibration_curves.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(FULL_WIDTH_IN, 3.35), sharey=True)
    for ax, cohort, let in [(axes[0], "internal test", "a"), (axes[1], "external", "b")]:
        for key in CNNS:
            g = cur[(cur["architecture"] == key) & (cur["cohort"] == cohort)]; s = STYLE[key]
            ax.plot(g["mean_predicted"], g["observed_rate"], color=s["color"], ls=s["ls"], marker=s["marker"], ms=4.5, label=s["label"])
        ax.plot([0, 1], [0, 1], color="#BBBBBB", lw=0.8)
        ax.set_xlabel("Predicted probability of fracture"); ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02); ax.set_aspect("equal")
        letter(ax, let)
    axes[0].set_ylabel("Observed fraction fractured"); axes[0].legend(loc="upper left")
    fig.subplots_adjust(wspace=0.12)
    return fig


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True); ap.add_argument("--derived", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    set_style()
    for name, fig in [("Fig1", fig1_flow(a.results)), ("Fig2", fig2_roc(a.results)), ("Fig3", fig3_seeds(a.derived)),
                      ("Fig4", fig4_calibration_subgroups(a.derived)), ("FigS1", figS1_training(a.results)),
                      ("FigS2", figS2_pr(a.results)), ("FigS3", figS3_reliability(a.derived))]:
        fig.savefig(os.path.join(a.out, name + ".pdf")); plt.close(fig)
    fig5_gradcam(a.results, os.path.join(a.out, "Fig5.png"))
    print("figures written to", a.out)


if __name__ == "__main__":
    main()
