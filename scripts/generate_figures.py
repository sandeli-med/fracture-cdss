"""
Generate every publication figure from executed results.

Reads only files written by the pipeline. If a required input is absent the
figure is skipped and reported, never approximated.

Usage
-----
    python scripts/generate_figures.py --config configs/fracatlas_efficientnet_b0.yaml
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config
from src.evaluate import measure_inference_time
from src.explainability import GradCAM, select_representative_cases
from src.figures import (fig_confusion, fig_dataset_distribution,
                         fig_gradcam_panel, fig_inference_time,
                         fig_model_comparison, fig_near_duplicate_pairs,
                         fig_patient_flow, fig_pr, fig_roc, fig_training_curves)
from src.models import build_model, get_target_layer
from src.preprocessing import build_transforms
from src.statistics import select_threshold
from src.utils import describe_cpu, get_logger, save_json


# Names as they appear in the paper's tables, for figure legends.
DISPLAY = {"efficientnet_b0": "EfficientNet-B0 (proposed)", "resnet50": "ResNet-50",
           "vgg16": "VGG16", "LogisticRegression": "Logistic regression",
           "RandomForest": "Random forest", "smallcnn": "Small CNN"}


def load_json(p: Path):
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate figures from real results")
    ap.add_argument("--config", required=True)
    ap.add_argument("--arch", default=None)
    ap.add_argument("--latency-archs", nargs="+", default=None,
                    help="CNNs to time on the CPU (default: the CNNs evaluated in "
                         "all_models.json, so an untrained model is never timed)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    arch = args.arch or cfg.model.architecture
    out = Path(cfg.output_dir)
    figdir = out / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    M = out / "metrics"
    logger = get_logger("figures", out / "logs" / "figures.log")

    made, skipped = [], []

    training = load_json(M / f"{arch}_training.json")
    evaluation = load_json(M / f"{arch}_eval.json")
    allmodels = load_json(M / "all_models.json")
    external = load_json(M / "external_grazpedwri_eval.json")

    # ---- Figure 1: patient flow (CLAIM item 35) --------------------------
    if training:
        cb = training["class_balance"]
        n = {k: cb[k]["n"] for k in ("train", "val", "test")}
        total = sum(n.values())
        # Exclusions come from the measured data audit, never typed by hand.
        audit = training.get("data_audit") or {}
        excluded = int(audit.get("n_excluded", 0))
        level = str(training.get("split_level", "image"))
        counts = {"released": int(audit.get("unique_image_ids", total + excluded)),
                  "readable": total, "excluded": excluded, **n,
                  "split_label": ("Patient-grouped split\n(70 / 15 / 15)"
                                  if level.startswith("patient")
                                  else "Image-level stratified split\n(70 / 15 / 15)")}
        made.append(fig_patient_flow(counts, figdir / "fig1_patient_flow.png"))
    else:
        skipped.append("fig1_patient_flow (needs *_training.json)")

    # ---- Figure 2: class distribution ------------------------------------
    if training:
        made.append(fig_dataset_distribution(training["class_balance"],
                                             figdir / "fig2_dataset_distribution.png"))
    else:
        skipped.append("fig2_dataset_distribution")

    # ---- Figure 3: training curves ---------------------------------------
    if training and training.get("history"):
        made.append(fig_training_curves(training["history"],
                                        figdir / "fig3_training_curves.png",
                                        f" ({arch})"))
    else:
        skipped.append("fig3_training_curves")

    # ---- Audit sheet: closest cross-partition pairs, to be checked by eye --
    dup_pairs = ((training or {}).get("near_duplicate_audit") or {}).get("pairs_listed")
    if dup_pairs:
        made.append(fig_near_duplicate_pairs(dup_pairs, Path(cfg.data.root),
                                             figdir / "audit_near_duplicate_pairs.png"))
    else:
        logger.info("near-duplicate audit listed no pairs: no audit sheet drawn")

    # ---- Predictions are required for figures 4 to 8 ---------------------
    pred_path = out / "predictions" / "all.csv"
    preds = pd.read_csv(pred_path) if pred_path.exists() else None
    if preds is None:
        skipped.append("figures 4 to 8 (needs predictions/all.csv)")
    else:
        test = preds[(preds.model == arch) & (preds.split == "test")]
        val = preds[(preds.model == arch) & (preds.split == "val")]
        y, p = test.y_true.values, test.y_prob.values
        thr = (evaluation["test_metrics"]["threshold"] if evaluation
               else select_threshold(val.y_true.values, val.y_prob.values,
                                     cfg.eval.threshold_strategy))

        made.append(fig_confusion(y, (p >= thr).astype(int),
                                  figdir / "fig4_confusion_matrix.png"))

        prob_map = {DISPLAY.get(arch, arch): p}
        for name, g in preds[preds.split == "test"].groupby("model"):
            if name != arch:
                prob_map[DISPLAY.get(name, name)] = g.y_prob.values
        made.append(fig_roc(y, prob_map, figdir / "fig5_roc_curves.png"))
        made.append(fig_pr(y, prob_map, figdir / "fig6_pr_curves.png"))

        if allmodels:
            comparable = {DISPLAY.get(k, k).replace(" (proposed)", ""): v
                          for k, v in allmodels.items()
                          if isinstance(v, dict) and "metrics" in v}
            if comparable:
                made.append(fig_model_comparison(
                    comparable, figdir / "fig7_model_comparison.png"))
            else:
                skipped.append("fig7_model_comparison (no per-model blocks)")
        else:
            skipped.append("fig7_model_comparison (needs all_models.json)")

        # ---- Figure 8: Grad-CAM on real test images ----------------------
        ckpt = out / f"{arch}_best.pt"
        if ckpt.exists() and "path" in test.columns:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            ck = torch.load(ckpt, map_location=device, weights_only=False)
            model = build_model(arch, pretrained=False, dropout=cfg.model.dropout,
                                head_hidden=cfg.model.head_hidden,
                                in_channels=cfg.model.in_channels)
            model.load_state_dict(ck["state_dict"])
            norm = "imagenet" if cfg.model.pretrained else "zscore"
            tf = build_transforms(cfg.data.image_size, False, norm)
            sel = select_representative_cases(y, p, thr)
            from src.dataset import load_radiograph
            cases = {}
            with GradCAM(model, get_target_layer(model, arch)) as gc:
                for k, idx in sel.items():
                    if idx is None:
                        logger.info(f"no {k} in the test set; omitted from Figure 8")
                        continue
                    ipath = test.iloc[idx]["path"]
                    img = load_radiograph(ipath)  # 16-bit safe
                    cam, prob = gc(tf(img).unsqueeze(0))
                    disp = np.asarray(img.resize((cfg.data.image_size,) * 2).convert("L"),
                                      dtype=np.float32) / 255.0
                    cases[k] = {"image": disp, "cam": cam, "prob": prob,
                                "truth": int(y[idx]), "path": str(ipath)}
            if cases:
                made.append(fig_gradcam_panel(cases, figdir / "fig8_gradcam_examples.png"))
                # Which radiographs the panel shows, so the description in the
                # paper can be traced to files.
                save_json({k: {"path": c["path"], "truth": c["truth"],
                               "probability": c["prob"], "threshold": float(thr)}
                           for k, c in cases.items()}, M / "gradcam_cases.json")
                if len(cases) < 4:
                    logger.info(f"Figure 8 shows {len(cases)} of 4 case types. "
                                "Report the absence rather than substituting a case.")
            else:
                skipped.append("fig8_gradcam_examples (no representative cases)")
        else:
            skipped.append("fig8_gradcam_examples (needs checkpoint and prediction paths)")

    # ---- Figure 9: inference latency -------------------------------------
    # The paper reports CPU latency ("a hospital without GPUs"), so the CPU is
    # timed explicitly. "cuda if available" timed the GPU on a GPU machine and
    # the filled manuscript then called that number CPU inference.
    cpu = torch.device("cpu")
    hardware = {"cpu_model": describe_cpu(), "torch_threads": int(torch.get_num_threads()),
                "image_size": cfg.data.image_size}
    timings = {}
    cnns = ("efficientnet_b0", "resnet50", "vgg16")
    if args.latency_archs:
        lat_archs = list(args.latency_archs)
    elif allmodels and any(isinstance(allmodels.get(a), dict) for a in cnns):
        lat_archs = [a for a in cnns if isinstance(allmodels.get(a), dict)]
    else:
        lat_archs = list(cnns)
    for a in lat_archs:
        m = build_model(a, pretrained=False)
        timings[a] = {**measure_inference_time(m.to(cpu), cpu, cfg.data.image_size, 5, 30),
                      **hardware}
        logger.info(f"{a}: {timings[a]['mean_ms']:.1f} +/- "
                    f"{timings[a]['std_ms']:.1f} ms on CPU "
                    f"({hardware['torch_threads']} threads, {hardware['cpu_model']})")
    save_json(timings, M / "inference_timing.json")
    if torch.cuda.is_available():      # recorded for completeness, not used by the paper
        gpu = torch.device("cuda")
        save_json({a: {**measure_inference_time(build_model(a, pretrained=False).to(gpu),
                                                gpu, cfg.data.image_size, 5, 30),
                       "gpu": torch.cuda.get_device_name(0)}
                   for a in lat_archs},
                  M / "inference_timing_gpu.json")
    made.append(fig_inference_time(timings, figdir / "fig9_inference_time.png"))

    if external:
        logger.info(f"external ROC-AUC {external['test_metrics']['roc_auc']:.4f} "
                    f"(delta {external['delta_roc_auc_external_minus_internal']:+.4f})")

    # Manifest: filename, caption, where it belongs, and what produced it.
    CAPTIONS = {
        "fig1_patient_flow.png": (
            "Fig. 1. Flow of images from the public release through partitioning to "
            "analysis, with counts included and excluded at each step.",
            "Section 4.1, after the first paragraph", "class_balance in *_training.json"),
        "fig2_dataset_distribution.png": (
            "Fig. 2. Class distribution across the training, validation and test "
            "partitions.", "Section 4.1, beside Table I", "class_balance in *_training.json"),
        "fig3_training_curves.png": (
            "Fig. 3. Training and validation loss, and validation ROC-AUC per epoch. "
            "The dashed line marks the checkpoint retained.",
            "Section 4.2", "history in *_training.json"),
        "fig4_confusion_matrix.png": (
            "Fig. 4. Confusion matrix on the internal test partition at the "
            "validation-selected operating threshold.",
            "Section 4.3, after Table II", "predictions/all.csv"),
        "fig5_roc_curves.png": (
            "Fig. 5. Receiver operating characteristic curves for all models on the "
            "internal test partition.", "Section 4.4, after Table III", "predictions/all.csv"),
        "fig6_pr_curves.png": (
            "Fig. 6. Precision-recall curves with the class prevalence marked. "
            "Average precision is the more informative summary under class imbalance.",
            "Section 4.4, after Fig. 5", "predictions/all.csv"),
        "fig7_model_comparison.png": (
            "Fig. 7. ROC-AUC by model with 95% bootstrap confidence intervals.",
            "Section 4.4, after Fig. 6", "all_models.json"),
        "fig8_gradcam_examples.png": (
            "Fig. 8. Grad-CAM saliency for representative test cases: the most "
            "confident true positive and true negative, and the most confident false "
            "positive and least confident false negative.",
            "Section 4.7", "checkpoint + predictions/all.csv"),
        "fig9_inference_time.png": (
            "Fig. 9. Single-image inference latency by architecture, measured after "
            "warm-up on the stated hardware.",
            "Section 4.8", "inference_timing.json"),
    }
    lines = ["# Figure manifest", "",
             "Generated from executed results. Insert each figure at the stated location.",
             "", "| File | Paper location | Source data |", "|---|---|---|"]
    for f in made:
        cap, loc, srcd = CAPTIONS.get(f.name, ("", "unassigned", ""))
        lines.append(f"| `{f.name}` | {loc} | {srcd} |")
    lines += ["", "## Captions", ""]
    for f in made:
        cap, loc, _ = CAPTIONS.get(f.name, ("", "", ""))
        if cap:
            lines += [f"**{f.name}**", "", f"> {cap}", ""]
    if skipped:
        lines += ["## Not generated", ""] + [f"- {s}" for s in skipped]
    (figdir / "FIGURE_MANIFEST.md").write_text("\n".join(lines))

    print(f"\n  generated {len(made)} figure(s) in {figdir}")
    for f in made:
        print(f"    {f.name}  {f.stat().st_size // 1024} KB")
    if skipped:
        print(f"\n  skipped {len(skipped)}:")
        for s in skipped:
            print(f"    {s}")
        print("  Nothing was approximated. Run the missing stage and rerun this script.")


if __name__ == "__main__":
    main()
