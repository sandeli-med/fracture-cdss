"""
External testing on an independent cohort (CLAIM item 33).

Protocol
--------
The trained model AND the operating threshold are both frozen before the
external cohort is touched. Nothing from the external set influences training,
tuning, or threshold selection. Re-tuning the threshold on external data would
convert an external test into a second internal test and destroy the estimate
this script exists to produce.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.config import load_config
from src.dataset import RadiographDataset, load_grazpedwri_manifest
from src.models import build_model
from src.preprocessing import build_transforms
from src.statistics import bootstrap_ci, compute_metrics
from src.train import predict
from src.utils import capture_environment, get_logger, save_json, set_global_seed


class TolerantDataset(Dataset):
    """Record an undecodable image instead of aborting the whole cohort.

    One corrupt file among 20,327 would otherwise end the external test after
    the download and most of the inference. A failed image comes back with a
    NaN label; ``main`` drops those rows and lists them in the result file.
    """

    def __init__(self, ds: RadiographDataset, image_size: int):
        self.ds, self.size = ds, image_size

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, idx: int):
        try:
            return self.ds[idx]
        except RuntimeError:
            path = str(self.ds._resolve(self.ds.df.iloc[idx]["filepath"]))
            return (torch.zeros(3, self.size, self.size),
                    torch.tensor(float("nan"), dtype=torch.float32), path)


def main() -> None:
    ap = argparse.ArgumentParser(description="External test on a held-out cohort")
    ap.add_argument("--config", required=True, help="config used for TRAINING")
    ap.add_argument("--checkpoint", required=True, help="frozen model checkpoint")
    ap.add_argument("--external-root", required=True, help="external dataset root")
    ap.add_argument("--internal-eval", required=True,
                    help="internal *_eval.json, supplies the FROZEN threshold")
    ap.add_argument("--fracture-class-id", type=int, default=3)
    ap.add_argument("--out-name", default="external_grazpedwri")
    args = ap.parse_args()

    cfg = load_config(args.config)
    out = Path(cfg.output_dir)
    logger = get_logger("external", out / "logs" / "external.log")
    set_global_seed(cfg.seed)

    internal = json.loads(Path(args.internal_eval).read_text())
    threshold = float(internal["test_metrics"]["threshold"])
    internal_auc = internal["test_metrics"].get("roc_auc")
    logger.info(f"Frozen threshold from internal validation: {threshold:.4f}")

    root = Path(args.external_root)
    manifest = load_grazpedwri_manifest(root, args.fracture_class_id)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    arch = ck.get("arch", cfg.model.architecture)
    model = build_model(arch, pretrained=False, dropout=cfg.model.dropout,
                        head_hidden=cfg.model.head_hidden,
                        in_channels=cfg.model.in_channels).to(device)
    model.load_state_dict(ck["state_dict"])
    logger.info(f"Loaded {arch} from {args.checkpoint} (epoch {ck.get('epoch')})")

    norm = "imagenet" if cfg.model.pretrained else "zscore"
    ds = RadiographDataset(manifest, build_transforms(cfg.data.image_size, False, norm), root)
    loader = DataLoader(TolerantDataset(ds, cfg.data.image_size),
                        batch_size=cfg.train.batch_size, shuffle=False,
                        num_workers=cfg.train.num_workers)

    y, p, paths = predict(model, loader, device)
    keep = ~np.isnan(y)
    unreadable = [paths[i] for i in np.flatnonzero(~keep)]
    if unreadable:
        logger.info(f"{len(unreadable)} external image(s) could not be decoded "
                    f"and were excluded: {unreadable[:10]}")
    y, p = y[keep].astype(int), p[keep]
    paths = [paths[i] for i in np.flatnonzero(keep)]
    groups = manifest.patient_id.to_numpy()[keep]
    metrics = compute_metrics(y, p, threshold)
    # Patient-clustered intervals: several images per patient are correlated.
    ci = bootstrap_ci(y, p, threshold, cfg.eval.bootstrap_n, cfg.eval.bootstrap_ci,
                      cfg.seed, groups=groups)

    # The high-sensitivity threshold is frozen from internal validation too.
    hs_int = internal.get("high_sensitivity_operating_point")
    hs_ext = None
    if hs_int:
        t_hs = float(hs_int["threshold"])
        hs_ext = {"threshold": t_hs,
                  "threshold_source": "FROZEN from internal validation; not re-tuned",
                  "test_metrics": compute_metrics(y, p, t_hs),
                  "bootstrap_ci": bootstrap_ci(y, p, t_hs, cfg.eval.bootstrap_n,
                                               cfg.eval.bootstrap_ci, cfg.seed,
                                               groups=groups)}

    delta = (metrics["roc_auc"] - internal_auc) if (internal_auc and metrics["roc_auc"]) else None
    result = {
        "cohort": args.out_name,
        "threshold_source": "FROZEN from internal validation; not re-tuned",
        "threshold": threshold,
        "n_images": int(len(y)),
        "n_patients": int(len(np.unique(groups))),
        "n_images_in_release": int(len(manifest)),
        "excluded_unreadable": unreadable,
        "high_sensitivity_operating_point": hs_ext,
        "test_metrics": metrics,
        "bootstrap_ci": ci,
        "internal_roc_auc": internal_auc,
        # Prevalence differs sharply (FracAtlas ~0.18, GRAZPEDWRI-DX ~0.67), so
        # precision and accuracy are not comparable across cohorts; AUC,
        # sensitivity and specificity are.
        "external_prevalence": float(np.mean(y)),
        "internal_prevalence": internal["test_metrics"].get("prevalence"),
        "delta_roc_auc_external_minus_internal": delta,
        "environment": capture_environment(),
    }
    save_json(result, out / "metrics" / f"{args.out_name}_eval.json")
    (out / "predictions").mkdir(parents=True, exist_ok=True)  # was missing: crash
    pd.DataFrame({"path": paths, "y_true": y, "y_prob": p}).to_csv(
        out / "predictions" / f"{args.out_name}_predictions.csv", index=False)

    logger.info(f"EXTERNAL  n={len(y)}  acc={metrics['accuracy']:.4f} "
                f"sens={metrics['recall_sensitivity']:.4f} "
                f"spec={metrics['specificity']:.4f} auc={metrics['roc_auc']:.4f}")
    if delta is not None:
        logger.info(f"Delta ROC-AUC vs internal: {delta:+.4f}")
    logger.info(f"-> {out/'metrics'/(args.out_name + '_eval.json')}")


if __name__ == "__main__":
    main()
