"""
Training driver.

Protocol
--------
Staged transfer learning, matching the corrected methodology:
  Stage 1 - backbone frozen, train the head only (`head_only_epochs`).
  Stage 2 - unfreeze everything, continue at the same LR.
Checkpoint selection is on validation ROC-AUC, never on test.

Class imbalance is handled with `pos_weight` in BCEWithLogitsLoss rather than
resampling, so that the validation distribution stays at the true prevalence
and threshold selection is not distorted.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from src.config import Config, load_config
from src.dataset import (RadiographDataset, grouped_split, near_duplicate_audit,
                         verify_no_leakage)
from src.models import build_model, count_parameters, set_backbone_trainable
from src.preprocessing import build_transforms
from src.utils import Timer, capture_environment, get_logger, save_json, seed_worker, set_global_seed


def describe_split(cfg: Config, manifest: pd.DataFrame, data_audit: dict | None) -> str:
    """What the partition guarantees, in words, for the results record."""
    col = cfg.data.group_column
    if not col or col not in manifest.columns or manifest[col].nunique() == len(manifest):
        return "image (no multi-image groups in the manifest)"
    if (data_audit or {}).get("same_picture_groups") is not None:
        return ("image, stratified by label; copies of the same picture kept in one "
                "partition (no patient identifier in the release)")
    return "patient"


def make_loaders(cfg: Config, manifest: pd.DataFrame, root: Path, logger,
                 loader_seed: int | None = None):
    norm = "imagenet" if cfg.model.pretrained else "zscore"
    tr_df, va_df, te_df = grouped_split(
        manifest, cfg.data.val_fraction, cfg.data.test_fraction,
        cfg.seed, cfg.data.group_column)

    leak = verify_no_leakage({"train": tr_df, "val": va_df, "test": te_df},
                             cfg.data.group_column)
    if not leak["clean"]:
        raise RuntimeError(f"Split leakage detected: {leak['overlaps']}")
    logger.info(f"Split (grouped by {cfg.data.group_column}): "
                f"train={len(tr_df)} val={len(va_df)} test={len(te_df)} | leakage-free")

    ds = {
        "train": RadiographDataset(tr_df, build_transforms(cfg.data.image_size, True, norm), root),
        "val":   RadiographDataset(va_df, build_transforms(cfg.data.image_size, False, norm), root),
        "test":  RadiographDataset(te_df, build_transforms(cfg.data.image_size, False, norm), root),
    }
    # The partition is always drawn with cfg.seed, so every model and every
    # training seed is scored on the SAME test images. Only the shuffling
    # order follows the training seed.
    g = torch.Generator(); g.manual_seed(cfg.seed if loader_seed is None else loader_seed)
    loaders = {
        k: DataLoader(v, batch_size=cfg.train.batch_size, shuffle=(k == "train"),
                      num_workers=cfg.train.num_workers, worker_init_fn=seed_worker,
                      generator=g if k == "train" else None, drop_last=False)
        for k, v in ds.items()
    }
    return ds, loaders


@torch.no_grad()
def predict(model, loader, device) -> tuple[np.ndarray, np.ndarray, list[str]]:
    model.eval()
    probs, ys, paths = [], [], []
    for x, y, p in loader:
        logits = model(x.to(device)).squeeze(1)
        probs.append(torch.sigmoid(logits).cpu().numpy())
        ys.append(y.numpy())
        paths.extend(p)
    return np.concatenate(ys), np.concatenate(probs), paths



def save_atomic(obj: dict, path: Path, attempts: int = 20) -> None:
    """Write a checkpoint so that an interruption leaves the previous file or
    the new one, never half a file: the bytes go to a temporary name, are
    flushed to disk, and the name is switched in one step. On Windows another
    program (an antivirus scan of the file just written) can hold the target
    for a moment, so the switch is retried."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        torch.save(obj, fh)
        fh.flush()
        os.fsync(fh.fileno())
    for attempt in range(attempts):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.5)


def load_resume_state(last: Path, device, logger) -> dict | None:
    """The saved state of an interrupted run, or None when the file cannot be
    read (power cut while it was written). An unreadable file is set aside
    and the run starts again from the first epoch; with the same seeds that
    gives the result of an uninterrupted run."""
    try:
        return torch.load(last, map_location=device, weights_only=False)
    except Exception as e:                      # truncated or damaged file
        aside = last.with_name(last.stem + "_unreadable.pt")
        os.replace(last, aside)
        logger.warning(f"{last.name} could not be read ({type(e).__name__}: {str(e)[:120]}); "
                       f"it was renamed to {aside.name} and training starts again from epoch 0")
        return None


def train(cfg: Config, manifest: pd.DataFrame, root: Path, out_dir: Path,
          arch: str | None = None, train_seed: int | None = None,
          data_audit: dict | None = None, resume: bool = False,
          stop_after_epochs: int | None = None) -> dict:
    """Train one model. With ``resume`` the run continues from the last
    completed epoch saved in ``<arch>_last.pt`` (RNG states included), so a
    machine restart costs at most one epoch. ``stop_after_epochs`` ends this
    call after that many epochs of THIS call (used by the tests and by runs
    that must fit in a time slot); the next call with ``resume`` continues."""
    arch = arch or cfg.model.architecture
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = get_logger(f"train.{arch}", out_dir / "logs" / f"{arch}.log")
    # train_seed varies initialisation, dropout and batch order in the
    # multi-seed study; the partition (cfg.seed) is never changed by it.
    seed_used = cfg.seed if train_seed is None else int(train_seed)
    set_global_seed(seed_used)
    if data_audit is None:
        data_audit = manifest.attrs.get("audit")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = capture_environment()
    logger.info(f"device={device} | torch={env['torch']} | gpu={env['gpu']}")

    ds, loaders = make_loaders(cfg, manifest, root, logger, seed_used)

    # Audited BEFORE training: a partition that separates copies of one picture
    # must stop the run now, not after hours of computation.
    dup = near_duplicate_audit({"train": ds["train"].df, "val": ds["val"].df,
                                "test": ds["test"].df}, root)
    logger.info(f"near-duplicate audit ({dup['method']}): {dup['cross_partition_pairs']}")
    for pr in dup["pairs_listed"][:20]:
        logger.info(f"  near-duplicate d={pr['hamming']}: {pr['a']['split']}:{pr['a']['filepath']}"
                    f"  <->  {pr['b']['split']}:{pr['b']['filepath']}")
    duplicates_grouped = (data_audit or {}).get("same_picture_groups") is not None
    # Only pairs that meet the same-picture rule count: an identical hash
    # alone collides for different patients and must not stop the run.
    if duplicates_grouped and dup["same_picture_pairs"]:
        raise RuntimeError(
            f"{dup['same_picture_pairs']} pair(s) of the same picture sit in two "
            "partitions although same-picture groups were declared: the split "
            "ignored the groups")
    for k, v in ds.items():
        logger.info(f"  {k}: {v.class_balance()}")

    model = build_model(arch, cfg.model.pretrained, cfg.model.dropout,
                        cfg.model.head_hidden, cfg.model.in_channels,
                        weights_path=cfg.model.weights_path).to(device)
    weights_record = None
    if cfg.model.pretrained:
        if cfg.model.weights_path:
            weights_record = {"source": cfg.model.weights_path, "sha256": hashlib.sha256(
                Path(cfg.model.weights_path).read_bytes()).hexdigest()}
        else:
            weights_record = {"source": "torchvision DEFAULT weights (downloaded)"}
        logger.info(f"ImageNet weights: {weights_record}")
    logger.info(f"{arch}: {count_parameters(model)['total']:,} params "
                f"(pretrained={cfg.model.pretrained})")

    # pos_weight = N_neg / N_pos keeps the positive class from being ignored.
    yb = ds["train"].labels
    pos_w = None
    if cfg.train.use_class_weights and yb.sum() > 0:
        pos_w = torch.tensor([(len(yb) - yb.sum()) / yb.sum()], dtype=torch.float32, device=device)
        logger.info(f"pos_weight={pos_w.item():.3f}")
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    optimiser = torch.optim.Adam(model.parameters(), lr=cfg.train.lr,
                                 weight_decay=cfg.train.weight_decay)

    staged = cfg.model.pretrained and cfg.train.head_only_epochs > 0
    if staged:
        set_backbone_trainable(model, False)
        logger.info(f"Stage 1: head-only for {cfg.train.head_only_epochs} epochs")

    history, best_auc, best_epoch, patience = [], -np.inf, -1, 0
    ckpt = out_dir / f"{arch}_best.pt"
    last = out_dir / f"{arch}_last.pt"
    start_epoch, elapsed_before, resumed_at, stopped_early = 0, 0.0, [], False
    st = load_resume_state(last, device, logger) if (resume and last.exists()) else None
    if st is not None:
        if (st["arch"], st["split_seed"], st["train_seed"]) != (arch, cfg.seed, seed_used):
            raise RuntimeError(f"{last} belongs to another run: "
                               f"{(st['arch'], st['split_seed'], st['train_seed'])}")
        model.load_state_dict(st["model"])
        start_epoch = st["epoch"] + 1
        if staged and start_epoch >= cfg.train.head_only_epochs:
            set_backbone_trainable(model, True)
            optimiser = torch.optim.Adam(model.parameters(), lr=cfg.train.lr,
                                         weight_decay=cfg.train.weight_decay)
        optimiser.load_state_dict(st["optimiser"])
        history, best_auc, best_epoch, patience = (st["history"], st["best_auc"],
                                                   st["best_epoch"], st["patience"])
        elapsed_before, resumed_at = st["elapsed"], st["resumed_at"] + [start_epoch]
        stopped_early = st.get("stopped_early", False)
        torch.set_rng_state(st["rng_torch"]); np.random.set_state(st["rng_numpy"])
        random.setstate(st["rng_python"]); loaders["train"].generator.set_state(st["rng_loader"])
        logger.info(f"resumed after epoch {st['epoch']} (best={best_auc:.4f} @ {best_epoch})")
    t_start = time.perf_counter()
    epochs_this_call = 0

    for epoch in range(start_epoch, cfg.train.epochs):
        if stopped_early:
            break
        if stop_after_epochs is not None and epochs_this_call >= stop_after_epochs:
            break
        if staged and epoch == cfg.train.head_only_epochs:
            set_backbone_trainable(model, True)
            optimiser = torch.optim.Adam(model.parameters(), lr=cfg.train.lr,
                                         weight_decay=cfg.train.weight_decay)
            # Patience restarts with fine-tuning. Without this, a head-only
            # plateau (patience 8 < 10 head-only epochs) could stop the run
            # before the backbone was ever unfrozen.
            patience = 0
            logger.info("Stage 2: backbone unfrozen")
        in_stage1 = staged and epoch < cfg.train.head_only_epochs

        model.train()
        losses = []
        for x, y, _ in loaders["train"]:
            x, y = x.to(device), y.to(device)
            optimiser.zero_grad(set_to_none=True)
            loss = criterion(model(x).squeeze(1), y)
            loss.backward()
            optimiser.step()
            losses.append(loss.item())

        yv, pv, _ = predict(model, loaders["val"], device)
        val_auc = roc_auc_score(yv, pv) if len(np.unique(yv)) == 2 else float("nan")
        val_loss = float(nn.functional.binary_cross_entropy(
            torch.tensor(pv).clamp(1e-7, 1 - 1e-7), torch.tensor(yv)))
        rec = {"epoch": epoch, "train_loss": float(np.mean(losses)),
               "val_loss": val_loss, "val_auc": float(val_auc)}
        history.append(rec)
        logger.info(f"epoch {epoch:3d} | train_loss={rec['train_loss']:.4f} "
                    f"| val_loss={val_loss:.4f} | val_auc={val_auc:.4f}")

        epochs_this_call += 1
        if val_auc > best_auc:
            best_auc, best_epoch, patience = float(val_auc), epoch, 0
            save_atomic({"state_dict": model.state_dict(), "epoch": int(epoch),
                         "val_auc": float(val_auc), "arch": arch,
                         "config": cfg.to_dict(), "train_seed": seed_used}, ckpt)
        else:
            patience += 1
            if patience >= cfg.train.early_stopping_patience and not in_stage1:
                logger.info(f"early stopping at epoch {epoch} "
                            f"(best={best_auc:.4f} @ {best_epoch})")
                stopped_early = True
        # Everything needed to continue exactly here after a restart.
        save_atomic({"model": model.state_dict(), "optimiser": optimiser.state_dict(),
                     "epoch": int(epoch), "history": history, "best_auc": float(best_auc),
                     "best_epoch": int(best_epoch), "patience": int(patience),
                     "stopped_early": stopped_early,
                     "elapsed": elapsed_before + time.perf_counter() - t_start,
                     "resumed_at": resumed_at, "arch": arch, "split_seed": cfg.seed,
                     "train_seed": seed_used, "rng_torch": torch.get_rng_state(),
                     "rng_numpy": np.random.get_state(), "rng_python": random.getstate(),
                     "rng_loader": loaders["train"].generator.get_state()}, last)
        if stopped_early:
            break

    finished = stopped_early or (len(history) and history[-1]["epoch"] == cfg.train.epochs - 1)
    if not finished:
        logger.info(f"paused after epoch {history[-1]['epoch'] if history else -1}; "
                    "run again with resume to continue")
        return {"summary": None, "paused": True}
    train_time = elapsed_before + time.perf_counter() - t_start
    # weights_only=False: the file was written a few lines above by this
    # process. Since torch 2.6 the default (True) rejects any checkpoint that
    # holds a NumPy scalar, which is what roc_auc_score returns on some
    # scikit-learn versions; training then died after the last epoch.
    model.load_state_dict(torch.load(ckpt, map_location=device,
                                     weights_only=False)["state_dict"])

    # Predictions of the retained checkpoint on val and test, sorted by path so
    # every model's rows align for the paired DeLong and McNemar tests. These
    # files are what src/collect_predictions.py merges into predictions/all.csv.
    rows = []
    for split in ("val", "test"):
        y, p, paths = predict(model, loaders[split], device)
        rows.append(pd.DataFrame({"model": arch, "split": split, "path": paths,
                                  "y_true": y.astype(int), "y_prob": p}))
    pred_df = pd.concat(rows).sort_values(["split", "path"]).reset_index(drop=True)
    (out_dir / "predictions").mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(out_dir / "predictions" / f"{arch}.csv", index=False)

    summary = {
        "architecture": arch, "best_val_auc": float(best_auc), "best_epoch": best_epoch,
        "epochs_run": len(history), "train_seconds": round(train_time, 2),
        "history": history, "environment": env, "config": cfg.to_dict(),
        "checkpoint": str(ckpt), "split_sizes": {k: len(v) for k, v in ds.items()},
        "class_balance": {k: v.class_balance() for k, v in ds.items()},
        "near_duplicate_audit": dup,
        "data_audit": data_audit,
        "split_seed": cfg.seed, "train_seed": seed_used,
        "split_level": describe_split(cfg, manifest, data_audit),
        "pretrained_weights": weights_record,
        "resumed_at_epochs": resumed_at,
    }
    save_json(summary, out_dir / "metrics" / f"{arch}_training.json")
    return {"summary": summary, "model": model, "loaders": loaders, "datasets": ds,
            "device": device}


def main() -> None:
    ap = argparse.ArgumentParser(description="Train a fracture classifier")
    ap.add_argument("--config", required=True)
    ap.add_argument("--arch", default=None)
    ap.add_argument("--manifest", default=None, help="CSV manifest; else built from data root")
    ap.add_argument("--seed", type=int, default=None,
                    help="training seed (initialisation, batch order); the split keeps the config seed")
    ap.add_argument("--resume", action="store_true",
                    help="continue from <arch>_last.pt if it exists")
    ap.add_argument("--output-suffix", default=None,
                    help="appended to output_dir, e.g. seed43 -> <output_dir>_seed43")
    args = ap.parse_args()

    cfg = load_config(args.config)
    root = Path(cfg.data.root)
    if args.manifest:
        manifest = pd.read_csv(args.manifest)
    else:
        from src.dataset import load_fracatlas_manifest
        manifest = load_fracatlas_manifest(root)
    out_dir = Path(cfg.output_dir + (f"_{args.output_suffix}" if args.output_suffix else ""))
    train(cfg, manifest, root, out_dir, args.arch, train_seed=args.seed,
          data_audit=manifest.attrs.get("audit"), resume=args.resume)


if __name__ == "__main__":
    main()
