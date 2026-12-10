"""Grad-CAM: example cases for the figures, and localisation against boxes.

Two outputs, both from one frozen checkpoint and one prediction file:

1. Example cases. The four cases chosen by the fixed rule of
   src.explainability.select_representative_cases (most confident true
   positive and true negative, worst false positive and false negative), plus
   ``--n-random`` cases per category drawn with a fixed seed, so the reader is
   not shown extreme cases only. Each case is exported as a display image
   (original aspect ratio) and the raw Grad-CAM map; figures are composed
   later from these files.

2. Localisation ("pointing game"). For every fractured image that has at
   least one annotated fracture box, the Grad-CAM map is compared with the
   union of the boxes: does the maximum of the map fall inside a box (hit),
   and which share of the map's mass lies inside (energy). The share of the
   image covered by the boxes is stored as well: it is the hit rate expected
   from a map that points at random.

Boxes are read from YOLO text files (class, x centre, y centre, width, height,
all relative to the image), so they apply to the square model input directly.

Usage
-----
    python scripts/gradcam_analysis.py --config cfg.yaml --checkpoint best.pt \
        --predictions predictions/all.csv --model efficientnet_b0 --split test \
        --threshold-from metrics/efficientnet_b0_eval.json --out gradcam --tag internal \
        --labels-dir data/FracAtlas/Annotations/YOLO --label-class 0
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
from src.config import load_config  # noqa: E402
from src.dataset import load_radiograph  # noqa: E402
from src.explainability import GradCAM, select_representative_cases  # noqa: E402
from src.models import build_model, get_target_layer  # noqa: E402
from src.preprocessing import build_transforms  # noqa: E402

KINDS = ("true_positive", "true_negative", "false_positive", "false_negative")


def read_boxes(label_file: Path, label_class: int) -> list[tuple[float, float, float, float]]:
    """Boxes of one class as (x centre, y centre, width, height), relative."""
    if not label_file.exists():
        return []
    boxes = []
    for line in label_file.read_text().splitlines():
        tok = line.split()
        if len(tok) < 5:
            continue
        try:
            cls = int(float(tok[0]))
            xc, yc, w, h = (float(t) for t in tok[1:5])
        except ValueError:
            continue
        if cls == label_class and w > 0 and h > 0:
            boxes.append((xc, yc, w, h))
    return boxes


def boxes_to_mask(boxes: list[tuple[float, float, float, float]], size: int) -> np.ndarray:
    """Union of the boxes on a size x size grid; every box covers at least one pixel."""
    mask = np.zeros((size, size), dtype=bool)
    for xc, yc, w, h in boxes:
        x0 = int(np.clip(np.floor((xc - w / 2) * size), 0, size - 1))
        y0 = int(np.clip(np.floor((yc - h / 2) * size), 0, size - 1))
        x1 = int(np.clip(np.ceil((xc + w / 2) * size), x0 + 1, size))
        y1 = int(np.clip(np.ceil((yc + h / 2) * size), y0 + 1, size))
        mask[y0:y1, x0:x1] = True
    return mask


def localisation_scores(cam: np.ndarray, mask: np.ndarray) -> dict:
    """Pointing-game hit, distance of the maximum to the boxes, and energy share.

    ``distance_px`` is measured on the model input grid from the maximum of
    the map to the nearest box pixel (0 inside a box), so a hit with any
    tolerance can be derived later: the original pointing game allows 15
    pixels.
    """
    from scipy.ndimage import distance_transform_edt

    total = float(cam.sum())
    if total <= 0:
        return {"hit": 0, "distance_px": float("nan"), "energy_in_box": float("nan"),
                "max_x": -1, "max_y": -1, "cam_empty": 1}
    iy, ix = np.unravel_index(int(np.argmax(cam)), cam.shape)
    dist = float(distance_transform_edt(~mask)[iy, ix]) if mask.any() else float("nan")
    return {"hit": int(mask[iy, ix]), "distance_px": dist,
            "energy_in_box": float(cam[mask].sum() / total),
            "max_x": int(ix), "max_y": int(iy), "cam_empty": 0}


def pick_cases(y: np.ndarray, p: np.ndarray, thr: float, n_random: int, seed: int = 42) -> list[dict]:
    pred = (p >= thr).astype(int)
    rule = select_representative_cases(y, p, thr)
    masks = {"true_positive": (y == 1) & (pred == 1), "true_negative": (y == 0) & (pred == 0),
             "false_positive": (y == 0) & (pred == 1), "false_negative": (y == 1) & (pred == 0)}
    rng = np.random.default_rng(seed)
    cases = []
    for kind in KINDS:
        if rule[kind] is not None:
            cases.append({"kind": kind, "selection": "rule", "index": int(rule[kind])})
        pool = [int(i) for i in np.flatnonzero(masks[kind]) if i != rule[kind]]
        if pool and n_random > 0:
            for i in sorted(rng.choice(pool, size=min(n_random, len(pool)), replace=False)):
                cases.append({"kind": kind, "selection": "random", "index": int(i)})
    return cases


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--model", default=None, help="value of the 'model' column to keep, if present")
    ap.add_argument("--split", default=None, help="value of the 'split' column to keep, if present")
    ap.add_argument("--threshold-from", required=True, help="*_eval.json holding test_metrics.threshold")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--labels-dir", default=None)
    ap.add_argument("--label-class", type=int, default=0)
    ap.add_argument("--orig-root", default=None, help="originals for display, searched by file stem")
    ap.add_argument("--n-random", type=int, default=3)
    ap.add_argument("--display-size", type=int, default=512)
    ap.add_argument("--max-localisation", type=int, default=0, help="0 = every eligible image")
    ap.add_argument("--no-cases", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.predictions)
    if args.model and "model" in df.columns:
        df = df[df.model == args.model]
    if args.split and "split" in df.columns:
        df = df[df.split == args.split]
    df = df.sort_values("path").reset_index(drop=True)
    y, p = df.y_true.to_numpy().astype(int), df.y_prob.to_numpy(dtype=float)
    thr = float(json.loads(Path(args.threshold_from).read_text())["test_metrics"]["threshold"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    arch = ck.get("arch", cfg.model.architecture)
    model = build_model(arch, pretrained=False, dropout=cfg.model.dropout,
                        head_hidden=cfg.model.head_hidden, in_channels=cfg.model.in_channels)
    model.load_state_dict(ck["state_dict"])
    model.to(device)
    size = cfg.data.image_size
    tf = build_transforms(size, False, "imagenet" if cfg.model.pretrained else "zscore")
    labels_dir = Path(args.labels_dir) if args.labels_dir else None
    # Label files by stem, sub-folders included (some copies split them into
    # train, valid and test folders).
    label_index = {q.stem: q for q in sorted(labels_dir.rglob("*.txt"))} if labels_dir else {}

    def label_file(stem: str) -> Path:
        return label_index.get(stem, labels_dir / f"{stem}.txt")

    originals: dict[str, Path] = {}
    if args.orig_root:
        for q in Path(args.orig_root).rglob("*"):
            if q.suffix.lower() in (".png", ".jpg", ".jpeg"):
                originals.setdefault(q.stem, q)

    with GradCAM(model, get_target_layer(model, arch)) as gc:
        def cam_of(path: str) -> tuple[np.ndarray, float]:
            return gc(tf(load_radiograph(path)).unsqueeze(0).to(device))

        # ---- 1. example cases ---------------------------------------------
        if not args.no_cases:
            cases = pick_cases(y, p, thr, args.n_random)
            counter: dict[str, int] = {}
            for c in cases:
                row = df.iloc[c["index"]]
                stem = Path(row["path"]).stem
                cam, prob = cam_of(row["path"])
                k = counter.get(c["kind"], 0)
                counter[c["kind"]] = k + 1
                base = f"{args.tag}_{arch}_{c['kind']}_{k}"
                disp = load_radiograph(originals.get(stem, row["path"])).convert("L")
                disp.thumbnail((args.display_size, args.display_size))
                disp.save(out / f"{base}.png")
                np.save(out / f"{base}_cam.npy", cam.astype(np.float16))
                c.update(file=f"{base}.png", cam=f"{base}_cam.npy", stem=stem, truth=int(row["y_true"]),
                         probability_stored=float(row["y_prob"]), probability_recomputed=prob,
                         threshold=thr,
                         boxes=(read_boxes(label_file(stem), args.label_class)
                                if labels_dir else None))
            (out / f"{args.tag}_{arch}_cases.json").write_text(json.dumps(cases, indent=1))
            print(f"{args.tag} {arch}: {len(cases)} example cases exported")

        # ---- 2. localisation against boxes --------------------------------
        if labels_dir is not None:
            rows, no_box = [], 0
            pos = np.flatnonzero(y == 1)
            if args.max_localisation and len(pos) > args.max_localisation:
                pos = np.sort(np.random.default_rng(42).choice(pos, args.max_localisation, replace=False))
            for i in pos:
                path = df.iloc[i]["path"]
                stem = Path(path).stem
                boxes = read_boxes(label_file(stem), args.label_class)
                if not boxes:
                    no_box += 1
                    continue
                cam, prob = cam_of(path)
                mask = boxes_to_mask(boxes, cam.shape[0])
                rows.append({"stem": stem, "y_prob": float(p[i]), "predicted_positive": int(p[i] >= thr),
                             "n_boxes": len(boxes), "box_area": float(mask.mean()),
                             **localisation_scores(cam, mask)})
            loc = pd.DataFrame(rows)
            loc.to_csv(out / f"{args.tag}_{arch}_localisation.csv", index=False)
            summary = {"cohort": args.tag, "architecture": arch, "label_class": args.label_class,
                       "fractured_images": int(len(pos)), "without_a_box": int(no_box),
                       "scored": int(len(loc))}
            if len(loc):
                tol = 15.0 * cam.shape[0] / 224.0
                summary.update(hit_rate=float(loc.hit.mean()),
                               hit_rate_within_15px_of_224=float((loc.distance_px <= tol).mean()),
                               median_distance_px=float(loc.distance_px.median()),
                               map_size=int(cam.shape[0]),
                               mean_energy_in_box=float(loc.energy_in_box.mean()),
                               mean_box_area=float(loc.box_area.mean()),
                               empty_maps=int(loc.cam_empty.sum()))
            (out / f"{args.tag}_{arch}_localisation_summary.json").write_text(json.dumps(summary, indent=1))
            print(f"{args.tag} {arch}: localisation on {len(loc)} images, {no_box} without a box"
                  + (f", hit rate {summary['hit_rate']:.3f} (boxes cover {summary['mean_box_area']:.3f} "
                     f"of the image)" if len(loc) else ""))


if __name__ == "__main__":
    main()
