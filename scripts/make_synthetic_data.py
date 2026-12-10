"""
Build a tiny SYNTHETIC stand-in for FracAtlas and GRAZPEDWRI-DX.

Purpose: an end-to-end smoke test of scripts/run_all.sh on a machine without
the real datasets (or without network access). It reproduces the two layouts
and the two properties that broke the original pipeline:

* FracAtlas layout: images/Fractured/*.jpg, images/Non_fractured/*.jpg, 8-bit,
  ~18% positive, no patient identifier, plus dataset.csv (column `fractured`).
  It also reproduces the defects of the public release that the loader must
  survive: non-fractured files that sit in BOTH class folders, and files
  whose JPEG stream is truncated (they open, then fail to decode).
* GRAZPEDWRI-DX layout: images/<patient>_<study>_<n>_<proj>.png in 16-BIT,
  ~67% positive, several images per patient, dataset.csv with a
  fracture_visible column (1 or empty).

A "bone" is a bright bar; a "fracture" is a dark oblique gap across it.
NOTHING produced from these images may ever be reported as a result.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def radiograph(rng, fractured: bool, size: int = 96, return_box: bool = False):
    """A synthetic image; with ``return_box`` also the fracture box
    (x centre, y centre, width, height, relative), or None."""
    img = rng.normal(0.15, 0.03, (size, size))
    w = rng.integers(14, 22)
    c = size // 2 + rng.integers(-8, 8)
    img[:, c - w // 2:c + w // 2] += rng.uniform(0.5, 0.65)  # bone shaft
    box = None
    if fractured:
        y0 = rng.integers(25, size - 25)
        slope = rng.uniform(-0.4, 0.4)
        ys = []
        for x in range(c - w // 2, c + w // 2):
            y = int(y0 + slope * (x - c))
            ys.append(y)
            img[max(0, y - 1):y + 2, x] -= 0.45                # cortical break
        box = (float(c) / size, (min(ys) + max(ys) + 1) / 2 / size,
               float(w) / size, (max(ys) - min(ys) + 3) / size)
    out = np.clip(img + rng.normal(0, 0.02, img.shape), 0, 1)
    return (out, box) if return_box else out


def yolo_line(cls: int, box) -> str:
    return f"{cls} " + " ".join(f"{v:.6f}" for v in box) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/_synthetic")
    ap.add_argument("--n-internal", type=int, default=240)
    ap.add_argument("--n-patients-external", type=int, default=50)
    ap.add_argument("--n-in-both-folders", type=int, default=2)
    ap.add_argument("--n-truncated", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kaggle-layout", action="store_true",
                    help="external cohort as on Kaggle: images_part1..4/, folder_structure/yolov5/"
                         "labels + meta.yaml, and the 17-column dataset.csv")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)

    fa = out / "FracAtlas" / "images"
    for sub in ("Fractured", "Non_fractured"):
        (fa / sub).mkdir(parents=True, exist_ok=True)
    meta = []
    yolo = out / "FracAtlas" / "Annotations" / "YOLO"
    yolo.mkdir(parents=True, exist_ok=True)
    for i in range(a.n_internal):
        f = rng.random() < 0.18
        img, box = radiograph(rng, f, return_box=True)
        arr = (img * 255).astype(np.uint8)
        Image.fromarray(arr).save(
            fa / ("Fractured" if f else "Non_fractured") / f"IMG{i:07d}.jpg", quality=95)
        (yolo / f"IMG{i:07d}.txt").write_text(yolo_line(0, box) if box else "")
        meta.append({"image_id": f"IMG{i:07d}.jpg", "hand": 1, "leg": 0, "hip": 0,
                     "shoulder": 0, "mixed": 0, "fractured": int(f)})
    pd.DataFrame(meta).to_csv(out / "FracAtlas" / "dataset.csv", index=False)
    neg = [m["image_id"] for m in meta if not m["fractured"]]
    # Release defect 1: two non-fractured images also sit in Fractured/.
    for name in neg[:a.n_in_both_folders]:
        (fa / "Fractured" / name).write_bytes((fa / "Non_fractured" / name).read_bytes())
    # Release defect 2: truncated JPEG streams (all in the non-fractured class).
    for name in neg[a.n_in_both_folders:a.n_in_both_folders + a.n_truncated]:
        raw = (fa / "Non_fractured" / name).read_bytes()
        (fa / "Non_fractured" / name).write_bytes(raw[: int(len(raw) * 0.6)])

    groot = out / "GRAZPEDWRI-DX"
    gd = groot / "images"
    if a.kaggle_layout:
        parts = [groot / f"images_part{k}" for k in (1, 2, 3, 4)]
        labels = groot / "folder_structure" / "yolov5" / "labels"
        for d in (*parts, labels):
            d.mkdir(parents=True, exist_ok=True)
        (groot / "folder_structure" / "yolov5" / "meta.yaml").write_text(
            "names:\n- boneanomaly\n- bonelesion\n- foreignbody\n- fracture\n- metal\n"
            "- periostealreaction\n- pronatorsign\n- softtissue\n- text\nnc: 9\n")
    else:
        gd.mkdir(parents=True, exist_ok=True)
    rows = []
    for pid in range(a.n_patients_external):
        f = rng.random() < 0.67                      # patient-level fracture
        for n, proj in enumerate(("AP", "LAT", "AP")[: rng.integers(2, 4)]):
            stem = f"{pid:04d}_{1000 + pid}_{n:02d}_WRI-R1_{proj}"
            img, box = radiograph(rng, f, return_box=True)
            arr = (img * 65535).astype(np.uint16)                   # 16-bit
            row = {"filestem": stem, "fracture_visible": 1 if f else np.nan}
            if a.kaggle_layout:
                Image.fromarray(arr).save(parts[len(rows) % 4] / f"{stem}.png")
                text = yolo_line(8, (0.1, 0.1, 0.1, 0.05))          # a "text" box on every image
                (labels / f"{stem}.txt").write_text(text + (yolo_line(3, box) if box else ""))
                row = {"filestem": stem, "patient_id": pid + 1, "study_number": 1,
                       "timehash": 1000 + pid, "gender": "MF"[pid % 2], "age": 4 + (pid % 13) + 0.5,
                       "laterality": "LR"[pid % 2], "projection": 1 + (n % 2),
                       "initial_exam": 1 if n == 0 else np.nan, "ao_classification": "23r-M/2.1" if f else np.nan,
                       "cast": 1 if pid % 5 == 0 else np.nan, "diagnosis_uncertain": np.nan,
                       "osteopenia": 1 if pid % 11 == 0 else np.nan,
                       "fracture_visible": 1 if f else np.nan, "metal": 1 if pid % 17 == 0 else np.nan,
                       "pixel_spacing": 0.144, "device_manufacturer": "Siemens"}
            else:
                Image.fromarray(arr).save(gd / f"{stem}.png")
            rows.append(row)
    pd.DataFrame(rows).to_csv(groot / "dataset.csv", index=False)
    print(f"synthetic data written to {out} "
          f"({a.n_internal} internal incl. {a.n_truncated} truncated and "
          f"{a.n_in_both_folders} duplicated across class folders; "
          f"{len(rows)} external images)")


if __name__ == "__main__":
    main()
