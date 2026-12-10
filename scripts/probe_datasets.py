"""Look at the two data sets before a long run and say what was found.

A run of several days must not discover on its second day that the external
cohort is laid out differently from what the code expects. This script reads
the copies that are on this computer, with the functions the run itself uses:

* FracAtlas: is it the copy that was audited (file by file)?
* GRAZPEDWRI-DX: PNG files and how duplicates were resolved, the columns of
  dataset.csv, labels and patients among the files that exist, the YOLO
  fracture boxes and their class id;
* a spread sample of the external images is decoded and cached by
  scripts/cache_external.py and compared, tensor by tensor, with the originals;
* the external manifest is built from that sample cache.

    python scripts/probe_datasets.py --frac-root data/FracAtlas \
        --ext-root data/GRAZPEDWRI-DX --scratch check/probe --out check/data_probe.json

Exit status 0: the run can read both data sets. 1: it cannot (see "problems").
Differences from the published descriptions are listed under "notes"; they do
not stop a run, they are reported in the paper.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
import cache_external  # noqa: E402
import fracatlas_fingerprint  # noqa: E402
import gradcam_analysis  # noqa: E402
from run_journal import discover_yolo_labels  # noqa: E402
from src.dataset import (grazpedwri_columns, load_grazpedwri_manifest, read_metadata_table,  # noqa: E402
                         sniff_table)

# Data descriptors: Abedeen et al. 2023 (FracAtlas), Nagy et al. 2022 (GRAZPEDWRI-DX).
PUBLISHED = {"fracatlas_images": 4083, "fracatlas_fractured": 717,
             "graz_images": 20327, "graz_fractured": 13550, "graz_patients": 6091}


def layout(root: Path, max_depth: int = 4, max_dirs: int = 80) -> list[dict]:
    """The folders below ``root`` with what they hold, by file extension, and
    three example names each. Enough to see how a copy is laid out without
    having it."""
    root = Path(root)
    rows: list[dict] = []
    for d in [root, *sorted(p for p in root.rglob("*") if p.is_dir())]:
        depth = len(d.relative_to(root).parts)
        if depth > max_depth:
            continue
        files = sorted(f for f in d.iterdir() if f.is_file())
        by_ext: dict[str, int] = {}
        for f in files:
            by_ext[f.suffix.lower() or "(none)"] = by_ext.get(f.suffix.lower() or "(none)", 0) + 1
        rows.append({"folder": d.relative_to(root).as_posix() or ".", "files": len(files),
                     "by_extension": by_ext, "examples": [f.name for f in files[:3]]})
        if len(rows) >= max_dirs:
            rows.append({"folder": "...", "note": f"more than {max_dirs} folders, list cut"})
            break
    return rows


def small_text_files(root: Path, names=("meta.yaml", "data.yaml", "meta.json"), limit: int = 3000) -> dict:
    out = {}
    for f in sorted(Path(root).rglob("*")):
        if f.is_file() and f.name.lower() in names and f.stat().st_size < 200_000:
            out[f.relative_to(root).as_posix()] = f.read_text(encoding="utf-8", errors="replace")[:limit]
    return out


def probe_fracatlas(root: Path, problems: list[str], notes: list[str]) -> dict:
    out: dict = {"root": str(root)}
    n_f = sum(1 for p in (root / "images" / "Fractured").glob("*") if p.is_file())
    n_nf = sum(1 for p in (root / "images" / "Non_fractured").glob("*") if p.is_file())
    out.update(files_fractured_folder=n_f, files_non_fractured_folder=n_nf)
    if n_f == 0 or n_nf == 0:
        problems.append(f"FracAtlas: no images in {root / 'images'}")
        return out
    csv = root / "dataset.csv"
    if not csv.exists():
        problems.append(f"FracAtlas: {csv} is missing")
        return out
    meta = pd.read_csv(csv)
    out.update(csv_rows=int(len(meta)), csv_columns=list(meta.columns),
               csv_fractured=int(meta["fractured"].sum()) if "fractured" in meta.columns else None)
    yolo = root / "Annotations" / "YOLO"
    out["yolo_label_files"] = sum(1 for _ in yolo.glob("*.txt")) if yolo.is_dir() else 0
    if not out["yolo_label_files"]:
        notes.append("FracAtlas: no Annotations/YOLO folder, so the internal Grad-CAM localisation cannot run")
    ref = json.loads((REPO / "data" / "fracatlas_reference_fingerprint.json").read_text(encoding="utf-8"))
    out["copy_check"] = fracatlas_fingerprint.compare(ref, fracatlas_fingerprint.fingerprint(root))
    if not out["copy_check"]["same_copy"]:
        c = out["copy_check"]
        notes.append(f"FracAtlas: this copy is not identical to the audited one ({c['identical']} of "
                     f"{c['reference_files']} files identical, {c['different_content']} differ, "
                     f"{c['missing_here']} missing, {c['extra_here']} extra)")
    return out


def probe_grazpedwri(root: Path, scratch: Path, sample: int, problems: list[str], notes: list[str]) -> dict:
    out: dict = {"root": str(root), "layout": layout(root), "small_files": small_text_files(root)}
    try:
        found, report = cache_external.find_images_with_report(root)
    except RuntimeError as e:
        problems.append(f"GRAZPEDWRI-DX: {e}")
        return out
    out.update(png_stems=len(found), **report,
               png_folders=dict(sorted(pd.Series([p.parent.name for p in found.values()]).value_counts().items())))
    csv = next((c for c in (root / "dataset.csv", *sorted(root.rglob("dataset.csv"))) if c.exists()), None)
    if csv is None:
        problems.append(f"GRAZPEDWRI-DX: no dataset.csv below {root}")
        return out
    out.update(csv=str(csv), csv_written_as=sniff_table(csv))
    try:
        meta = read_metadata_table(csv)
    except Exception as e:
        problems.append(f"GRAZPEDWRI-DX: dataset.csv could not be read: {e!r}"[:300])
        return out
    idcol, fcol = grazpedwri_columns(meta.columns)
    out.update(csv_rows=int(len(meta)), csv_columns=list(meta.columns),
               csv_id_column=idcol, csv_fracture_column=fcol,
               csv_first_rows=meta.head(3).astype(str).to_dict("records"))
    if not idcol or not fcol:
        problems.append("GRAZPEDWRI-DX: dataset.csv has no file-name column or no fracture_visible column; "
                        f"its columns are {list(meta.columns)}")
        return out
    # How the columns of the planned subgroups are coded in this copy (the
    # analysis of the returned results depends on these codes).
    lower = {str(c).lower(): c for c in meta.columns}
    coded: dict = {}
    for col in ("gender", "projection", "cast", "metal", "osteopenia", "initial_exam", "diagnosis_uncertain",
                "laterality", "device_manufacturer"):
        if col in lower:
            vc = meta[lower[col]].value_counts(dropna=False).head(12)
            coded[col] = {str(k): int(v) for k, v in vc.items()}
    if "age" in lower:
        age = pd.to_numeric(meta[lower["age"]], errors="coerce")
        coded["age"] = {"min": float(age.min()), "median": float(age.median()), "max": float(age.max()),
                        "not_a_number": int(age.isna().sum())}
    if "patient_id" in lower:
        coded["patient_id_unique"] = int(meta[lower["patient_id"]].nunique())
    out["csv_coding"] = coded
    meta[idcol] = meta[idcol].astype(str).str.replace(r"\.(png|jpg)$", "", regex=True)
    have = meta[meta[idcol].isin(set(found))].drop_duplicates(idcol)
    out.update(csv_rows_with_png=int(len(have)), csv_rows_without_png=int((~meta[idcol].isin(set(found))).sum()),
               png_not_in_csv=int(len(set(found) - set(meta[idcol]))),
               fracture_column_values={str(k): int(v) for k, v in
                                       meta[fcol].value_counts(dropna=False).sort_index().items()},
               images_with_label=int(len(have)), fractured=int(have[fcol].fillna(0).astype(int).sum()),
               patients=int(have[idcol].str.split("_").str[0].nunique()))
    if len(have) == 0:
        problems.append("GRAZPEDWRI-DX: no PNG file matches a row of dataset.csv")
        return out
    for key, got in (("graz_images", out["images_with_label"]), ("graz_fractured", out["fractured"]),
                     ("graz_patients", out["patients"])):
        if got != PUBLISHED[key]:
            notes.append(f"GRAZPEDWRI-DX: {key.split('_')[1]} here {got:,}, published {PUBLISHED[key]:,}")
    for col in ("gender", "age", "projection", "cast", "metal", "osteopenia", "initial_exam"):
        if col not in lower:
            notes.append(f"GRAZPEDWRI-DX: dataset.csv has no column '{col}' (a planned subgroup cannot be formed)")

    boxes = discover_yolo_labels(root)
    out["yolo"] = boxes
    if boxes is None:
        notes.append("GRAZPEDWRI-DX: no YOLO label folder found, so the external Grad-CAM localisation cannot run")
    else:
        index = {p.stem: p for p in sorted(Path(boxes["labels_dir"]).rglob("*.txt"))}
        labelled = set(index)
        out["yolo"]["label_files_matching_a_png"] = len(labelled & set(found))
        positives = set(have.loc[have[fcol].fillna(0).astype(int) == 1, idcol])
        negatives = set(have[idcol]) - positives
        # A spread sample of the fractured images: do they carry a box of the fracture class?
        pool = sorted(positives & labelled)
        take = [pool[i] for i in np.linspace(0, len(pool) - 1, min(400, len(pool))).round().astype(int)] if pool else []
        with_box = sum(bool(gradcam_analysis.read_boxes(index[st], boxes["class_id"])) for st in take)
        checked = len(take)
        # And the reverse: images without a visible fracture should carry none.
        pool_n = sorted(negatives & labelled)
        take_n = ([pool_n[i] for i in np.linspace(0, len(pool_n) - 1, min(400, len(pool_n))).round().astype(int)]
                  if pool_n else [])
        out["yolo"]["non_fractured_images_checked"] = len(take_n)
        out["yolo"]["non_fractured_with_a_fracture_box"] = sum(
            bool(gradcam_analysis.read_boxes(index[st], boxes["class_id"])) for st in take_n)
        if take_n and out["yolo"]["non_fractured_with_a_fracture_box"] > 0.1 * len(take_n):
            notes.append(f"GRAZPEDWRI-DX: {out['yolo']['non_fractured_with_a_fracture_box']} of {len(take_n)} "
                         f"images without a visible fracture carry a box of class {boxes['class_id']}; "
                         "the class id may be wrong")
        classes: dict[str, int] = {}
        for st in take + take_n:
            for line in index[st].read_text(encoding="utf-8", errors="replace").splitlines():
                tok = line.split()
                if tok:
                    classes[tok[0]] = classes.get(tok[0], 0) + 1
        out["yolo"]["class_ids_seen_in_sample"] = dict(sorted(classes.items()))
        out["yolo"]["fractured_images_checked"] = checked
        out["yolo"]["of_these_with_a_fracture_box"] = with_box
        if checked and with_box < 0.9 * checked:
            notes.append(f"GRAZPEDWRI-DX: only {with_box} of {checked} fractured images checked have a box of "
                         f"class {boxes['class_id']}; the class id may be wrong ({boxes['class_id_source']})")

    # A spread sample through the real cache script, then the real manifest loader.
    cache = scratch / "external_sample_cache"
    shutil.rmtree(cache, ignore_errors=True)
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "cache_external.py"), "--src-root", str(root),
                        "--out", str(cache), "--image-size", "224", "--workers", "2",
                        "--limit", str(sample), "--verify", str(sample)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=REPO)
    out["sample_cache_exit_status"] = r.returncode
    out["sample_cache_last_lines"] = (r.stdout + r.stderr).strip().splitlines()[-4:]
    rec_file = cache / "CACHE_RECORD.json"
    if r.returncode != 0 or not rec_file.exists():
        problems.append("GRAZPEDWRI-DX: the sample of images could not be decoded and cached: "
                        + " | ".join(out["sample_cache_last_lines"])[-300:])
        return out
    rec = json.loads(rec_file.read_text(encoding="utf-8"))
    out["sample"] = {k: rec.get(k) for k in ("cached", "failed", "source_modes", "source_width", "source_height",
                                             "verification", "pillow", "torchvision")}
    if rec["cached"] == 0 or not rec["verification"]["identical"]:
        problems.append("GRAZPEDWRI-DX: cached sample images do not reproduce the tensors of the originals")
    if rec["failed"]:
        notes.append(f"GRAZPEDWRI-DX: {len(rec['failed'])} of {sample} sampled files could not be decoded, "
                     f"e.g. {rec['failed'][0]}")
    try:
        m = load_grazpedwri_manifest(cache)
        out["sample_manifest"] = {"images": int(len(m)), "fractured": int(m.label.sum()),
                                  "patients": int(m.patient_id.nunique())}
    except Exception as e:
        problems.append(f"GRAZPEDWRI-DX: the manifest could not be built from the sample cache: {e!r}"[:300])
    shutil.rmtree(cache, ignore_errors=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frac-root", required=True)
    ap.add_argument("--ext-root", required=True)
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sample", type=int, default=200)
    a = ap.parse_args()
    problems: list[str] = []
    notes: list[str] = []
    scratch = Path(a.scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    result = {"published": PUBLISHED,
              "fracatlas": probe_fracatlas(Path(a.frac_root), problems, notes),
              "grazpedwri": probe_grazpedwri(Path(a.ext_root), scratch, a.sample, problems, notes),
              "problems": problems, "notes": notes, "can_run": not problems}
    Path(a.out).write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    f, g = result["fracatlas"], result["grazpedwri"]
    print(f"FracAtlas: {f.get('files_fractured_folder')} + {f.get('files_non_fractured_folder')} image files, "
          f"same copy as audited: {(f.get('copy_check') or {}).get('same_copy')}")
    print(f"GRAZPEDWRI-DX: {g.get('images_with_label')} images with a label, {g.get('fractured')} fractured, "
          f"{g.get('patients')} patients; boxes: {(g.get('yolo') or {}).get('label_files')} files, "
          f"class {(g.get('yolo') or {}).get('class_id')}; sample {(g.get('sample') or {}).get('cached')} cached, "
          f"identical to originals: {((g.get('sample') or {}).get('verification') or {}).get('identical')}")
    for n in notes:
        print("note: " + n)
    for p in problems:
        print("PROBLEM: " + p)
    raise SystemExit(0 if not problems else 1)


if __name__ == "__main__":
    main()
