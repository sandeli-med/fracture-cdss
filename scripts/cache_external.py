"""Decode an external cohort once and store the model input images.

The external cohort holds 20,327 large 16-bit PNG files. Decoding them again
for every model and every training seed would take most of the session, so
the deterministic part of the evaluation transform is applied once:

    load_radiograph (16-bit to 8-bit, as in src/dataset.py)
    -> torchvision Resize((S, S)), the first step of build_transforms(train=False)
    -> saved as an 8-bit greyscale PNG (lossless)

Reading a cached file through the unchanged loader gives the same tensor as
reading the original: an 8-bit greyscale PNG becomes the same RGB image, and
Resize to the size the image already has copies it. The equality is tested in
tests/test_external_cache.py and re-checked here on a sample (--verify).

Usage
-----
    python scripts/cache_external.py --src-root data/GRAZPEDWRI-DX \
        --out cache/GRAZPEDWRI-DX_224 --image-size 224 --workers 4
Writes <out>/images/<stem>.png, <out>/dataset.csv (copied) and
<out>/CACHE_RECORD.json. Undecodable files are listed, not cached: the
external test then reports them as missing instead of scoring a blank image.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dataset import load_radiograph  # noqa: E402

_SIZE = 224


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_images_with_report(src_root: Path) -> tuple[dict[str, Path], dict]:
    """Every PNG below the root, by stem, and what was done about stems found
    more than once. Some redistributions hold the pictures twice (the release
    folders ``images_part1..4`` and a second tree prepared for a detector).

    * copies with identical bytes: one of them is used;
    * copies that differ, exactly one of them in a release folder
      ``images_part<N>``: that one is used;
    * anything else is an error, because there is no rule to choose by.
    """
    groups: dict[str, list[Path]] = defaultdict(list)
    for p in sorted(src_root.rglob("*.png")):
        groups[p.stem].append(p)
    found: dict[str, Path] = {}
    identical = official = 0
    for stem, paths in groups.items():
        if len({p.resolve() for p in paths}) == 1:
            found[stem] = paths[0]
            continue
        in_release = [p for p in paths if p.parent.name.lower().startswith("images_part")]
        if len({p.stat().st_size for p in paths}) == 1 and len({_sha256(p) for p in paths}) == 1:
            identical += 1
            found[stem] = in_release[0] if in_release else paths[0]
        elif len(in_release) == 1:
            official += 1
            found[stem] = in_release[0]
        else:
            raise RuntimeError(f"two different files share the stem {stem}: {paths[0]} and {paths[1]}")
    return found, {"png_files_on_disk": sum(len(v) for v in groups.values()),
                   "stems_with_identical_copies": identical,
                   "stems_with_differing_copies_release_folder_used": official}


def find_images(src_root: Path) -> dict[str, Path]:
    """Every PNG below the root, by stem (see find_images_with_report)."""
    return find_images_with_report(src_root)[0]


def replace_when_free(tmp: str, dst: str, attempts: int = 20) -> None:
    """Switch a finished file to its final name. On Windows another program can
    hold the target for a moment (antivirus scan), so the switch is retried."""
    for attempt in range(attempts):
        try:
            os.replace(tmp, dst)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.5)


def resize_like_pipeline(img: Image.Image, size: int) -> Image.Image:
    from torchvision import transforms
    return transforms.Resize((size, size))(img)


def _one(job: tuple[str, str, str]) -> dict:
    stem, src, dst = job
    try:
        with Image.open(src) as im:
            mode, orig = im.mode, im.size
        rgb = resize_like_pipeline(load_radiograph(src), _SIZE)
        a = np.asarray(rgb)
        if not (np.array_equal(a[..., 0], a[..., 1]) and np.array_equal(a[..., 0], a[..., 2])):
            return {"stem": stem, "error": "channels differ: not a greyscale radiograph"}
        # Written under another name first: a stop during the write must not
        # leave half a picture that the next start would take for a finished one.
        Image.fromarray(a[..., 0], mode="L").save(dst + ".part", format="PNG", optimize=False)
        replace_when_free(dst + ".part", dst)
        return {"stem": stem, "mode": mode, "width": orig[0], "height": orig[1]}
    except Exception as e:                           # one bad file must not end the pass
        return {"stem": stem, "error": repr(e)[:200]}


def _init(size: int) -> None:
    global _SIZE
    _SIZE = size


def verify_sample(src: dict[str, Path], out_images: Path, size: int, n: int, seed: int = 0) -> dict:
    """Tensor from the original file versus tensor from the cached file."""
    import torch
    from src.preprocessing import build_transforms
    tf = build_transforms(size, False, "imagenet")
    rng = np.random.default_rng(seed)
    stems = sorted(s for s in src if (out_images / f"{s}.png").exists())
    pick = [stems[i] for i in rng.choice(len(stems), size=min(n, len(stems)), replace=False)]
    worst = 0.0
    for s in pick:
        a = tf(load_radiograph(src[s]))
        b = tf(load_radiograph(out_images / f"{s}.png"))
        worst = max(worst, float((a - b).abs().max()))
        if not torch.equal(a, b):
            return {"checked": len(pick), "identical": False, "first_difference": s,
                    "max_abs_difference": worst}
    return {"checked": len(pick), "identical": True, "max_abs_difference": worst}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--verify", type=int, default=200, help="files re-checked for tensor equality")
    ap.add_argument("--limit", type=int, default=None,
                    help="PROBE ONLY: cache this many evenly spaced images; the cache is not marked complete")
    args = ap.parse_args()
    src_root, out = Path(args.src_root), Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    csv = next((c for c in (src_root / "dataset.csv", *sorted(src_root.rglob("dataset.csv")))
                if c.exists()), None)
    if csv is None:
        raise FileNotFoundError(f"no dataset.csv below {src_root}")
    shutil.copy(csv, out / "dataset.csv")

    for leftover in (out / "images").glob("*.part"):
        leftover.unlink()
    src, found_report = find_images_with_report(src_root)
    wanted = sorted(src)
    if args.limit is not None and 0 < args.limit < len(wanted):
        wanted = [wanted[i] for i in np.linspace(0, len(wanted) - 1, args.limit).round().astype(int)]
    jobs = [(s, str(src[s]), str(out / "images" / f"{s}.png")) for s in wanted
            if not (out / "images" / f"{s}.png").exists()]
    t0 = time.time()
    results: list[dict] = []
    if jobs:
        if args.workers > 1:
            # "spawn" on every platform: it is the only start method Windows has,
            # so the code path tested on Linux is the one a Windows run takes.
            with get_context("spawn").Pool(args.workers, initializer=_init,
                                           initargs=(args.image_size,)) as pool:
                for k, r in enumerate(pool.imap_unordered(_one, jobs, chunksize=16), 1):
                    results.append(r)
                    if k % 2000 == 0:
                        print(f"  cached {k} of {len(jobs)} ({time.time() - t0:.0f} s)", flush=True)
        else:
            _init(args.image_size)
            results = [_one(j) for j in jobs]
    failed = sorted((r for r in results if "error" in r), key=lambda r: r["stem"])
    ok = [r for r in results if "error" not in r]
    rec_path = out / "CACHE_RECORD.json"
    prev = json.loads(rec_path.read_text()) if rec_path.exists() else {}
    modes = Counter(prev.get("source_modes", {}))
    modes.update(r["mode"] for r in ok)
    widths = prev.get("_widths", []) + [r["width"] for r in ok]
    heights = prev.get("_heights", []) + [r["height"] for r in ok]
    all_failed = {f["stem"]: f["error"] for f in prev.get("failed", [])}
    all_failed.update({f["stem"]: f["error"] for f in failed})
    for s in list(all_failed):
        if (out / "images" / f"{s}.png").exists():
            del all_failed[s]

    def stats(v: list[int]) -> dict | None:
        return ({"min": int(min(v)), "median": float(np.median(v)), "max": int(max(v))} if v else None)

    import PIL
    import torchvision
    from src.dataset import grazpedwri_columns, read_metadata_table, sniff_table
    meta = read_metadata_table(csv)
    idcol, fcol = grazpedwri_columns(meta.columns)
    listed = (set(meta[idcol].astype(str).str.replace(r"\.(png|jpg)$", "", regex=True))
              if idcol else set())
    how = sniff_table(csv)
    record = {
        "csv_rows": int(len(meta)), "csv_id_column": idcol, "csv_fracture_column": fcol,
        "csv_encoding": how["encoding"], "csv_delimiter": how["delimiter"],
        "csv_rows_without_png": sorted(listed - set(src))[:50],
        "n_csv_rows_without_png": len(listed - set(src)),
        "n_png_not_in_csv": len(set(src) - listed) if idcol else None,
        "source_root": str(src_root), "image_size": args.image_size,
        "png_files_found": len(src), "cached": sum(1 for s in src if (out / "images" / f"{s}.png").exists()),
        "limit": args.limit, **found_report,
        "failed": [{"stem": s, "error": e} for s, e in sorted(all_failed.items())],
        "source_modes": dict(modes), "source_width": stats(widths), "source_height": stats(heights),
        "seconds_this_pass": round(time.time() - t0, 1),
        "pillow": PIL.__version__, "torchvision": torchvision.__version__,
        "verification": verify_sample(src, out / "images", args.image_size, args.verify),
        "_widths": widths, "_heights": heights,
    }
    rec_path.write_text(json.dumps(record))
    v = record["verification"]
    print(f"cache: {record['cached']} of {record['png_files_found']} images, {len(record['failed'])} failed, "
          f"modes {record['source_modes']}; verification on {v['checked']} files: "
          f"{'identical' if v['identical'] else 'DIFFERENT'}")
    if not v["identical"]:
        raise SystemExit("cached images do not reproduce the pipeline's tensors; do not use this cache")
    if args.limit is None:
        (out / "DONE").touch()
    else:
        print(f"probe of {len(wanted)} images: this cache is not complete and is not marked as done")


if __name__ == "__main__":
    main()
