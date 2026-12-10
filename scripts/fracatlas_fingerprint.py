"""Fingerprint of a FracAtlas copy, and comparison with the audited copy.

The copy audited on 18 November 2026 (uploaded by the author) is recorded in
data/fracatlas_reference_fingerprint.json as one truncated SHA-1 per file.
A run on another copy (for example a Kaggle mirror) calls --check to state,
with numbers, whether it used the same files and the same dataset.csv.

    python scripts/fracatlas_fingerprint.py --root data/FracAtlas --make ref.json
    python scripts/fracatlas_fingerprint.py --root data/FracAtlas --check ref.json --out report.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha1_12(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def fingerprint(root: Path) -> dict:
    root = Path(root)
    files = {}
    for sub in ("Fractured", "Non_fractured"):
        for p in sorted((root / "images" / sub).glob("*")):
            if p.is_file():
                files[f"{sub}/{p.name}"] = sha1_12(p)
    csv = root / "dataset.csv"
    return {"files": files, "dataset_csv": sha1_12(csv) if csv.exists() else None}


def compare(ref: dict, got: dict) -> dict:
    r, g = ref["files"], got["files"]
    same = sum(1 for k in r if g.get(k) == r[k])
    different = sorted(k for k in r if k in g and g[k] != r[k])
    return {"reference_files": len(r), "files_here": len(g), "identical": same,
            "different_content": len(different), "missing_here": len(set(r) - set(g)),
            "extra_here": len(set(g) - set(r)), "examples_different": different[:10],
            "dataset_csv_identical": ref["dataset_csv"] == got["dataset_csv"],
            "same_copy": same == len(r) == len(g) and ref["dataset_csv"] == got["dataset_csv"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--make")
    ap.add_argument("--check")
    ap.add_argument("--out")
    a = ap.parse_args()
    fp = fingerprint(Path(a.root))
    if a.make:
        Path(a.make).write_text(json.dumps(fp, separators=(",", ":")))
        print(f"fingerprint of {len(fp['files'])} files written to {a.make}")
    if a.check:
        rep = compare(json.loads(Path(a.check).read_text()), fp)
        if a.out:
            Path(a.out).write_text(json.dumps(rep, indent=1))
        print(json.dumps({k: v for k, v in rep.items() if k != "examples_different"}))


if __name__ == "__main__":
    main()
