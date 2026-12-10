"""
Dataset loading and leakage-safe splitting.

Split policy
------------
Splits are GROUPED by patient (or study) identifier when one is available.
A random image-level split on a dataset with multiple views per patient
inflates every metric, because near-duplicate views of the same limb land on
both sides of the split. This is the single most common reproducibility
failure in the fracture-detection literature.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFile
from sklearn.model_selection import (GroupShuffleSplit, StratifiedGroupKFold,
                                     train_test_split)
from torch.utils.data import Dataset

# A truncated JPEG must FAIL to decode, never be padded with grey. FracAtlas
# ships files whose JPEG stream is cut short; if PIL were allowed to pad them,
# the grey band would be a label shortcut (they all sit in one class). The
# flag is PIL's default, pinned here so no imported library can flip it.
ImageFile.LOAD_TRUNCATED_IMAGES = False


def is_readable(path: str | Path) -> tuple[bool, str]:
    """Fully decode an image. ``Image.open`` alone only parses the header, so a
    truncated file passes it and then raises in the middle of an epoch."""
    try:
        with Image.open(path) as im:
            im.load()
        return True, ""
    except Exception as e:  # noqa: BLE001 - every decode failure is recorded
        return False, f"{type(e).__name__}: {e}"


def load_radiograph(path: str | Path) -> Image.Image:
    """Open a radiograph as 8-bit RGB, handling 16-bit and 32-bit sources.

    Why this exists: GRAZPEDWRI-DX ships 16-bit PNGs (PIL mode "I;16").
    ``Image.open(p).convert("RGB")`` CLIPS such values to 255 instead of
    rescaling them, which turns ~99% of pixels white (measured in the audit).
    The external test would then run on blank images and the collapse would be
    misread as dataset shift. High-bit-depth images are therefore min-max
    rescaled to 0..255 per image before conversion; 8-bit images are untouched.
    """
    img = Image.open(path)
    if img.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        a = np.asarray(img, dtype=np.float64)
        lo, hi = float(a.min()), float(a.max())
        a = (a - lo) / (hi - lo) * 255.0 if hi > lo else np.zeros_like(a)
        img = Image.fromarray(a.round().astype(np.uint8))   # 2-D uint8 is mode "L"
    return img.convert("RGB")


def dhash(path: str | Path, size: int = 8) -> int:
    """64-bit difference hash of a grayscale thumbnail (near-duplicate key)."""
    g = load_radiograph(path).convert("L").resize((size + 1, size), Image.BILINEAR)
    a = np.asarray(g, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).ravel()
    return int(sum(1 << i for i, b in enumerate(bits) if b))


def _popcount64(x: np.ndarray) -> np.ndarray:
    """Number of set bits of every element of a uint64 array."""
    return np.unpackbits(np.ascontiguousarray(x, dtype=np.uint64).view(np.uint8)
                         .reshape(-1, 8), axis=1).sum(axis=1)


SAME_PICTURE_CORR = 0.98      # copies and near-identical re-exposures
NEAR_IDENTICAL_CORR = 0.95    # reported by the audit, not grouped
SAME_PICTURE_RULE = ("64-bit dHash within 4 bits AND a correlation of 32 x 32 "
                     "thumbnails of at least 0.98")


def _thumbnail(path: str | Path, size: int = 32) -> np.ndarray:
    """Standardised grayscale thumbnail, so that a dot product is a correlation."""
    a = np.asarray(load_radiograph(path).convert("L").resize((size, size), Image.BILINEAR),
                   dtype=np.float64).ravel()
    sd = a.std()
    return (a - a.mean()) / sd if sd > 0 else np.zeros_like(a)


def same_picture_groups(paths: list, max_hamming: int = 4,
                        min_corr: float = SAME_PICTURE_CORR) -> list[list[int]]:
    """Groups of indices whose images are the same picture, or a near-identical
    exposure of the same limb, stored under different image ids.

    FracAtlas has no patient identifier. Measured on the full release (4,024
    readable images, 18 Nov 2026): the pairs whose hashes lie within 4 bits
    split cleanly by the correlation of their 32 x 32 thumbnails. 113 pairs
    correlate at 0.995 or more (the same file content); a few between 0.98 and
    0.995 are re-exposures of the same limb, often with consecutive ids; below
    that, the hash matches are mostly different patients with a similar layout.

    Both conditions are required. An identical hash alone is NOT enough: the
    64-bit dHash of two dark radiographs with the same layout collides often
    (243 identical-hash pairs with correlation below 0.98 in the release), and
    grouping on it alone produced a 17-image "copy" group of different
    patients. Groups are the connected components of the accepted pairs.
    """
    paths = list(paths)
    n = len(paths)
    if n < 2:
        return []
    hashes = np.array([dhash(p) for p in paths], dtype=np.uint64)
    thumbs = np.stack([_thumbnail(p) for p in paths])
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n - 1):
        dist = _popcount64(np.bitwise_xor(hashes[i + 1:], hashes[i]))
        for j in np.flatnonzero(dist <= max_hamming):
            k = i + 1 + int(j)
            if float(thumbs[i] @ thumbs[k]) / thumbs.shape[1] >= min_corr:
                ri, rk = find(i), find(k)
                if ri != rk:
                    parent[max(ri, rk)] = min(ri, rk)
    comp: dict[int, list[int]] = {}
    for i in range(n):
        comp.setdefault(find(i), []).append(i)
    return [g for g in comp.values() if len(g) > 1]


def near_duplicate_audit(splits: dict[str, pd.DataFrame], root: Path | None = None,
                         max_hamming: int = 4, max_listed: int = 200) -> dict:
    """Count, and list, image pairs that look alike across partitions.

    Screening is by dHash (within ``max_hamming`` bits); every screened pair
    is then scored by the correlation of its 32 x 32 thumbnails, because the
    hash alone collides for different patients with a similar layout. Reported:

    * ``same_picture_pairs``: correlation >= 0.98. After the loader has grouped
      copies this must be 0; training refuses to start otherwise.
    * ``near_identical_pairs``: 0.95 <= correlation < 0.98. Possibly the same
      limb photographed again: the residual patient-level risk, reported.
    * ``flagged_pairs``: the sum of the two (the number the paper reports).
    * ``total``: every hash match, collisions included (screening volume only).

    The flagged pairs are returned, most similar first, so they can be checked
    by eye (``fig_near_duplicate_pairs``).
    """
    def resolve(p):
        p = Path(p)
        return (Path(root) / p) if (root and not p.is_absolute()) else p
    hashes = {k: [dhash(resolve(p)) for p in df["filepath"]] for k, df in splits.items()}
    thumbs = {k: (np.stack([_thumbnail(resolve(p)) for p in df["filepath"]])
                  if len(df) else np.zeros((0, 1024))) for k, df in splits.items()}
    names, pairs, found = list(splits), {}, []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            hb = np.array(hashes[b], dtype=np.uint64)
            n = 0
            for ia, h in enumerate(hashes[a]):
                if hb.size == 0:
                    break
                dist = _popcount64(np.bitwise_xor(hb, np.uint64(h)))
                hit = np.flatnonzero(dist <= max_hamming)
                n += int(hit.size)
                for ib in hit:
                    corr = float(thumbs[a][ia] @ thumbs[b][ib]) / thumbs[a].shape[1]
                    found.append((corr, int(dist[ib]), a, ia, b, int(ib)))
            pairs[f"{a}&{b}"] = n

    def describe(split: str, idx: int) -> dict:
        row = splits[split].iloc[idx]
        d = {"split": split, "filepath": str(row["filepath"])}
        if "label" in row.index:
            d["label"] = int(row["label"])
        return d

    flagged = [t for t in found if t[0] >= NEAR_IDENTICAL_CORR]
    flagged.sort(key=lambda t: (-t[0], t[1], str(splits[t[2]].iloc[t[3]]["filepath"]),
                                str(splits[t[4]].iloc[t[5]]["filepath"])))
    listed = [{"correlation": round(c, 4), "hamming": d, "a": describe(sa, ia),
               "b": describe(sb, ib)} for c, d, sa, ia, sb, ib in flagged[:max_listed]]
    with_labels = [p for p in listed if "label" in p["a"] and "label" in p["b"]]
    same = sum(1 for t in found if t[0] >= SAME_PICTURE_CORR)
    return {"method": (f"dHash 64-bit within {max_hamming} bits, then correlation of "
                       f"32 x 32 thumbnails (same picture >= {SAME_PICTURE_CORR}, "
                       f"near-identical >= {NEAR_IDENTICAL_CORR})"),
            "cross_partition_pairs": pairs,
            "total": int(sum(pairs.values())),
            "identical_hash_pairs": int(sum(1 for t in found if t[1] == 0)),
            "same_picture_pairs": int(same),
            "near_identical_pairs": int(len(flagged) - same),
            "flagged_pairs": int(len(flagged)),
            "pairs_listed": listed,
            "pairs_listed_n": len(listed),
            "listed_pairs_with_different_labels": int(sum(
                1 for p in with_labels if p["a"]["label"] != p["b"]["label"]))}


class RadiographDataset(Dataset):
    """Binary radiograph classification dataset backed by a manifest DataFrame.

    Manifest columns required: `filepath` (str), `label` (0/1).
    Optional: `patient_id` (grouping key), `body_part`.
    """

    REQUIRED = ("filepath", "label")

    def __init__(self, manifest: pd.DataFrame, transform=None, root: Path | None = None):
        missing = [c for c in self.REQUIRED if c not in manifest.columns]
        if missing:
            raise ValueError(f"manifest missing required columns: {missing}")
        self.df = manifest.reset_index(drop=True)
        self.transform = transform
        self.root = Path(root) if root else None

    def __len__(self) -> int:
        return len(self.df)

    def _resolve(self, rel: str) -> Path:
        p = Path(rel)
        return self.root / p if (self.root and not p.is_absolute()) else p

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        path = self._resolve(row["filepath"])
        try:
            img = load_radiograph(path)
        except Exception as e:
            raise RuntimeError(f"Failed to read image {path}: {e}") from e
        if self.transform:
            img = self.transform(img)
        label = torch.tensor(float(row["label"]), dtype=torch.float32)
        return img, label, str(path)

    @property
    def labels(self) -> np.ndarray:
        return self.df["label"].to_numpy()

    def class_balance(self) -> dict:
        vc = self.df["label"].value_counts().to_dict()
        n = len(self.df)
        return {
            "n": n,
            "positive": int(vc.get(1, 0)),
            "negative": int(vc.get(0, 0)),
            "positive_rate": round(vc.get(1, 0) / n, 4) if n else 0.0,
        }


def _stratified_group_split(manifest: pd.DataFrame, val_fraction: float,
                            test_fraction: float, seed: int, group_column: str):
    """Whole groups AND class balance, or None when the data are too few for it.

    StratifiedGroupKFold cuts the data into n folds that keep every group
    intact and balance the classes; some folds become the test partition, some
    the validation partition (0.15 / 0.15 -> 20 folds, 3 + 3 + 14).
    GroupShuffleSplit keeps groups intact but does not stratify.
    """
    n_folds = k_test = k_val = None
    for n in range(2, 41):
        kt, kv = test_fraction * n, val_fraction * n
        if (abs(kt - round(kt)) < 1e-9 and abs(kv - round(kv)) < 1e-9
                and round(kt) >= 1 and round(kv) >= 1 and round(kt) + round(kv) < n):
            n_folds, k_test, k_val = n, int(round(kt)), int(round(kv))
            break
    if n_folds is None or manifest[group_column].nunique() < n_folds:
        return None
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = [te for _, te in sgkf.split(manifest, manifest["label"].to_numpy(),
                                        manifest[group_column].to_numpy())]
    te_idx = np.sort(np.concatenate(folds[:k_test]))
    va_idx = np.sort(np.concatenate(folds[k_test:k_test + k_val]))
    tr_idx = np.sort(np.concatenate(folds[k_test + k_val:]))
    return manifest.iloc[tr_idx], manifest.iloc[va_idx], manifest.iloc[te_idx]


def grouped_split(
    manifest: pd.DataFrame,
    val_fraction: float,
    test_fraction: float,
    seed: int,
    group_column: str | None = "patient_id",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split into train/val/test, grouping by patient where possible.

    Falls back to a stratified image-level split if no grouping column exists
    or if it holds no multi-image group, and the caller is expected to record
    that fact in the results metadata.
    """
    use_groups = group_column is not None and group_column in manifest.columns
    # A grouping column in which every row is its own group constrains nothing
    # (FracAtlas: no patient identifier, so the "group" is the image). The
    # split is then image-level, and it must be stratified by label as the
    # paper declares. GroupShuffleSplit does not stratify: on a FracAtlas-sized
    # manifest it gave 16.2% positives in training against 20.7% in test.
    if use_groups and manifest[group_column].nunique() == len(manifest):
        use_groups = False
    rel_val = val_fraction / (1.0 - test_fraction)

    if use_groups:
        parts = _stratified_group_split(manifest, val_fraction, test_fraction, seed,
                                        group_column)
        if parts is not None:
            tr, va, te = parts
        else:       # too few groups to stratify: groups intact, classes as they fall
            groups = manifest[group_column].to_numpy()
            gss = GroupShuffleSplit(n_splits=1, test_size=test_fraction, random_state=seed)
            trv_idx, te_idx = next(gss.split(manifest, groups=groups))
            trv, te = manifest.iloc[trv_idx], manifest.iloc[te_idx]

            gss2 = GroupShuffleSplit(n_splits=1, test_size=rel_val, random_state=seed)
            tr_idx, va_idx = next(gss2.split(trv, groups=trv[group_column].to_numpy()))
            tr, va = trv.iloc[tr_idx], trv.iloc[va_idx]
    else:
        try:
            trv, te = train_test_split(
                manifest, test_size=test_fraction, random_state=seed,
                stratify=manifest["label"])
            tr, va = train_test_split(
                trv, test_size=rel_val, random_state=seed, stratify=trv["label"])
        except ValueError as e:
            raise ValueError("cannot stratify: a split would contain a single class "
                             f"({e})") from e

    for name, part in (("train", tr), ("val", va), ("test", te)):
        if part["label"].nunique() < 2:
            raise ValueError(f"{name} split contains a single class; adjust seed/fractions")

    return tr.reset_index(drop=True), va.reset_index(drop=True), te.reset_index(drop=True)


def verify_no_leakage(
    splits: dict[str, pd.DataFrame], group_column: str | None = "patient_id"
) -> dict:
    """Assert no group or file appears in more than one split."""
    report = {"group_column": group_column, "overlaps": {}, "clean": True}
    names = list(splits)
    for key in ([group_column] if group_column else []) + ["filepath"]:
        if key is None or any(key not in d.columns for d in splits.values()):
            continue
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = names[i], names[j]
                shared = set(splits[a][key]) & set(splits[b][key])
                if shared:
                    report["overlaps"][f"{key}:{a}&{b}"] = len(shared)
                    report["clean"] = False
    return report


def load_fracatlas_manifest(root: str | Path, verify_images: bool = True) -> pd.DataFrame:
    """Build a manifest from an extracted FracAtlas release, and audit it.

    Expected layout (figshare 10.6084/m9.figshare.22363012):
        FracAtlas/images/Fractured/*.jpg
        FracAtlas/images/Non_fractured/*.jpg
        FracAtlas/dataset.csv            (per-image metadata, column `fractured`)

    Three properties of the public release are handled explicitly, because
    each of them silently changes the reported numbers or crashes the run:

    1. Label source. ``dataset.csv`` (column ``fractured``) is the label when
       it is present; it reproduces the published 717 / 3,366 class counts.
       The class folders are used only when the CSV is absent.
    2. Images present in BOTH class folders. Their folder labels contradict
       each other. With a CSV the image is kept once, under the CSV label;
       without one it is excluded as ambiguous. Globbing both folders (the
       previous behaviour) kept both copies, one positive and one negative.
    3. Files that cannot be decoded (truncated JPEG streams). They are
       excluded and listed. ``Image.open`` succeeds on them, so the previous
       loader accepted them and training then died inside the first epoch.

    An image that sits in one folder while the CSV says the other class is an
    inconsistency of the release, not something this code can arbitrate: it is
    excluded and listed.

    Everything excluded is recorded in ``df.attrs["audit"]`` and written into
    the training record, so the paper reports measured counts.
    """
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(
            f"FracAtlas not found at {root}. Run scripts/download_data.sh first.")

    copies: dict[str, dict[int, Path]] = {}
    n_files = 0
    for label, sub in ((1, "Fractured"), (0, "Non_fractured")):
        d = root / "images" / sub
        if not d.exists():
            raise FileNotFoundError(f"expected {d}")
        for p in sorted(d.glob("*.jpg")) + sorted(d.glob("*.png")):
            copies.setdefault(p.stem, {})[label] = p
            n_files += 1
    if not copies:
        raise RuntimeError(f"No images found under {root/'images'}")

    meta, idcol, csv_label = None, None, {}
    csv = root / "dataset.csv"
    if csv.exists():
        meta = pd.read_csv(csv)
        idcol = next((c for c in ("image_id", "id", "image") if c in meta.columns), None)
        if idcol:
            meta[idcol] = meta[idcol].astype(str).str.replace(r"\.(jpg|png)$", "", regex=True)
            if "fractured" in meta.columns:
                csv_label = {k: int(v) for k, v in zip(meta[idcol], meta["fractured"])}

    rows, in_both, ambiguous, conflict, not_in_csv = [], [], [], [], []
    for image_id in sorted(copies):
        have = copies[image_id]
        if len(have) == 2:
            in_both.append(image_id)
        if image_id in csv_label:
            label = csv_label[image_id]
            if label not in have:               # one folder, CSV says the other
                conflict.append(image_id)
                continue
            path = have[label]
        else:
            if csv_label:
                not_in_csv.append(image_id)
            if len(have) == 2:                  # contradictory, nothing to arbitrate
                ambiguous.append(image_id)
                continue
            label, path = next(iter(have.items()))
        rows.append({
            "filepath": str(path.relative_to(root)),
            "label": int(label),
            "image_id": image_id,
            # FracAtlas exposes NO patient key (Abedeen et al., 2023), and
            # its paper does not say whether one patient can contribute
            # several images. image_id is used as the group, so this split
            # is effectively IMAGE-LEVEL and verify_no_leakage passes
            # trivially. near_duplicate_audit() measures the residual risk.
            "patient_id": image_id,
        })

    unreadable = []
    if verify_images:
        kept = []
        for r in rows:
            ok, err = is_readable(root / r["filepath"])
            if ok:
                kept.append(r)
            else:
                unreadable.append({"image_id": r["image_id"], "label": r["label"],
                                   "filepath": r["filepath"], "error": err})
        rows = kept
    # The same picture stored under several ids must never be separated by the
    # split: its members share one group key.
    dup_groups: list[list[str]] = []
    if verify_images:
        for g in same_picture_groups([root / r["filepath"] for r in rows]):
            ids = sorted(rows[i]["image_id"] for i in g)
            for i in g:
                rows[i]["patient_id"] = "dup-" + ids[0]
            dup_groups.append(ids)
    label_of = {r["image_id"]: r["label"] for r in rows}
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError(f"No usable images under {root/'images'}")

    if meta is not None and idcol:
        keep = [c for c in ("hand", "leg", "hip", "shoulder", "mixed") if c in meta.columns]
        if keep:
            df = df.merge(meta[[idcol] + keep].rename(columns={idcol: "image_id"}),
                          on="image_id", how="left")

    audit = {
        "label_source": ("dataset.csv column 'fractured'" if csv_label
                         else "class folders (no usable dataset.csv)"),
        "files_found": n_files,
        "unique_image_ids": len(copies),
        "csv_rows": int(len(meta)) if meta is not None else None,
        "in_both_class_folders": in_both,
        "excluded_ambiguous_label": ambiguous,
        "excluded_folder_csv_conflict": conflict,
        "excluded_unreadable": unreadable,
        "excluded_unreadable_positive": int(sum(u["label"] == 1 for u in unreadable)),
        "images_verified": bool(verify_images),
        "same_picture_rule": SAME_PICTURE_RULE if verify_images else None,
        "same_picture_groups": len(dup_groups) if verify_images else None,
        "images_in_same_picture_groups": (int(sum(map(len, dup_groups)))
                                          if verify_images else None),
        "same_picture_groups_with_both_labels": (int(sum(
            1 for g in dup_groups if len({label_of[i] for i in g}) == 2))
            if verify_images else None),
        "same_picture_group_members": sorted(dup_groups),
        "files_not_in_csv": not_in_csv,
        "csv_rows_without_file": (sorted(set(csv_label) - set(copies)) if csv_label else []),
        "n_excluded": len(ambiguous) + len(conflict) + len(unreadable),
        "n_included": int(len(df)),
        "included_positive": int(df["label"].sum()),
        "included_negative": int((df["label"] == 0).sum()),
    }
    df.attrs["audit"] = audit
    print(f"[FracAtlas] labels from {audit['label_source']}; {n_files} files, "
          f"{len(copies)} image ids, {len(in_both)} in both class folders; "
          f"excluded: {len(unreadable)} unreadable, {len(conflict)} folder/CSV "
          f"conflicts, {len(ambiguous)} ambiguous; kept {len(df)} "
          f"({audit['included_positive']} fractured); {len(dup_groups)} same-picture "
          f"groups ({sum(map(len, dup_groups))} images) kept together")
    return df


def sniff_table(path: str | Path) -> dict:
    """How a metadata table is written: text encoding, field separator, and
    the first line as it stands in the file.

    A release that passed through a spreadsheet program can start with a
    byte-order mark, use a semicolon as separator (German and French locales),
    or be UTF-16. None of this is visible in a file manager, and each of them
    makes a plain reader see no column called ``filestem``.
    """
    window = 65536
    with open(path, "rb") as fh:
        head = fh.read(window)
    if head.startswith(b"\xef\xbb\xbf"):
        encoding = "utf-8-sig"
    elif head.startswith((b"\xff\xfe", b"\xfe\xff")):
        encoding = "utf-16"
    else:
        try:
            head.decode("utf-8")
            encoding = "utf-8"
        except UnicodeDecodeError as e:
            # A multi-byte character cut by the end of the window is not an error.
            cut_by_window = len(head) == window and e.start >= window - 4
            encoding = "utf-8" if cut_by_window else "cp1252"
    first = head.decode(encoding, errors="replace").lstrip("\ufeff").splitlines()[0] if head else ""
    counts = {d: first.count(d) for d in (",", ";", "\t", "|")}
    delimiter = max(counts, key=counts.get) if any(counts.values()) else ","
    return {"encoding": encoding, "delimiter": delimiter, "first_line": first[:400],
            "first_bytes": repr(head[:120])}


def read_metadata_table(path: str | Path) -> pd.DataFrame:
    """Read a metadata table whatever its encoding and separator (see
    ``sniff_table``); column names are returned without surrounding blanks,
    quotes or byte-order mark. Cell values are not changed."""
    how = sniff_table(path)
    df = pd.read_csv(path, sep=how["delimiter"], encoding=how["encoding"], skipinitialspace=True)
    df.columns = [str(c).replace("\ufeff", "").strip().strip("\"'").strip() for c in df.columns]
    return df


def grazpedwri_columns(columns) -> tuple[str | None, str | None]:
    """The column that names the image file and the column that says whether a
    fracture is visible, by the rule used everywhere in this project (letter
    case is ignored). ``None`` where the table has no such column."""
    by_lower = {str(c).lower(): c for c in columns}
    idcol = next((by_lower[c] for c in ("filestem", "image_id", "filename", "id") if c in by_lower), None)
    fcol = next((c for c in columns if "fracture" in str(c).lower() and "visible" in str(c).lower()), None)
    return idcol, fcol


def load_grazpedwri_manifest(
    root: str | Path,
    fracture_class_id: int = 3,
) -> pd.DataFrame:
    """Build a binary manifest from GRAZPEDWRI-DX for EXTERNAL TESTING only.

    GRAZPEDWRI-DX is distributed for object detection, so an image-level
    binary label must be derived. Two sources are supported, in order of
    preference:

    1. ``dataset.csv``, if it contains a fracture-visibility column. This is
       the dataset's own image-level annotation and is preferred.
    2. YOLO label files, where an image is positive if any bounding box
       carries the fracture class id.

    IMPORTANT: verify `fracture_class_id` against the ``meta.yaml`` shipped
    with the release before trusting option 2. The class order is a property
    of the release, not of this code, and a wrong index silently produces a
    wrong label set. The function prints the mapping it used.

    Expected layout (either is accepted)::

        GRAZPEDWRI-DX/dataset.csv
        GRAZPEDWRI-DX/images/*.png
        GRAZPEDWRI-DX/labels/*.txt        # YOLO format

    Returns a manifest with `filepath`, `label`, `patient_id`, `image_id`.
    """
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(
            f"GRAZPEDWRI-DX not found at {root}. See scripts/download_data.sh.")

    img_dir = next((d for d in (root / "images", root / "data" / "images", root)
                    if d.is_dir() and any(d.glob("*.png"))), None)
    if img_dir is None:
        raise FileNotFoundError(f"No PNG images found under {root}")

    images = sorted(img_dir.glob("*.png"))
    df = pd.DataFrame({
        "filepath": [str(p.relative_to(root)) for p in images],
        "image_id": [p.stem for p in images],
    })
    # Filenames are of the form <patientid>_<studyid>_<n>_<projection>.png,
    # so the leading field groups all images belonging to one patient.
    df["patient_id"] = df["image_id"].str.split("_").str[0]

    csv = root / "dataset.csv"
    label_source = None
    if csv.exists():
        meta = read_metadata_table(csv)
        idcol, fcol = grazpedwri_columns(meta.columns)
        if fcol and idcol:
            meta[idcol] = (meta[idcol].astype(str)
                           .str.replace(r"\.(png|jpg)$", "", regex=True))
            # A PNG that dataset.csv does not list has no label. With a left
            # merge it would get an empty cell and be read as "no fracture".
            listed = df["image_id"].isin(set(meta[idcol]))
            if (~listed).any():
                print(f"[GRAZPEDWRI-DX] {int((~listed).sum())} PNG file(s) not listed "
                      f"in dataset.csv were ignored, e.g. "
                      f"{df.loc[~listed, 'image_id'].head(3).tolist()}")
                df = df[listed].reset_index(drop=True)
            df = df.merge(meta[[idcol, fcol]].drop_duplicates(idcol).rename(
                columns={idcol: "image_id", fcol: "label"}), on="image_id", how="left")
            # An empty cell is read as "no visible fracture". That is the
            # release's convention for this column, but it is an assumption:
            # the count is printed so a reader can check it against meta data.
            n_missing = int(df["label"].isna().sum())
            df["label"] = df["label"].fillna(0).astype(int)
            label_source = (f"dataset.csv column '{fcol}' "
                            f"({n_missing} empty cells read as 0)")

    if label_source is None:
        lbl_dir = next((d for d in (root / "labels", root / "data" / "labels")
                        if d.is_dir()), None)
        if lbl_dir is None:
            raise RuntimeError(
                "Could not derive labels: no fracture-visibility column in "
                "dataset.csv and no YOLO labels/ directory found.")
        def has_fracture(stem: str) -> int:
            f = lbl_dir / f"{stem}.txt"
            if not f.exists():
                return 0
            for line in f.read_text().splitlines():
                if line.strip() and int(line.split()[0]) == fracture_class_id:
                    return 1
            return 0
        df["label"] = df["image_id"].map(has_fracture)
        label_source = f"YOLO labels, class id {fracture_class_id}"

    print(f"[GRAZPEDWRI-DX] labels derived from: {label_source}")
    print(f"[GRAZPEDWRI-DX] {len(df)} images, {int(df.label.sum())} positive "
          f"({df.label.mean():.1%}), {df.patient_id.nunique()} patients")
    return df
