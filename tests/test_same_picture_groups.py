"""Copies of one radiograph must never be split between partitions.

Measured on the 717 fractured images of FracAtlas (18 Nov 2026): 26 pictures
are stored two or three times under different image ids (55 images), and the
detection split distributed with the dataset puts the copies of 18 of them in
different partitions. A test image whose copy was trained on is not a test.
FracAtlas has no patient identifier, so these copies are the only grouping the
data allow; the loader finds them and the split keeps each group whole.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.config import Config
from src.dataset import (_popcount64, dhash, grouped_split, load_fracatlas_manifest,
                         same_picture_groups)


def _smooth(rng: np.random.Generator, size: int = 128) -> np.ndarray:
    """A smooth random picture: an 8 x 8 random field, upsampled. Its dHash is stable."""
    small = Image.fromarray((rng.random((8, 8)) * 200 + 20).astype(np.uint8))
    return np.asarray(small.resize((size, size), Image.BILINEAR), dtype=np.uint8)


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(Image.fromarray(a).resize((32, 32), Image.BILINEAR), float).ravel()
    b = np.asarray(Image.fromarray(b).resize((32, 32), Image.BILINEAR), float).ravel()
    a, b = (a - a.mean()) / a.std(), (b - b.mean()) / b.std()
    return float(a @ b / a.size)


def _save(arr: np.ndarray, path) -> None:
    Image.fromarray(arr).save(path, quality=95)


def test_identical_copies_are_grouped_and_different_pictures_are_not(tmp_path):
    rng = np.random.default_rng(10)
    pics = [_smooth(rng) for _ in range(6)]
    paths = []
    for i, p in enumerate(pics):
        _save(p, tmp_path / f"a{i}.png"); paths.append(tmp_path / f"a{i}.png")
    _save(pics[2], tmp_path / "copy_of_2.png"); paths.append(tmp_path / "copy_of_2.png")
    _save(pics[4], tmp_path / "copy1_of_4.png"); paths.append(tmp_path / "copy1_of_4.png")
    _save(pics[4], tmp_path / "copy2_of_4.png"); paths.append(tmp_path / "copy2_of_4.png")
    groups = sorted(sorted(g) for g in same_picture_groups(paths))
    assert groups == [[2, 6], [4, 7, 8]]


def test_a_slightly_altered_copy_is_grouped_through_the_correlation_rule(tmp_path):
    """Hash within 4 bits but not identical: grouped only because the thumbnails
    correlate at 0.98 or more."""
    rng = np.random.default_rng(11)
    for attempt in range(50):
        base = _smooth(rng)
        alt = base.copy()
        alt[56:64, 56:64] = np.clip(alt[56:64, 56:64].astype(int) + 60, 0, 255)
        _save(base, tmp_path / "base.png"); _save(alt, tmp_path / "alt.png")
        d = int(_popcount64(np.array([dhash(tmp_path / "base.png") ^
                                      dhash(tmp_path / "alt.png")], dtype=np.uint64))[0])
        if 1 <= d <= 4 and _corr(base, alt) >= 0.98:
            break
    else:
        pytest.fail("could not build a premise case (hash 1-4 bits apart, correlation >= 0.98)")
    assert same_picture_groups([tmp_path / "base.png", tmp_path / "alt.png"]) == [[0, 1]]


def test_close_hashes_of_different_pictures_are_not_grouped(tmp_path):
    """dHash alone over-flags similar layouts; the correlation must veto them."""
    rng = np.random.default_rng(12)
    base = _smooth(rng)
    other = 255 - base[:, ::-1]                       # same layout statistics, other picture
    other = np.asarray(Image.fromarray(other).rotate(3), dtype=np.uint8)
    _save(base, tmp_path / "x.png"); _save(other, tmp_path / "y.png")
    assert _corr(base, other) < 0.98
    assert same_picture_groups([tmp_path / "x.png", tmp_path / "y.png"]) == []


def _fracatlas_with_copies(tmp_path, n_neg=40, n_pos=20):
    root = tmp_path / "FracAtlas"
    for sub in ("Fractured", "Non_fractured"):
        (root / "images" / sub).mkdir(parents=True)
    rng = np.random.default_rng(13)
    rows = []
    for i in range(n_neg + n_pos):
        frac = i < n_pos
        name = f"IMG{i:07d}.jpg"
        _save(_smooth(rng), root / "images" / ("Fractured" if frac else "Non_fractured") / name)
        rows.append({"image_id": name, "fractured": int(frac)})
    # three copies, like the release: a fractured picture stored twice, another
    # three times, and a non-fractured one twice
    copies = {"IMG0000001": ["IMG0000100"], "IMG0000002": ["IMG0000101", "IMG0000102"],
              "IMG0000030": ["IMG0000103"]}
    for src, dsts in copies.items():
        sub = "Fractured" if int(src[3:]) < n_pos else "Non_fractured"
        for d in dsts:
            (root / "images" / sub / f"{d}.jpg").write_bytes(
                (root / "images" / sub / f"{src}.jpg").read_bytes())
            rows.append({"image_id": f"{d}.jpg", "fractured": int(sub == "Fractured")})
    pd.DataFrame(rows).to_csv(root / "dataset.csv", index=False)
    return root, copies


def test_loader_gives_copies_one_group_key_and_reports_them(tmp_path):
    """Kills M55."""
    root, copies = _fracatlas_with_copies(tmp_path)
    m = load_fracatlas_manifest(root)
    a = m.attrs["audit"]
    assert a["same_picture_groups"] == 3 and a["images_in_same_picture_groups"] == 7
    assert a["same_picture_groups_with_both_labels"] == 0
    assert sorted(a["same_picture_group_members"]) == sorted(
        sorted([s] + d) for s, d in copies.items())
    key = dict(zip(m.image_id, m.patient_id))
    for src, dsts in copies.items():
        assert {key[src]} == {key[d] for d in dsts}
    others = [i for i in m.image_id if i not in sum(([s] + d for s, d in copies.items()), [])]
    assert all(key[i] == i for i in others)            # singletons keep their own key


def test_split_keeps_every_copy_group_whole_and_stays_stratified():
    """Many groups, FracAtlas-like prevalence: whole groups AND balanced classes."""
    rng = np.random.default_rng(14)
    n, rows = 2000, []
    for i in range(n):
        rows.append({"filepath": f"{i}.jpg", "label": int(rng.random() < 0.18),
                     "patient_id": f"IMG{i}"})
    m = pd.DataFrame(rows)
    for g in range(60):                                 # 60 groups of 2 or 3 copies
        idx = rng.choice(n, size=2 + g % 2, replace=False)
        m.loc[idx, "patient_id"] = f"dup-{g}"
        m.loc[idx, "label"] = m.loc[idx[0], "label"]
    tr, va, te = grouped_split(m, 0.15, 0.15, 42, "patient_id")
    assert not (set(tr.patient_id) & set(te.patient_id))
    assert not (set(tr.patient_id) & set(va.patient_id))
    assert not (set(va.patient_id) & set(te.patient_id))
    rates = [d.label.mean() for d in (tr, va, te)]
    assert max(rates) - min(rates) < 0.01, rates
    assert abs(len(te) / n - 0.15) < 0.01 and abs(len(va) / n - 0.15) < 0.01
    assert len(tr) + len(va) + len(te) == n


def test_training_stops_before_any_epoch_if_copies_were_split(tmp_path):
    """Kills M56. Copies declared as grouped, but the manifest gives them
    different keys: the audit run before training must refuse to continue."""
    from src.train import train
    rng = np.random.default_rng(15)
    rows = []
    for i in range(30):
        arr = _smooth(rng, 32)
        for k in (0, 1):                                  # every picture stored twice
            Image.fromarray(arr).save(tmp_path / f"{i}_{k}.png")
            rows.append({"filepath": f"{i}_{k}.png", "label": i % 2,
                         "patient_id": f"{i}_{k}"})       # copies NOT grouped
    man = pd.DataFrame(rows)
    cfg = Config()
    cfg.data.image_size = 32
    cfg.model.architecture = "smallcnn"; cfg.model.pretrained = False
    cfg.train.epochs = 1; cfg.train.head_only_epochs = 0
    cfg.train.batch_size = 8; cfg.train.num_workers = 0
    with pytest.raises(RuntimeError, match="ignored the groups"):
        train(cfg, man, tmp_path, tmp_path / "o",
              data_audit={"same_picture_groups": 30})
    assert not (tmp_path / "o" / "smallcnn_best.pt").exists()


# ------------------------------------------------- hash collisions (Nov 18) --
def _collision(tmp_path, tag="c", size=(288, 256), seeds=range(16, 60)):
    """Two DIFFERENT pictures with the same 64-bit dHash.

    Vertical stripes with a period of exactly one hash-thumbnail cell, odd
    about each cell centre, cancel inside the 9 x 8 hash thumbnail but not in
    the 32 x 32 correlation thumbnail. The full FracAtlas release holds 243
    such identical-hash pairs whose images are different patients.
    """
    from src.dataset import _thumbnail
    for seed in seeds:
        rng = np.random.default_rng(seed)
        small = Image.fromarray((rng.random((8, 9)) * 120 + 60).astype(np.uint8))
        base = np.asarray(small.resize(size, Image.BILINEAR), dtype=float)
        stripes = 55 * np.sign(np.sin(2 * np.pi * np.arange(size[0]) / 32))[None, :]
        alt = np.clip(base + stripes, 0, 255).astype(np.uint8)
        pa, pb = tmp_path / f"{tag}a{seed}.png", tmp_path / f"{tag}b{seed}.png"
        Image.fromarray(base.astype(np.uint8)).save(pa); Image.fromarray(alt).save(pb)
        ta, tb = _thumbnail(pa), _thumbnail(pb)
        if dhash(pa) == dhash(pb) and float(ta @ tb) / ta.size < 0.9:
            return pa, pb
    pytest.fail("could not build an identical-hash pair of different pictures")


def test_identical_hash_of_different_pictures_is_not_grouped(tmp_path):
    """Kills M57. On the full release, grouping on the hash alone built a
    17-image 'copy' group of different patients."""
    a, b = _collision(tmp_path)
    assert same_picture_groups([a, b]) == []


def test_audit_separates_copies_from_hash_collisions(tmp_path):
    from src.dataset import near_duplicate_audit
    a, b = _collision(tmp_path)
    (tmp_path / "a_copy.png").write_bytes(a.read_bytes())
    rep = near_duplicate_audit(
        {"train": pd.DataFrame({"filepath": [a.name], "label": [1]}),
         "test": pd.DataFrame({"filepath": ["a_copy.png", b.name], "label": [0, 1]})},
        tmp_path)
    assert rep["total"] == 2 and rep["identical_hash_pairs"] == 2   # screening volume
    assert rep["same_picture_pairs"] == 1 and rep["near_identical_pairs"] == 0
    assert rep["flagged_pairs"] == 1 and rep["pairs_listed_n"] == 1
    pr = rep["pairs_listed"][0]
    assert pr["correlation"] == pytest.approx(1.0, abs=1e-6)
    assert {pr["a"]["filepath"], pr["b"]["filepath"]} == {a.name, "a_copy.png"}
    assert rep["listed_pairs_with_different_labels"] == 1


def test_hash_collisions_across_partitions_do_not_stop_training(tmp_path):
    """Kills M58. The guard of the uploaded notebook counted identical hashes;
    on the full release, collisions between different patients would have
    stopped the real run before its first epoch."""
    from src.train import train
    rows = []
    for k in range(20):                      # 20 different pictures, 40 images
        a, b = _collision(tmp_path, tag=f"p{k}_", seeds=range(1000 * (k + 1), 1000 * (k + 1) + 400))
        for n, p in enumerate((a, b)):
            rows.append({"filepath": p.name, "label": (k + n) % 2,
                         "patient_id": p.stem})
    man = pd.DataFrame(rows)
    cfg = Config()
    cfg.data.image_size = 32
    cfg.model.architecture = "smallcnn"; cfg.model.pretrained = False
    cfg.train.epochs = 1; cfg.train.head_only_epochs = 0
    cfg.train.batch_size = 8; cfg.train.num_workers = 0
    res = train(cfg, man, tmp_path, tmp_path / "o", data_audit={"same_picture_groups": 0})
    dup = res["summary"]["near_duplicate_audit"]
    assert dup["identical_hash_pairs"] > 0, "premise: collisions do span partitions"
    assert dup["same_picture_pairs"] == 0
