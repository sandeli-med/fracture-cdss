"""The contact sheet of near-duplicate pairs must draw pairs that carry a
correlation, over more than one row.

Regression: the correlation label was stored in the variable that held the
row index, so the second image of the first pair raised IndexError on the
real FracAtlas run (the synthetic runs listed no pair with a correlation).
"""
import numpy as np
from PIL import Image

from src.figures import fig_near_duplicate_pairs


def _pairs(tmp_path, n):
    rng = np.random.default_rng(0)
    pairs = []
    for k in range(n):
        items = {}
        for side, split in (("a", "train"), ("b", "test")):
            p = tmp_path / f"img{k}{side}.png"
            Image.fromarray(rng.integers(0, 255, (40, 40), dtype=np.uint8)).save(p)
            items[side] = {"filepath": str(p), "split": split, "label": k % 2}
        pairs.append({**items, "hamming": k % 5, "correlation": 0.95 + k / 1000})
    return pairs


def test_sheet_with_correlations_spanning_several_rows_is_drawn(tmp_path):
    out = fig_near_duplicate_pairs(_pairs(tmp_path, 6), None, tmp_path / "sheet.png")
    assert out.exists() and out.stat().st_size > 0


def test_sheet_with_a_single_pair_is_drawn(tmp_path):
    out = fig_near_duplicate_pairs(_pairs(tmp_path, 1), None, tmp_path / "one.png")
    assert out.exists()
