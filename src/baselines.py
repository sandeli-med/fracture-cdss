"""
Classical (non-deep) baselines.

Why these features
------------------
The audited manuscript specified "Logistic Regression on raw pixels" and
"Random Forest on hand-crafted texture features". Raw 224x224 pixels give
150,528 features for a few thousand samples - the model is then dominated by
regularisation, not signal, and the comparison is uninformative rather than
fair. We therefore use:

  * Logistic Regression on downsampled (32x32) intensity vectors + PCA.
  * Random Forest on Haralick-style texture descriptors (GLCM) plus intensity
    histogram and edge-density features.

Both are given the SAME train/val/test split and the SAME threshold-selection
protocol as the CNNs. Hyperparameters are FIXED (not tuned) for every model,
CNNs included; the paper states this. (An earlier docstring claimed tuning on
validation, which the code never did.)
"""
from __future__ import annotations

import numpy as np
from PIL import Image
from skimage.feature import graycomatrix, graycoprops
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def load_gray(path: str, size: int = 128) -> np.ndarray:
    # load_radiograph rescales 16-bit sources instead of clipping them.
    from src.dataset import load_radiograph
    img = load_radiograph(path).convert("L").resize((size, size))
    return np.asarray(img, dtype=np.uint8)


def pixel_features(path: str, size: int = 32) -> np.ndarray:
    """Downsampled intensity vector for the logistic-regression baseline."""
    return (load_gray(path, size).astype(np.float32) / 255.0).ravel()


def texture_features(path: str) -> np.ndarray:
    """GLCM texture + intensity histogram + edge density.

    GLCM properties are computed at 4 orientations and 2 distances, which is
    the standard Haralick configuration for radiographic texture.
    """
    g = load_gray(path, 128)
    q = (g // 32).astype(np.uint8)  # 8 grey levels keeps the GLCM stable
    glcm = graycomatrix(q, distances=[1, 3], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
                        levels=8, symmetric=True, normed=True)
    props = [graycoprops(glcm, p).ravel() for p in
             ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM")]
    hist = np.histogram(g, bins=16, range=(0, 256), density=True)[0]
    gx = np.abs(np.diff(g.astype(np.float32), axis=1)).mean()
    gy = np.abs(np.diff(g.astype(np.float32), axis=0)).mean()
    stats = [g.mean() / 255, g.std() / 255, gx / 255, gy / 255]
    return np.concatenate(props + [hist, np.array(stats)]).astype(np.float32)


def build_feature_matrix(paths, kind: str = "texture") -> np.ndarray:
    fn = texture_features if kind == "texture" else pixel_features
    return np.vstack([fn(p) for p in paths])


def logistic_regression_baseline(seed: int = 42) -> Pipeline:
    return Pipeline([
        ("scale", StandardScaler()),
        ("pca", PCA(n_components=0.95, random_state=seed)),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced",
                                   random_state=seed)),
    ])


def random_forest_baseline(seed: int = 42) -> Pipeline:
    return Pipeline([
        ("scale", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=500, min_samples_leaf=2,
                                       class_weight="balanced", n_jobs=-1,
                                       random_state=seed)),
    ])
