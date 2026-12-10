"""
Image preprocessing and augmentation.

Scientific note on normalisation
--------------------------------
The audited manuscript specified z-score normalisation while also using
ImageNet-pretrained weights. Those are incompatible: ImageNet backbones expect
inputs normalised with ImageNet channel statistics. Feeding per-image z-scores
to an ImageNet stem shifts the input distribution away from what the pretrained
filters expect and degrades transfer.

We therefore expose both and default to ImageNet statistics whenever
`pretrained=True`. `per_image_zscore` remains available for from-scratch
training, where it is the better choice for radiographs (it normalises out
exposure/contrast differences between machines).
"""
from __future__ import annotations

import numpy as np
import torch
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class PerImageZScore:
    """x' = (x - mu) / sigma computed per image. Robust to exposure drift."""

    def __call__(self, t: torch.Tensor) -> torch.Tensor:
        mu, sd = t.mean(), t.std()
        return (t - mu) / (sd + 1e-8)


def build_transforms(
    image_size: int = 224,
    train: bool = False,
    normalisation: str = "imagenet",
) -> transforms.Compose:
    """Build a deterministic (eval) or augmented (train) transform pipeline.

    Augmentation choices are constrained by radiographic validity:
      * Horizontal flip is acceptable (left/right limbs both occur).
      * Vertical flip is NOT used - it produces anatomically impossible views.
      * Rotation is limited to +/-10 deg, matching realistic positioning error.
    """
    if normalisation == "imagenet":
        norm = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    elif normalisation == "zscore":
        norm = PerImageZScore()
    else:
        raise ValueError(f"unknown normalisation {normalisation!r}")

    if train:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomAffine(degrees=10, scale=(0.9, 1.1)),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
            transforms.ToTensor(),
            norm,
        ])
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        norm,
    ])
