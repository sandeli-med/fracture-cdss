"""
Model definitions.

Design notes
------------
* All CNNs share one classification head so the comparison is architecture-
  driven, not head-driven. Weakening a baseline by giving it a different head
  would invalidate the benchmark.
* `pretrained=False` is supported and reported honestly: ImageNet
  initialisation is a substantive experimental variable, not a detail.
* Grayscale radiographs are replicated to 3 channels because ImageNet stems
  expect 3. The alternative (averaging the stem kernel) is also implemented
  for the `in_channels=1` path.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

SUPPORTED = ("efficientnet_b0", "resnet50", "vgg16", "smallcnn")


class ClassifierHead(nn.Module):
    """GAP -> Dense(hidden, ReLU) -> Dropout -> 1 logit.

    Emits a LOGIT, not a probability: BCEWithLogitsLoss is numerically
    stabler than Sigmoid + BCELoss.
    """

    def __init__(self, in_features: int, hidden: int = 128, dropout: float = 0.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SmallCNN(nn.Module):
    """Compact from-scratch CNN.

    Purpose: a CPU-trainable model for environments where ImageNet weights
    cannot be downloaded. It is NOT a substitute for EfficientNet-B0 and
    results from it must never be reported as the headline model.
    """

    def __init__(self, in_channels: int = 3, hidden: int = 128, dropout: float = 0.5):
        super().__init__()
        chans = [in_channels, 16, 32, 64, 128]
        blocks = []
        for i in range(4):
            blocks += [
                nn.Conv2d(chans[i], chans[i + 1], 3, padding=1, bias=False),
                nn.BatchNorm2d(chans[i + 1]),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = ClassifierHead(128, hidden, dropout)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.head(x)


def build_model(
    architecture: str = "efficientnet_b0",
    pretrained: bool = True,
    dropout: float = 0.5,
    head_hidden: int = 128,
    in_channels: int = 3,
    weights_path: str | None = None,
) -> nn.Module:
    """Construct a binary classifier with a shared head.

    ``weights_path``: ImageNet weights read from a local file (torchvision key
    names) instead of torchvision's download. Every backbone tensor must be
    present: a partial load would leave layers at random initialisation while
    the run reports "pretrained".
    """
    architecture = architecture.lower()
    if architecture not in SUPPORTED:
        raise ValueError(f"architecture must be one of {SUPPORTED}, got {architecture!r}")

    if architecture == "smallcnn":
        return SmallCNN(in_channels, head_hidden, dropout)

    weights = "DEFAULT" if (pretrained and not weights_path) else None

    if architecture == "efficientnet_b0":
        net = models.efficientnet_b0(weights=weights)
        _load_local_weights(net, weights_path if pretrained else None)
        in_f = net.classifier[1].in_features
        net.classifier = ClassifierHead(in_f, head_hidden, dropout)
    elif architecture == "resnet50":
        net = models.resnet50(weights=weights)
        _load_local_weights(net, weights_path if pretrained else None)
        in_f = net.fc.in_features
        net.fc = ClassifierHead(in_f, head_hidden, dropout)
    elif architecture == "vgg16":
        net = models.vgg16(weights=weights)
        _load_local_weights(net, weights_path if pretrained else None)
        # torchvision's VGG pools to 7x7 and flattens 25,088 features, so the
        # "identical GAP head" claimed in the paper would really be a 3.2M-
        # parameter head for VGG only. Pool to 1x1 so every CNN gets GAP ->
        # Dense(128) -> Dropout -> 1, as stated.
        net.avgpool = nn.AdaptiveAvgPool2d(1)
        in_f = net.features[-3].out_channels  # 512
        net.classifier = ClassifierHead(in_f, head_hidden, dropout)

    if in_channels == 1:
        _adapt_first_conv_to_grayscale(net)
    return net


def _load_local_weights(net: nn.Module, path: str | None) -> None:
    """Load a full torchvision state dict; refuse anything incomplete."""
    if not path:
        return
    sd = torch.load(path, map_location="cpu", weights_only=True)
    res = net.load_state_dict(sd, strict=False)
    missing = [k for k in res.missing_keys if not k.endswith("num_batches_tracked")]
    if missing or res.unexpected_keys:
        raise ValueError(f"{path} does not fit {type(net).__name__}: "
                         f"missing {missing[:5]}, unexpected {res.unexpected_keys[:5]}")


def _adapt_first_conv_to_grayscale(net: nn.Module) -> None:
    """Average pretrained RGB stem kernels into a single-channel stem."""
    for m in net.modules():
        if isinstance(m, nn.Conv2d) and m.in_channels == 3:
            w = m.weight.data.mean(dim=1, keepdim=True)
            m.in_channels = 1
            m.weight = nn.Parameter(w)
            return


def get_target_layer(net: nn.Module, architecture: str) -> nn.Module:
    """Last conv feature map used by Grad-CAM."""
    architecture = architecture.lower()
    if architecture == "efficientnet_b0":
        return net.features[-1]
    if architecture == "resnet50":
        return net.layer4[-1]
    if architecture == "vgg16":
        # features[-1] is MaxPool (7x7); features[-2] is the last ReLU (14x14),
        # which gives Grad-CAM double the spatial resolution.
        return net.features[-2]
    if architecture == "smallcnn":
        return net.features[-2]  # ReLU before final pool
    raise ValueError(architecture)


def count_parameters(net: nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in net.parameters())
    trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


def set_backbone_trainable(net: nn.Module, trainable: bool) -> None:
    """Freeze/unfreeze everything except the ClassifierHead (staged fine-tuning)."""
    head_params = set()
    for m in net.modules():
        if isinstance(m, ClassifierHead):
            head_params |= {id(p) for p in m.parameters()}
    for p in net.parameters():
        if id(p) not in head_params:
            p.requires_grad = trainable
