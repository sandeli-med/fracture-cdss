"""Typed configuration loading with validation."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    name: str = "fracatlas"
    root: str = "data/FracAtlas"
    image_size: int = 224
    val_fraction: float = 0.15
    test_fraction: float = 0.15
    # Guards against multi-view leakage when a dataset has several images
    # per patient/study. Set to None only if every row is independent.
    group_column: str | None = "patient_id"


@dataclass
class ModelConfig:
    architecture: str = "efficientnet_b0"
    pretrained: bool = True
    dropout: float = 0.5
    head_hidden: int = 128
    in_channels: int = 3  # ImageNet stems expect 3ch; grayscale is replicated
    # Local file of ImageNet weights in torchvision key names, used instead of
    # torchvision's download when that server cannot be reached. None: download.
    weights_path: str | None = None


@dataclass
class TrainConfig:
    epochs: int = 50
    batch_size: int = 32
    lr: float = 1e-4
    weight_decay: float = 1e-4
    optimizer: str = "adam"
    head_only_epochs: int = 10
    early_stopping_patience: int = 8
    # FracAtlas is ~17.6% positive; unweighted BCE drifts to the majority class.
    use_class_weights: bool = True
    num_workers: int = 2
    amp: bool = True


@dataclass
class EvalConfig:
    # Threshold is SELECTED ON VALIDATION, never on test. Reporting a
    # test-tuned threshold is a common and serious leakage error.
    threshold_strategy: str = "youden"  # youden | f1 | fixed
    fixed_threshold: float = 0.5
    bootstrap_n: int = 2000
    bootstrap_ci: float = 0.95


@dataclass
class Config:
    seed: int = 42
    output_dir: str = "results"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_config(path: str | Path) -> Config:
    """Load YAML into a validated Config. Unknown keys raise loudly."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with open(path) as f:
        raw = yaml.safe_load(f) or {}

    def build(cls, data):
        valid = set(cls.__dataclass_fields__)
        unknown = set(data) - valid
        if unknown:
            raise ValueError(f"Unknown keys for {cls.__name__}: {sorted(unknown)}")
        return cls(**data)

    cfg = Config(
        seed=raw.get("seed", 42),
        output_dir=raw.get("output_dir", "results"),
        data=build(DataConfig, raw.get("data", {})),
        model=build(ModelConfig, raw.get("model", {})),
        train=build(TrainConfig, raw.get("train", {})),
        eval=build(EvalConfig, raw.get("eval", {})),
    )
    if not 0 < cfg.data.val_fraction < 1:
        raise ValueError("val_fraction must be in (0,1)")
    if cfg.data.val_fraction + cfg.data.test_fraction >= 1:
        raise ValueError("val+test fractions must leave training data")
    return cfg
