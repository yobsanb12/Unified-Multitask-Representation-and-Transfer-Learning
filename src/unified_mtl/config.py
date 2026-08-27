from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    backbone: str = "densenet201"
    backbone_weights: str | None = "imagenet"
    freeze_backbone: bool = True
    embed_dim: int = 712
    encoder_layers: int = 8
    decoder_layers: int = 8
    self_attention_heads: int = 4
    cross_attention_heads: int = 1
    ff_dim: int = 256
    head_hidden_dim: int = 512
    dropout: float = 0.2
    use_batch_norm: bool = True
    positional_encoding: str = "sinusoidal"
    max_position_embeddings: int = 1024
    vocab_size: int = 10_000
    sequence_length: int = 100
    detection_queries: int = 1
    detection_classes: int = 101
    classification_heads: dict[str, int] = field(
        default_factory=lambda: {"cifar10": 10, "cifar100": 100}
    )

    def validate(self) -> None:
        if self.embed_dim % self.self_attention_heads != 0:
            raise ValueError(
                "embed_dim must be divisible by self_attention_heads; "
                f"got {self.embed_dim} and {self.self_attention_heads}."
            )
        if self.embed_dim % self.cross_attention_heads != 0:
            raise ValueError(
                "embed_dim must be divisible by cross_attention_heads; "
                f"got {self.embed_dim} and {self.cross_attention_heads}."
            )
        if self.encoder_layers < 1 or self.decoder_layers < 1:
            raise ValueError("encoder_layers and decoder_layers must be >= 1")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.positional_encoding not in {"sinusoidal", "learned"}:
            raise ValueError("positional_encoding must be 'sinusoidal' or 'learned'")
        if self.sequence_length < 2:
            raise ValueError("sequence_length must be >= 2")


@dataclass
class TrainingConfig:
    learning_rate: float = 3e-5
    weight_decay: float = 1e-4
    batch_size: int = 16
    epochs: int = 50
    seed: int = 42
    validation_fraction: float = 0.1
    early_stopping_patience: int = 8
    clipnorm: float | None = None


@dataclass
class AugmentationConfig:
    rotation_degrees: float = 180.0
    horizontal_flip: bool = True
    vertical_flip: bool = True


@dataclass
class ExperimentConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)

    def validate(self) -> None:
        self.model.validate()
        if self.training.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if self.training.epochs < 1:
            raise ValueError("epochs must be >= 1")
        if not 0.0 < self.training.validation_fraction < 1.0:
            raise ValueError("validation_fraction must be in (0, 1)")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _merge_dataclass(instance: Any, values: dict[str, Any]) -> Any:
    allowed = set(instance.__dataclass_fields__.keys())
    unknown = set(values) - allowed
    if unknown:
        raise KeyError(f"Unknown config keys for {type(instance).__name__}: {sorted(unknown)}")
    for key, value in values.items():
        setattr(instance, key, value)
    return instance


def load_config(path: str | Path) -> ExperimentConfig:
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}

    cfg = ExperimentConfig()
    if "model" in raw:
        _merge_dataclass(cfg.model, raw["model"] or {})
    if "training" in raw:
        _merge_dataclass(cfg.training, raw["training"] or {})
    if "augmentation" in raw:
        _merge_dataclass(cfg.augmentation, raw["augmentation"] or {})

    unknown = set(raw) - {"model", "training", "augmentation"}
    if unknown:
        raise KeyError(f"Unknown top-level config keys: {sorted(unknown)}")
    cfg.validate()
    return cfg


def save_config(config: ExperimentConfig, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config.to_dict(), handle, sort_keys=False)
