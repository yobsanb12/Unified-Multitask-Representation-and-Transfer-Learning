from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import tensorflow as tf

from .positional import PositionalEncoding
from .transformer import TransformerEncoder


@dataclass(frozen=True)
class BackboneSpec:
    constructor: Callable
    preprocess: Callable[[tf.Tensor], tf.Tensor]


def _identity(x: tf.Tensor) -> tf.Tensor:
    return x


def _specs() -> dict[str, BackboneSpec]:
    apps = tf.keras.applications
    return {
        "densenet201": BackboneSpec(apps.DenseNet201, apps.densenet.preprocess_input),
        "densenet169": BackboneSpec(apps.DenseNet169, apps.densenet.preprocess_input),
        "resnet50": BackboneSpec(apps.ResNet50, apps.resnet50.preprocess_input),
        "vgg16": BackboneSpec(apps.VGG16, apps.vgg16.preprocess_input),
        "efficientnetb1": BackboneSpec(apps.EfficientNetB1, apps.efficientnet.preprocess_input),
        "efficientnetb2": BackboneSpec(apps.EfficientNetB2, apps.efficientnet.preprocess_input),
        "mobilenet": BackboneSpec(apps.MobileNet, apps.mobilenet.preprocess_input),
    }


def _optional_spec(name: str) -> BackboneSpec | None:
    apps = tf.keras.applications
    constructor_name = {
        "efficientnetv2b0": "EfficientNetV2B0",
        "efficientnetv2s": "EfficientNetV2S",
        "efficientnetv2l": "EfficientNetV2L",
        "convnextlarge": "ConvNeXtLarge",
    }.get(name)
    if not constructor_name:
        return None
    constructor = getattr(apps, constructor_name, None)
    if constructor is None:
        return None
    # These families preprocess internally and expect [0,255] input.
    return BackboneSpec(constructor, _identity)


def build_backbone(name: str, weights: str | None = "imagenet") -> tuple[tf.keras.Model, Callable]:
    key = name.lower().replace("-", "").replace("_", "")
    specs = _specs()
    spec = specs.get(key) or _optional_spec(key)
    if spec is None:
        supported = sorted(list(specs) + [
            "efficientnetv2b0", "efficientnetv2s", "efficientnetv2l", "convnextlarge"
        ])
        raise ValueError(f"Unsupported backbone '{name}'. Supported: {supported}")

    kwargs = {"include_top": False, "weights": weights, "pooling": None}
    model = spec.constructor(**kwargs)
    return model, spec.preprocess


class ImageEncoder(tf.keras.layers.Layer):
    """CNN backbone -> linear projection -> positional encoding -> Transformer encoder."""

    def __init__(
        self,
        backbone: str,
        backbone_weights: str | None,
        freeze_backbone: bool,
        embed_dim: int,
        encoder_layers: int,
        attention_heads: int,
        ff_dim: int,
        dropout: float,
        use_batch_norm: bool,
        positional_encoding: str,
        max_positions: int,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.backbone, self.preprocess = build_backbone(backbone, backbone_weights)
        self.backbone.trainable = not freeze_backbone
        self.projection = tf.keras.layers.Conv2D(embed_dim, kernel_size=1, padding="same")
        self.position = PositionalEncoding(
            embed_dim, max_positions, positional_encoding, name="image_position"
        )
        self.encoder = TransformerEncoder(
            encoder_layers,
            embed_dim,
            attention_heads,
            ff_dim,
            dropout,
            use_batch_norm,
            name="image_transformer_encoder",
        )

    def call(self, images: tf.Tensor, training: bool = False) -> tf.Tensor:
        images = tf.cast(images, tf.float32)
        # Data pipelines emit [0,1]; Keras preprocessors expect [0,255].
        x = self.preprocess(images * 255.0)
        # Frozen backbones stay in inference mode so their BatchNorm stats do not drift.
        x = self.backbone(x, training=training and self.backbone.trainable)
        x = self.projection(x)
        shape = tf.shape(x)
        x = tf.reshape(x, [shape[0], shape[1] * shape[2], shape[3]])
        x = self.position(x)
        return self.encoder(x, training=training)
