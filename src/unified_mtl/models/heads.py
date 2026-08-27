from __future__ import annotations

import tensorflow as tf


class ClassificationHead(tf.keras.layers.Layer):
    def __init__(self, num_classes: int, hidden_dim: int, dropout: float, **kwargs) -> None:
        super().__init__(**kwargs)
        self.net = tf.keras.Sequential(
            [
                tf.keras.layers.Dense(hidden_dim, activation="gelu"),
                tf.keras.layers.Dropout(dropout),
                tf.keras.layers.Dense(num_classes),
            ]
        )

    def call(self, decoded: tf.Tensor, training: bool = False) -> tf.Tensor:
        return self.net(decoded[:, 0, :], training=training)


class DetectionHead(tf.keras.layers.Layer):
    """Class logits plus normalized xyxy boxes, one box per query."""

    def __init__(self, num_classes: int, hidden_dim: int, dropout: float, **kwargs) -> None:
        super().__init__(**kwargs)
        self.classifier = tf.keras.Sequential(
            [
                tf.keras.layers.Dense(hidden_dim, activation="gelu"),
                tf.keras.layers.Dropout(dropout),
                tf.keras.layers.Dense(num_classes),
            ]
        )
        self.box_regressor = tf.keras.Sequential(
            [
                tf.keras.layers.Dense(hidden_dim, activation="gelu"),
                tf.keras.layers.Dense(4, activation="sigmoid"),
            ]
        )

    def call(self, decoded: tf.Tensor, training: bool = False) -> dict[str, tf.Tensor]:
        logits = self.classifier(decoded, training=training)
        raw_box = self.box_regressor(decoded, training=training)
        x1 = tf.minimum(raw_box[..., 0], raw_box[..., 2])
        y1 = tf.minimum(raw_box[..., 1], raw_box[..., 3])
        x2 = tf.maximum(raw_box[..., 0], raw_box[..., 2])
        y2 = tf.maximum(raw_box[..., 1], raw_box[..., 3])
        boxes = tf.stack([x1, y1, x2, y2], axis=-1)
        return {"class_logits": logits, "boxes": boxes}


class CaptionHead(tf.keras.layers.Layer):
    def __init__(self, vocab_size: int, **kwargs) -> None:
        super().__init__(**kwargs)
        self.projection = tf.keras.layers.Dense(vocab_size)

    def call(self, decoded: tf.Tensor) -> tf.Tensor:
        return self.projection(decoded)
