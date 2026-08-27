from __future__ import annotations

import tensorflow as tf


def sinusoidal_encoding(length: int, dim: int) -> tf.Tensor:
    """Create the standard fixed sinusoidal positional encoding."""
    positions = tf.cast(tf.range(length)[:, tf.newaxis], tf.float32)
    dims = tf.cast(tf.range(dim)[tf.newaxis, :], tf.float32)
    angle_rates = tf.pow(10_000.0, -(2.0 * tf.floor(dims / 2.0)) / float(dim))
    angles = positions * angle_rates
    even_mask = tf.cast(tf.range(dim) % 2 == 0, tf.float32)[tf.newaxis, :]
    enc = tf.sin(angles) * even_mask + tf.cos(angles) * (1.0 - even_mask)
    return enc[tf.newaxis, ...]


class PositionalEncoding(tf.keras.layers.Layer):
    """Sinusoidal or learned position encoding for sequence tensors [B, N, D]."""

    def __init__(
        self,
        dim: int,
        max_length: int = 1024,
        mode: str = "sinusoidal",
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        if mode not in {"sinusoidal", "learned"}:
            raise ValueError("mode must be 'sinusoidal' or 'learned'")
        self.dim = dim
        self.max_length = max_length
        self.mode = mode
        if mode == "learned":
            self.embedding = tf.keras.layers.Embedding(max_length, dim)
        else:
            self.embedding = None
            self._fixed = sinusoidal_encoding(max_length, dim)

    def call(self, x: tf.Tensor) -> tf.Tensor:
        seq_len = tf.shape(x)[1]
        if self.mode == "learned":
            positions = tf.range(seq_len)
            pos = self.embedding(positions)[tf.newaxis, ...]
        else:
            pos = self._fixed[:, :seq_len, :]
        return x + tf.cast(pos, x.dtype)

    def get_config(self) -> dict:
        config = super().get_config()
        config.update(
            {"dim": self.dim, "max_length": self.max_length, "mode": self.mode}
        )
        return config
