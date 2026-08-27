from __future__ import annotations

import tensorflow as tf


def build_optimizer(learning_rate: float, weight_decay: float, clipnorm: float | None = None):
    """Build AdamW, so that the configured weight decay is applied decoupled."""
    kwargs = {"learning_rate": learning_rate, "weight_decay": weight_decay}
    if clipnorm is not None:
        kwargs["clipnorm"] = clipnorm
    if hasattr(tf.keras.optimizers, "AdamW"):
        return tf.keras.optimizers.AdamW(**kwargs)
    return tf.keras.optimizers.experimental.AdamW(**kwargs)
