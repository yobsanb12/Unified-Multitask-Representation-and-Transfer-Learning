from __future__ import annotations

import tensorflow as tf


@tf.function
def fgsm_attack(model, images: tf.Tensor, labels: tf.Tensor, epsilon: float) -> tf.Tensor:
    """FGSM attack for images normalized to [0,1]."""
    images = tf.cast(images, tf.float32)
    labels = tf.cast(tf.reshape(labels, [-1]), tf.int32)
    with tf.GradientTape() as tape:
        tape.watch(images)
        logits = model(images, training=False)
        loss = tf.reduce_mean(
            tf.keras.losses.sparse_categorical_crossentropy(labels, logits, from_logits=True)
        )
    gradient = tape.gradient(loss, images)
    perturbed = images + tf.cast(epsilon, images.dtype) * tf.sign(gradient)
    return tf.clip_by_value(perturbed, 0.0, 1.0)
