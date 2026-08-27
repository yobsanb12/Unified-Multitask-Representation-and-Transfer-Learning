from __future__ import annotations

import tensorflow as tf

from .fgsm import fgsm_attack


@tf.function
def adversarial_training_step(
    model,
    optimizer,
    images: tf.Tensor,
    labels: tf.Tensor,
    epsilon: float = 0.1,
    clean_weight: float = 0.5,
) -> dict[str, tf.Tensor]:
    """FGSM adversarial fine-tuning: train on a mix of clean and perturbed batches."""
    labels = tf.cast(tf.reshape(labels, [-1]), tf.int32)
    adv_images = fgsm_attack(model, images, labels, epsilon)
    with tf.GradientTape() as tape:
        clean_logits = model(images, training=True)
        adv_logits = model(adv_images, training=True)
        clean_loss = tf.reduce_mean(
            tf.keras.losses.sparse_categorical_crossentropy(labels, clean_logits, from_logits=True)
        )
        adv_loss = tf.reduce_mean(
            tf.keras.losses.sparse_categorical_crossentropy(labels, adv_logits, from_logits=True)
        )
        loss = clean_weight * clean_loss + (1.0 - clean_weight) * adv_loss
        if model.losses:
            loss += tf.add_n(model.losses)
    grads = tape.gradient(loss, model.trainable_variables)
    pairs = [(g, v) for g, v in zip(grads, model.trainable_variables, strict=True) if g is not None]
    optimizer.apply_gradients(pairs)
    return {"loss": loss, "clean_loss": clean_loss, "adversarial_loss": adv_loss}
