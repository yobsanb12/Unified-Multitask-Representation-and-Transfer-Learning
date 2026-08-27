from __future__ import annotations

import tensorflow as tf

_sparse_ce = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True, reduction="none")


def classification_loss(labels: tf.Tensor, logits: tf.Tensor) -> tf.Tensor:
    labels = tf.cast(tf.reshape(labels, [-1]), tf.int32)
    return tf.reduce_mean(_sparse_ce(labels, logits))


def masked_caption_loss(targets: tf.Tensor, logits: tf.Tensor) -> tf.Tensor:
    """Sparse cross-entropy ignoring padding token id 0."""
    targets = tf.cast(targets, tf.int32)
    per_token = _sparse_ce(targets, logits)
    mask = tf.cast(tf.not_equal(targets, 0), per_token.dtype)
    return tf.reduce_sum(per_token * mask) / tf.maximum(tf.reduce_sum(mask), 1.0)


def smooth_l1_loss(y_true: tf.Tensor, y_pred: tf.Tensor, beta: float = 1.0) -> tf.Tensor:
    diff = tf.abs(tf.cast(y_true, tf.float32) - tf.cast(y_pred, tf.float32))
    beta_t = tf.cast(beta, diff.dtype)
    loss = tf.where(diff < beta_t, 0.5 * tf.square(diff) / beta_t, diff - 0.5 * beta_t)
    return tf.reduce_mean(loss)


def detection_loss(
    labels: tf.Tensor,
    boxes: tf.Tensor,
    outputs: dict[str, tf.Tensor],
    class_weight: float = 1.0,
    box_weight: float = 5.0,
) -> tuple[tf.Tensor, dict[str, tf.Tensor]]:
    """Classification + localization loss.

    Caltech-101 gives one target box per image, so the single query is compared
    against it directly.
    """
    tf.debugging.assert_equal(
        tf.shape(outputs["class_logits"])[1],
        1,
        message="This loss supports exactly one detection query.",
    )
    class_logits = outputs["class_logits"][:, 0, :]
    pred_boxes = outputs["boxes"][:, 0, :]
    cls = classification_loss(labels, class_logits)
    loc = smooth_l1_loss(boxes, pred_boxes)
    total = class_weight * cls + box_weight * loc
    return total, {"classification": cls, "localization": loc}
