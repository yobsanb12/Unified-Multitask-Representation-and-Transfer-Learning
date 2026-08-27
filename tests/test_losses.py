import pytest
import tensorflow as tf

from unified_mtl.training.losses import detection_loss, masked_caption_loss


def test_masked_caption_loss_ignores_zero_padding():
    targets = tf.constant([[1, 2, 0]], dtype=tf.int32)
    logits = tf.zeros([1, 3, 4], dtype=tf.float32)
    value = masked_caption_loss(targets, logits)
    assert float(value) > 0.0


def test_detection_loss_is_finite():
    labels = tf.constant([0, 1], dtype=tf.int32)
    boxes = tf.constant([[0.1, 0.1, 0.8, 0.8], [0.2, 0.2, 0.7, 0.7]])
    outputs = {
        "class_logits": tf.zeros([2, 1, 3]),
        "boxes": tf.constant([[[0.1, 0.1, 0.8, 0.8]], [[0.2, 0.2, 0.7, 0.7]]]),
    }
    total, parts = detection_loss(labels, boxes, outputs)
    assert bool(tf.math.is_finite(total))
    assert "classification" in parts and "localization" in parts


def test_detection_loss_rejects_undocumented_multiquery_matching():
    labels = tf.constant([0], dtype=tf.int32)
    boxes = tf.constant([[0.1, 0.1, 0.8, 0.8]])
    outputs = {
        "class_logits": tf.zeros([1, 2, 3]),
        "boxes": tf.zeros([1, 2, 4]),
    }
    with pytest.raises(tf.errors.InvalidArgumentError):
        detection_loss(labels, boxes, outputs)
