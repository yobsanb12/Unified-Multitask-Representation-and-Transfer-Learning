import pytest
import tensorflow as tf

from unified_mtl.training.metrics import (
    bleu4,
    box_iou_xyxy,
    cider_cosine,
    rouge1_recall,
)


def test_box_iou_identity():
    box = tf.constant([[0.1, 0.2, 0.8, 0.9]], dtype=tf.float32)
    assert float(box_iou_xyxy(box, box)[0]) == pytest.approx(1.0)


def test_text_metrics_perfect_match():
    text = "a cat sits on the mat"
    refs = [text]
    assert bleu4(text, refs) == pytest.approx(1.0)
    assert rouge1_recall(text, refs) == pytest.approx(1.0)
    assert cider_cosine(text, refs) == pytest.approx(1.0)
