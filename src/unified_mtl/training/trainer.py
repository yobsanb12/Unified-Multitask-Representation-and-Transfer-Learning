from __future__ import annotations

import tensorflow as tf

from .losses import detection_loss
from .metrics import detection_mean_iou


class MaskedTokenAccuracy(tf.keras.metrics.Metric):
    def __init__(self, name: str = "masked_accuracy", **kwargs) -> None:
        super().__init__(name=name, **kwargs)
        self.correct = self.add_weight(name="correct", initializer="zeros")
        self.count = self.add_weight(name="count", initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_true = tf.cast(y_true, tf.int64)
        pred = tf.argmax(y_pred, axis=-1, output_type=tf.int64)
        mask = tf.not_equal(y_true, 0)
        correct = tf.logical_and(mask, tf.equal(y_true, pred))
        self.correct.assign_add(tf.reduce_sum(tf.cast(correct, tf.float32)))
        self.count.assign_add(tf.reduce_sum(tf.cast(mask, tf.float32)))

    def result(self):
        return self.correct / tf.maximum(self.count, 1.0)

    def reset_state(self):
        self.correct.assign(0.0)
        self.count.assign(0.0)


class SingleObjectDetectionTrainer(tf.keras.Model):
    """Keras trainer for the one-box-per-image Caltech-101 setting."""

    def __init__(self, detector: tf.keras.Model, box_loss_weight: float = 5.0, **kwargs) -> None:
        super().__init__(**kwargs)
        self.detector = detector
        self.box_loss_weight = box_loss_weight
        self.loss_tracker = tf.keras.metrics.Mean(name="loss")
        self.cls_loss_tracker = tf.keras.metrics.Mean(name="classification_loss")
        self.box_loss_tracker = tf.keras.metrics.Mean(name="localization_loss")
        self.iou_tracker = tf.keras.metrics.Mean(name="iou")
        self.acc_tracker = tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")

    @property
    def metrics(self):
        return [
            self.loss_tracker,
            self.cls_loss_tracker,
            self.box_loss_tracker,
            self.iou_tracker,
            self.acc_tracker,
        ]

    def call(self, images, training=False):
        return self.detector(images, training=training)

    def _loss(self, targets, outputs):
        total, parts = detection_loss(
            targets["labels"],
            targets["boxes"],
            outputs,
            box_weight=self.box_loss_weight,
        )
        if self.detector.losses:
            total += tf.add_n(self.detector.losses)
        return total, parts

    def train_step(self, data):
        images, targets = data
        with tf.GradientTape() as tape:
            outputs = self.detector(images, training=True)
            total, parts = self._loss(targets, outputs)
        grads = tape.gradient(total, self.detector.trainable_variables)
        pairs = [(g, v) for g, v in zip(grads, self.detector.trainable_variables, strict=True) if g is not None]
        self.optimizer.apply_gradients(pairs)
        self._update_metrics(targets, outputs, total, parts)
        return {m.name: m.result() for m in self.metrics}

    def test_step(self, data):
        images, targets = data
        outputs = self.detector(images, training=False)
        total, parts = self._loss(targets, outputs)
        self._update_metrics(targets, outputs, total, parts)
        return {m.name: m.result() for m in self.metrics}

    def _update_metrics(self, targets, outputs, total, parts):
        self.loss_tracker.update_state(total)
        self.cls_loss_tracker.update_state(parts["classification"])
        self.box_loss_tracker.update_state(parts["localization"])
        self.iou_tracker.update_state(detection_mean_iou(targets["boxes"], outputs))
        self.acc_tracker.update_state(
            targets["labels"], outputs["class_logits"][:, 0, :]
        )
