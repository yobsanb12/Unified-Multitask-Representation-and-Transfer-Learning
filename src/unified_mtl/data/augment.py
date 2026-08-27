from __future__ import annotations

import tensorflow as tf


class PaperImageAugmenter(tf.keras.layers.Layer):
    """Augmentation for tasks without spatial labels.

    Random rotation in [-180, 180] degrees, 50% H/V flips, normalization to [0,1].
    """

    def __init__(
        self,
        rotation_degrees: float = 180.0,
        horizontal_flip: bool = True,
        vertical_flip: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        factor = float(rotation_degrees) / 360.0
        self.rotation = tf.keras.layers.RandomRotation(factor=factor, fill_mode="reflect")
        mode = None
        if horizontal_flip and vertical_flip:
            mode = "horizontal_and_vertical"
        elif horizontal_flip:
            mode = "horizontal"
        elif vertical_flip:
            mode = "vertical"
        self.flip = tf.keras.layers.RandomFlip(mode) if mode else None

    def call(self, image: tf.Tensor, training: bool = False) -> tf.Tensor:
        image = tf.cast(image, tf.float32)
        if training:
            image = self.rotation(image, training=True)
            if self.flip is not None:
                image = self.flip(image, training=True)
        return tf.clip_by_value(image / 255.0, 0.0, 1.0)


def detection_flip(
    image: tf.Tensor,
    box: tf.Tensor,
    horizontal_flip: bool = True,
    vertical_flip: bool = True,
) -> tuple[tf.Tensor, tf.Tensor]:
    """Bbox-safe random H/V flips for normalized xyxy boxes."""
    image = tf.cast(image, tf.float32) / 255.0
    box = tf.cast(box, tf.float32)

    do_h = tf.logical_and(tf.constant(horizontal_flip), tf.random.uniform([]) < 0.5)
    do_v = tf.logical_and(tf.constant(vertical_flip), tf.random.uniform([]) < 0.5)

    def hflip():
        flipped = tf.image.flip_left_right(image)
        x1, y1, x2, y2 = tf.unstack(box)
        return flipped, tf.stack([1.0 - x2, y1, 1.0 - x1, y2])

    def no_h():
        return image, box

    image, box = tf.cond(do_h, hflip, no_h)

    def vflip():
        flipped = tf.image.flip_up_down(image)
        x1, y1, x2, y2 = tf.unstack(box)
        return flipped, tf.stack([x1, 1.0 - y2, x2, 1.0 - y1])

    def no_v():
        return image, box

    return tf.cond(do_v, vflip, no_v)
