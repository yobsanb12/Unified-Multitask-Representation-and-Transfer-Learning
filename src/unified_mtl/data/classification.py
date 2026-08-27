from __future__ import annotations

from pathlib import Path

import tensorflow as tf

from unified_mtl.config import AugmentationConfig

from .augment import PaperImageAugmenter


def _split_train_validation(
    images: tf.Tensor,
    labels: tf.Tensor,
    validation_fraction: float,
    seed: int,
):
    n = int(images.shape[0])
    val_n = max(1, int(round(n * validation_fraction)))
    indices = tf.random.experimental.stateless_shuffle(
        tf.range(n), seed=tf.constant([seed, seed + 1], dtype=tf.int32)
    )
    val_idx = indices[:val_n]
    train_idx = indices[val_n:]
    return (
        tf.gather(images, train_idx),
        tf.gather(labels, train_idx),
        tf.gather(images, val_idx),
        tf.gather(labels, val_idx),
    )


def build_cifar(
    name: str,
    batch_size: int = 16,
    validation_fraction: float = 0.1,
    seed: int = 42,
    augment: bool = True,
    augmentation: AugmentationConfig | None = None,
):
    name = name.lower()
    if name == "cifar10":
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
        num_classes = 10
    elif name == "cifar100":
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar100.load_data(label_mode="fine")
        num_classes = 100
    else:
        raise ValueError("name must be 'cifar10' or 'cifar100'")

    y_train = y_train.reshape(-1).astype("int32")
    y_test = y_test.reshape(-1).astype("int32")
    x_train, y_train, x_val, y_val = _split_train_validation(
        tf.convert_to_tensor(x_train),
        tf.convert_to_tensor(y_train),
        validation_fraction,
        seed,
    )

    aug = augmentation or AugmentationConfig()
    augmenter = PaperImageAugmenter(
        rotation_degrees=aug.rotation_degrees,
        horizontal_flip=aug.horizontal_flip,
        vertical_flip=aug.vertical_flip,
    )

    def prep_train(image, label):
        image = augmenter(image, training=augment)
        return image, label

    def prep_eval(image, label):
        return tf.cast(image, tf.float32) / 255.0, label

    train = (
        tf.data.Dataset.from_tensor_slices((x_train, y_train))
        .shuffle(min(int(x_train.shape[0]), 20_000), seed=seed, reshuffle_each_iteration=True)
        .map(prep_train, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )
    val = (
        tf.data.Dataset.from_tensor_slices((x_val, y_val))
        .map(prep_eval, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )
    test = (
        tf.data.Dataset.from_tensor_slices((x_test, y_test))
        .map(prep_eval, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )
    return train, val, test, num_classes


def build_image_folder(
    root: str | Path,
    image_size: tuple[int, int],
    batch_size: int = 16,
    validation_fraction: float = 0.1,
    seed: int = 42,
    augmentation: AugmentationConfig | None = None,
):
    """Generic class-folder loader for the OCT/LC25000/COVID/BreakHis extensions."""
    root = Path(root)
    train_ds = tf.keras.utils.image_dataset_from_directory(
        root,
        labels="inferred",
        label_mode="int",
        validation_split=validation_fraction,
        subset="training",
        seed=seed,
        image_size=image_size,
        batch_size=batch_size,
        shuffle=True,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        root,
        labels="inferred",
        label_mode="int",
        validation_split=validation_fraction,
        subset="validation",
        seed=seed,
        image_size=image_size,
        batch_size=batch_size,
        shuffle=False,
    )
    class_names = train_ds.class_names
    aug = augmentation or AugmentationConfig()
    augmenter = PaperImageAugmenter(
        rotation_degrees=aug.rotation_degrees,
        horizontal_flip=aug.horizontal_flip,
        vertical_flip=aug.vertical_flip,
    )
    train_ds = train_ds.map(
        lambda x, y: (augmenter(x, training=True), y),
        num_parallel_calls=tf.data.AUTOTUNE,
    ).prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.map(
        lambda x, y: (tf.cast(x, tf.float32) / 255.0, y),
        num_parallel_calls=tf.data.AUTOTUNE,
    ).prefetch(tf.data.AUTOTUNE)
    return train_ds, val_ds, class_names
