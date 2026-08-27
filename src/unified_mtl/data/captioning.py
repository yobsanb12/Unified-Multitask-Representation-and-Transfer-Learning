from __future__ import annotations

import csv
import random
import re
import string
from dataclasses import dataclass
from pathlib import Path

import tensorflow as tf

from unified_mtl.config import AugmentationConfig

from .augment import PaperImageAugmenter


@dataclass(frozen=True)
class CaptionRecord:
    image: str
    caption: str


def normalize_caption_text(caption: str) -> str:
    """Match Keras ``lower_and_strip_punctuation`` for metric/reference text."""
    caption = caption.strip().lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\s+", " ", caption).strip()


def _clean_caption(caption: str) -> str:
    caption = normalize_caption_text(caption)
    return f"startseq {caption} endseq"


def read_caption_file(path: str | Path) -> list[CaptionRecord]:
    """Read Flickr8k token files, CSVs, and pipe-separated Flickr30k results.csv."""
    path = Path(path)
    records: list[CaptionRecord] = []
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return records

    if "\t" in lines[0] and "#" in lines[0].split("\t", 1)[0]:
        for line in lines:
            left, caption = line.split("\t", 1)
            image = left.split("#", 1)[0]
            records.append(CaptionRecord(image, _clean_caption(caption)))
        return records

    delimiter = "|" if "|" in lines[0] else ","
    reader = csv.DictReader(lines, delimiter=delimiter)
    for row in reader:
        lowered = {str(k).strip().lower(): (v or "").strip() for k, v in row.items()}
        image = (
            lowered.get("image")
            or lowered.get("image_name")
            or lowered.get("filename")
        )
        caption = lowered.get("caption") or lowered.get("comment") or lowered.get("sentence")
        if image and caption:
            records.append(CaptionRecord(image, _clean_caption(caption)))
    if not records:
        raise ValueError(
            f"Could not infer caption columns in {path}. See the README for supported formats."
        )
    return records


def build_text_vectorizer(
    records: list[CaptionRecord],
    vocab_size: int = 10_000,
    sequence_length: int = 100,
) -> tf.keras.layers.TextVectorization:
    vectorizer = tf.keras.layers.TextVectorization(
        max_tokens=vocab_size,
        standardize="lower_and_strip_punctuation",
        split="whitespace",
        output_mode="int",
        output_sequence_length=sequence_length,
    )
    vectorizer.adapt(tf.data.Dataset.from_tensor_slices([r.caption for r in records]).batch(256))
    return vectorizer


def save_vocabulary(vectorizer: tf.keras.layers.TextVectorization, path: str | Path) -> None:
    Path(path).write_text("\n".join(vectorizer.get_vocabulary()), encoding="utf-8")


def load_vocabulary(
    path: str | Path,
    vocab_size: int = 10_000,
    sequence_length: int = 100,
) -> tf.keras.layers.TextVectorization:
    vocab = Path(path).read_text(encoding="utf-8").splitlines()
    # Drop the mask/OOV entries saved by get_vocabulary(); Keras re-adds them.
    user_vocab = vocab
    if len(vocab) >= 2 and vocab[0] == "" and vocab[1] == "[UNK]":
        user_vocab = vocab[2:]
    return tf.keras.layers.TextVectorization(
        max_tokens=max(vocab_size, len(user_vocab) + 2),
        standardize="lower_and_strip_punctuation",
        split="whitespace",
        output_mode="int",
        output_sequence_length=sequence_length,
        vocabulary=user_vocab,
    )


def split_caption_records(
    records: list[CaptionRecord], validation_fraction: float = 0.1, seed: int = 42
) -> tuple[list[CaptionRecord], list[CaptionRecord]]:
    # Split by image, not caption, to prevent leakage of the same image.
    images = sorted({r.image for r in records})
    rng = random.Random(seed)
    rng.shuffle(images)
    val_n = max(1, int(round(len(images) * validation_fraction)))
    val_images = set(images[:val_n])
    train = [r for r in records if r.image not in val_images]
    val = [r for r in records if r.image in val_images]
    return train, val


def build_caption_dataset(
    records: list[CaptionRecord],
    image_dir: str | Path,
    vectorizer: tf.keras.layers.TextVectorization,
    image_size: tuple[int, int] = (299, 299),
    batch_size: int = 16,
    training: bool = True,
    seed: int = 42,
    augmentation: AugmentationConfig | None = None,
):
    image_dir = Path(image_dir)
    paths = [str(image_dir / r.image) for r in records]
    captions = [r.caption for r in records]
    aug = augmentation or AugmentationConfig()
    augmenter = PaperImageAugmenter(
        rotation_degrees=aug.rotation_degrees,
        horizontal_flip=aug.horizontal_flip,
        vertical_flip=aug.vertical_flip,
    )

    ds = tf.data.Dataset.from_tensor_slices((paths, captions))
    if training:
        ds = ds.shuffle(min(len(records), 20_000), seed=seed, reshuffle_each_iteration=True)

    def load_item(path, caption):
        image = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
        image = tf.image.resize(image, image_size)
        if training:
            image = augmenter(image, training=True)
        else:
            image = tf.cast(image, tf.float32) / 255.0
        tokens = vectorizer(caption)
        inputs = tokens[:-1]
        targets = tokens[1:]
        return (image, inputs), targets

    return (
        ds.map(load_item, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )
