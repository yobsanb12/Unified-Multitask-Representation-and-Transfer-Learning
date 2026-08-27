from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tensorflow as tf
from scipy.io import loadmat

from unified_mtl.config import AugmentationConfig

from .augment import detection_flip


@dataclass(frozen=True)
class DetectionRecord:
    image_path: str
    label: int
    box_xyxy: tuple[float, float, float, float]


def load_caltech101_records(root: str | Path) -> tuple[list[DetectionRecord], list[str]]:
    """Load Caltech-101 images and official .mat boxes.

    Layout: root/101_ObjectCategories/<category>/image_NNNN.jpg and
    root/Annotations/<category>/annotation_NNNN.mat
    """
    root = Path(root)
    image_root = root / "101_ObjectCategories"
    ann_root = root / "Annotations"
    if not image_root.exists() or not ann_root.exists():
        raise FileNotFoundError(
            "Expected '101_ObjectCategories' and 'Annotations' under the Caltech-101 root."
        )

    categories = sorted(
        p.name for p in image_root.iterdir() if p.is_dir() and p.name != "BACKGROUND_Google"
    )
    category_to_id = {name: i for i, name in enumerate(categories)}
    records: list[DetectionRecord] = []

    from PIL import Image

    # The annotation archive uses historical directory names for a few categories.
    annotation_aliases = {
        "airplanes": "Airplanes_Side_2",
        "Faces": "Faces_2",
        "Faces_easy": "Faces_3",
        "Motorbikes": "Motorbikes_16",
    }

    def resolve_annotation_dir(category: str) -> Path | None:
        exact = ann_root / category
        if exact.exists():
            return exact
        alias = annotation_aliases.get(category)
        if alias and (ann_root / alias).exists():
            return ann_root / alias

        # Mirrors sometimes rename directories: accept a normalized match only
        # when it is unique.
        normalized = re.sub(r"[^a-z0-9]", "", category.lower())
        candidates = []
        for path in ann_root.iterdir():
            if not path.is_dir():
                continue
            candidate = re.sub(r"[^a-z0-9]", "", path.name.lower())
            if (
                candidate == normalized
                or candidate.startswith(normalized)
                or normalized.startswith(candidate)
            ):
                candidates.append(path)
        return candidates[0] if len(candidates) == 1 else None

    for category in categories:
        image_dir = image_root / category
        annotation_dir = resolve_annotation_dir(category)
        if annotation_dir is None:
            continue
        for image_path in sorted(image_dir.glob("image_*.jpg")):
            number = image_path.stem.split("_")[-1]
            ann_path = annotation_dir / f"annotation_{number}.mat"
            if not ann_path.exists():
                continue
            mat = loadmat(ann_path)
            if "box_coord" not in mat:
                continue
            # Caltech-101 stores [y_min, y_max, x_min, x_max].
            y1, y2, x1, x2 = [float(v) for v in np.asarray(mat["box_coord"]).reshape(-1)[:4]]
            with Image.open(image_path) as image:
                width, height = image.size
            box = (
                np.clip(x1 / width, 0.0, 1.0),
                np.clip(y1 / height, 0.0, 1.0),
                np.clip(x2 / width, 0.0, 1.0),
                np.clip(y2 / height, 0.0, 1.0),
            )
            records.append(DetectionRecord(str(image_path), category_to_id[category], box))
    if not records:
        raise RuntimeError("No Caltech-101 detection records were found. Check dataset layout.")
    return records, categories


def split_detection_records(
    records: list[DetectionRecord], validation_fraction: float = 0.1, seed: int = 42
) -> tuple[list[DetectionRecord], list[DetectionRecord]]:
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(records))
    val_n = max(1, int(round(len(records) * validation_fraction)))
    val_ids = set(indices[:val_n].tolist())
    train = [r for i, r in enumerate(records) if i not in val_ids]
    val = [r for i, r in enumerate(records) if i in val_ids]
    return train, val


def build_detection_dataset(
    records: list[DetectionRecord],
    image_size: tuple[int, int] = (224, 224),
    batch_size: int = 16,
    training: bool = True,
    seed: int = 42,
    augmentation: AugmentationConfig | None = None,
):
    aug = augmentation or AugmentationConfig()
    paths = [r.image_path for r in records]
    labels = [r.label for r in records]
    boxes = [r.box_xyxy for r in records]
    ds = tf.data.Dataset.from_tensor_slices((paths, labels, boxes))
    if training:
        ds = ds.shuffle(min(len(records), 10_000), seed=seed, reshuffle_each_iteration=True)

    def load_item(path, label, box):
        image = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
        image = tf.image.resize(image, image_size)
        if training:
            image, box = detection_flip(
                image,
                box,
                horizontal_flip=aug.horizontal_flip,
                vertical_flip=aug.vertical_flip,
            )
        else:
            image = tf.cast(image, tf.float32) / 255.0
        target = {"labels": tf.cast(label, tf.int32), "boxes": tf.cast(box, tf.float32)}
        return image, target

    return (
        ds.map(load_item, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )
