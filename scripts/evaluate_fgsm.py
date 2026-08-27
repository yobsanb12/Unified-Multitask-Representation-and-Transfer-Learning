#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import tensorflow as tf

from unified_mtl.adversarial import fgsm_attack
from unified_mtl.config import load_config
from unified_mtl.data.classification import build_cifar, build_image_folder
from unified_mtl.models import ClassificationModel, UnifiedMultitaskModel
from unified_mtl.seed import set_global_seed


def main():
    p = argparse.ArgumentParser(description="Evaluate the FGSM perturbation levels from the paper.")
    p.add_argument("--config", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--dataset", choices=["cifar10", "cifar100"], default=None)
    p.add_argument(
        "--dataset-dir",
        default=None,
        help="Class-folder dataset, e.g. OCT/LC25000/COVID/BreakHis.",
    )
    p.add_argument("--head", default=None)
    p.add_argument("--image-size", type=int, nargs=2, default=(224, 224))
    p.add_argument("--epsilons", nargs="*", type=float, default=[0.1, 0.2, 0.4, 0.6, 0.8])
    args = p.parse_args()

    if (args.dataset is None) == (args.dataset_dir is None):
        raise SystemExit("Specify exactly one of --dataset or --dataset-dir")

    cfg = load_config(args.config)
    set_global_seed(cfg.training.seed)

    if args.dataset:
        _, _, eval_ds, n = build_cifar(
            args.dataset,
            cfg.training.batch_size,
            cfg.training.validation_fraction,
            cfg.training.seed,
            augment=False,
            augmentation=cfg.augmentation,
        )
        head = args.head or args.dataset
        input_size = (32, 32)
    else:
        _, eval_ds, classes = build_image_folder(
            args.dataset_dir,
            tuple(args.image_size),
            cfg.training.batch_size,
            cfg.training.validation_fraction,
            cfg.training.seed,
            augmentation=cfg.augmentation,
        )
        n = len(classes)
        head = args.head or Path(args.dataset_dir).name.lower().replace(" ", "_")
        input_size = tuple(args.image_size)

    cfg.model.classification_heads[head] = n
    cfg.validate()
    unified = UnifiedMultitaskModel(cfg.model)
    model = ClassificationModel(unified, head)
    _ = model(tf.zeros([1, *input_size, 3]))
    model.load_weights(args.weights)

    for eps in [0.0] + list(args.epsilons):
        correct = 0
        total = 0
        for images, labels in eval_ds:
            attack_images = images if eps == 0 else fgsm_attack(model, images, labels, eps)
            pred = tf.argmax(model(attack_images, training=False), axis=-1, output_type=tf.int32)
            labels = tf.cast(tf.reshape(labels, [-1]), tf.int32)
            correct += int(tf.reduce_sum(tf.cast(pred == labels, tf.int32)))
            total += int(tf.size(labels))
        print(f"epsilon={eps:.3f}\taccuracy={correct / max(total, 1):.6f}")


if __name__ == "__main__":
    main()
