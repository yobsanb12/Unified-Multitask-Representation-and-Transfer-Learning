#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import tensorflow as tf

from unified_mtl.adversarial import adversarial_training_step
from unified_mtl.config import load_config
from unified_mtl.data.classification import build_cifar, build_image_folder
from unified_mtl.models import ClassificationModel, UnifiedMultitaskModel
from unified_mtl.seed import set_global_seed
from unified_mtl.training.optim import build_optimizer


def main():
    p = argparse.ArgumentParser(description="FGSM adversarial fine-tuning baseline.")
    p.add_argument("--config", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--skip-mismatch", action="store_true")
    p.add_argument("--dataset", choices=["cifar10", "cifar100"], default=None)
    p.add_argument(
        "--dataset-dir",
        default=None,
        help="Class-folder dataset, e.g. OCT/LC25000/COVID/BreakHis.",
    )
    p.add_argument("--head", default=None)
    p.add_argument("--image-size", type=int, nargs=2, default=(224, 224))
    p.add_argument("--output", required=True)
    p.add_argument("--epsilon", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=5)
    args = p.parse_args()

    if (args.dataset is None) == (args.dataset_dir is None):
        raise SystemExit("Specify exactly one of --dataset or --dataset-dir")

    cfg = load_config(args.config)
    set_global_seed(cfg.training.seed)

    if args.dataset:
        train_ds, _, _, n = build_cifar(
            args.dataset,
            cfg.training.batch_size,
            cfg.training.validation_fraction,
            cfg.training.seed,
            augmentation=cfg.augmentation,
        )
        head = args.head or args.dataset
        input_size = (32, 32)
    else:
        train_ds, _, classes = build_image_folder(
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
    model.load_weights(args.weights, skip_mismatch=args.skip_mismatch)
    optimizer = build_optimizer(
        cfg.training.learning_rate, cfg.training.weight_decay, cfg.training.clipnorm
    )

    for epoch in range(args.epochs):
        metric = tf.keras.metrics.Mean()
        for images, labels in train_ds:
            result = adversarial_training_step(model, optimizer, images, labels, args.epsilon)
            metric.update_state(result["loss"])
        print(f"epoch={epoch + 1} loss={float(metric.result()):.6f}")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    model.save_weights(args.output)


if __name__ == "__main__":
    main()
