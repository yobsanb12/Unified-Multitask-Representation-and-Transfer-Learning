#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import tensorflow as tf

from unified_mtl.config import load_config, save_config
from unified_mtl.data.classification import build_cifar, build_image_folder
from unified_mtl.models import ClassificationModel, UnifiedMultitaskModel
from unified_mtl.seed import set_global_seed
from unified_mtl.training.callbacks import standard_callbacks
from unified_mtl.training.optim import build_optimizer
from unified_mtl.utils.io import ensure_dir, save_json


def parse_args():
    p = argparse.ArgumentParser(description="Train a classification head on the unified model.")
    p.add_argument("--config", default="configs/paper.yaml")
    p.add_argument("--dataset", choices=["cifar10", "cifar100"], default=None)
    p.add_argument(
        "--dataset-dir",
        default=None,
        help="Class-folder dataset for OCT/LC25000/COVID/BreakHis-style extensions.",
    )
    p.add_argument("--head", default=None, help="Classification head name. Defaults to dataset name.")
    p.add_argument("--image-size", type=int, nargs=2, default=(224, 224))
    p.add_argument("--output", default="runs/classification")
    p.add_argument("--epochs", type=int, default=None, help="Override the config epoch count.")
    p.add_argument("--skip-mismatch", action="store_true", help="Allow partial weight loading for transfer to a changed task head.")
    p.add_argument("--weights", default=None, help="Optional existing .weights.h5 to continue fine-tuning.")
    return p.parse_args()


def main():
    args = parse_args()
    if (args.dataset is None) == (args.dataset_dir is None):
        raise SystemExit("Specify exactly one of --dataset or --dataset-dir")

    cfg = load_config(args.config)
    set_global_seed(cfg.training.seed)
    output = ensure_dir(args.output)
    if args.epochs is not None:
        if args.epochs < 1:
            raise SystemExit("--epochs must be >= 1")
        cfg.training.epochs = args.epochs

    if args.dataset:
        train_ds, val_ds, test_ds, num_classes = build_cifar(
            args.dataset,
            cfg.training.batch_size,
            cfg.training.validation_fraction,
            cfg.training.seed,
            augmentation=cfg.augmentation,
        )
        head = args.head or args.dataset
        cfg.model.classification_heads[head] = num_classes
        class_names = [str(i) for i in range(num_classes)]
    else:
        train_ds, val_ds, class_names = build_image_folder(
            args.dataset_dir,
            tuple(args.image_size),
            cfg.training.batch_size,
            cfg.training.validation_fraction,
            cfg.training.seed,
            augmentation=cfg.augmentation,
        )
        test_ds = val_ds
        head = args.head or Path(args.dataset_dir).name.lower().replace(" ", "_")
        cfg.model.classification_heads[head] = len(class_names)

    cfg.validate()
    unified = UnifiedMultitaskModel(cfg.model, name="unified_multitask_model")
    model = ClassificationModel(unified, head=head, name=f"classification_{head}")
    # Build before loading weights.
    dummy = tf.zeros([1, *tuple(args.image_size), 3], tf.float32)
    if args.dataset:
        dummy = tf.zeros([1, 32, 32, 3], tf.float32)
    _ = model(dummy, training=False)
    if args.weights:
        model.load_weights(args.weights, skip_mismatch=args.skip_mismatch)

    optimizer = build_optimizer(
        cfg.training.learning_rate, cfg.training.weight_decay, cfg.training.clipnorm
    )
    model.compile(
        optimizer=optimizer,
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=[
            tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy"),
            tf.keras.metrics.SparseTopKCategoricalAccuracy(k=min(5, len(class_names)), name="top5_accuracy"),
        ],
    )
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=cfg.training.epochs,
        callbacks=standard_callbacks(output, patience=None),
    )
    model.save_weights(output / "final.weights.h5")
    save_config(cfg, output / "resolved_config.yaml")
    save_json({"classes": class_names, "head": head}, output / "classes.json")
    metrics = model.evaluate(test_ds, return_dict=True)
    save_json({k: float(v) for k, v in metrics.items()}, output / "evaluation.json")
    print(metrics)


if __name__ == "__main__":
    main()
