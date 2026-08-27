#!/usr/bin/env python3
from __future__ import annotations

import argparse

import tensorflow as tf

from unified_mtl.config import load_config, save_config
from unified_mtl.data.detection import (
    build_detection_dataset,
    load_caltech101_records,
    split_detection_records,
)
from unified_mtl.models import DetectionModel, UnifiedMultitaskModel
from unified_mtl.seed import set_global_seed
from unified_mtl.training.callbacks import BestNestedModelWeights
from unified_mtl.training.optim import build_optimizer
from unified_mtl.training.trainer import SingleObjectDetectionTrainer
from unified_mtl.utils.io import ensure_dir, save_json


def parse_args():
    p = argparse.ArgumentParser(description="Train Caltech-101 object detection.")
    p.add_argument("--config", default="configs/paper.yaml")
    p.add_argument("--root", required=True, help="Caltech-101 root containing images and Annotations.")
    p.add_argument("--output", default="runs/caltech101_detection")
    p.add_argument("--weights", default=None)
    p.add_argument("--skip-mismatch", action="store_true")
    p.add_argument("--epochs", type=int, default=None, help="Override the config epoch count.")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    set_global_seed(cfg.training.seed)
    output = ensure_dir(args.output)
    if args.epochs is not None:
        if args.epochs < 1:
            raise SystemExit("--epochs must be >= 1")
        cfg.training.epochs = args.epochs

    records, categories = load_caltech101_records(args.root)
    train_records, val_records = split_detection_records(
        records, cfg.training.validation_fraction, cfg.training.seed
    )
    cfg.model.detection_classes = len(categories)
    cfg.model.detection_queries = 1
    cfg.validate()

    train_ds = build_detection_dataset(
        train_records,
        (224, 224),
        cfg.training.batch_size,
        True,
        cfg.training.seed,
        augmentation=cfg.augmentation,
    )
    val_ds = build_detection_dataset(
        val_records,
        (224, 224),
        cfg.training.batch_size,
        False,
        cfg.training.seed,
        augmentation=cfg.augmentation,
    )

    unified = UnifiedMultitaskModel(cfg.model, name="unified_multitask_model")
    detector = DetectionModel(unified, name="caltech101_detector")
    _ = detector(tf.zeros([1, 224, 224, 3]), training=False)
    if args.weights:
        detector.load_weights(args.weights, skip_mismatch=args.skip_mismatch)

    trainer = SingleObjectDetectionTrainer(detector)
    trainer.compile(
        optimizer=build_optimizer(
            cfg.training.learning_rate, cfg.training.weight_decay, cfg.training.clipnorm
        )
    )
    callbacks = [
        BestNestedModelWeights(
            detector,
            output / "best.weights.h5",
            monitor="val_iou",
            mode="max",
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_iou",
            mode="max",
            patience=cfg.training.early_stopping_patience,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.CSVLogger(str(output / "history.csv")),
    ]
    trainer.fit(train_ds, validation_data=val_ds, epochs=cfg.training.epochs, callbacks=callbacks)
    detector.save_weights(output / "final.weights.h5")
    save_config(cfg, output / "resolved_config.yaml")
    save_json({"classes": categories}, output / "classes.json")
    metrics = trainer.evaluate(val_ds, return_dict=True)
    save_json({k: float(v) for k, v in metrics.items()}, output / "evaluation.json")
    print(metrics)


if __name__ == "__main__":
    main()
