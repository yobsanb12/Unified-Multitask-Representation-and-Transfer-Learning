#!/usr/bin/env python3
"""Round-robin joint training across the supplied tasks.

Every task updates the shared encoders, decoder and task queries plus its own head.
"""
from __future__ import annotations

import argparse
import itertools

import tensorflow as tf

from unified_mtl.config import load_config, save_config
from unified_mtl.data.captioning import (
    build_caption_dataset,
    build_text_vectorizer,
    read_caption_file,
    save_vocabulary,
    split_caption_records,
)
from unified_mtl.data.classification import build_cifar
from unified_mtl.data.detection import (
    build_detection_dataset,
    load_caltech101_records,
    split_detection_records,
)
from unified_mtl.models import UnifiedMultitaskModel
from unified_mtl.seed import set_global_seed
from unified_mtl.training.losses import classification_loss, detection_loss, masked_caption_loss
from unified_mtl.training.optim import build_optimizer
from unified_mtl.utils.io import ensure_dir, save_json


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/paper.yaml")
    p.add_argument("--cifar10", action="store_true")
    p.add_argument("--cifar100", action="store_true")
    p.add_argument("--caltech-root", default=None)
    p.add_argument("--flickr-images", default=None)
    p.add_argument("--flickr-captions", default=None)
    p.add_argument("--steps-per-epoch", type=int, default=1000)
    p.add_argument("--epochs", type=int, default=None, help="Override the config epoch count.")
    p.add_argument("--output", default="runs/multitask")
    return p.parse_args()


def apply_gradients(optimizer, loss, tape, variables):
    grads = tape.gradient(loss, variables)
    pairs = [(g, v) for g, v in zip(grads, variables, strict=True) if g is not None]
    optimizer.apply_gradients(pairs)


def main():
    args = parse_args()
    cfg = load_config(args.config)
    set_global_seed(cfg.training.seed)
    output = ensure_dir(args.output)
    if args.epochs is not None:
        if args.epochs < 1:
            raise SystemExit("--epochs must be >= 1")
        cfg.training.epochs = args.epochs
    task_datasets = {}
    metadata = {}
    vectorizer = None

    if args.cifar10:
        train, _, _, n = build_cifar(
            "cifar10",
            cfg.training.batch_size,
            cfg.training.validation_fraction,
            cfg.training.seed,
            augmentation=cfg.augmentation,
        )
        cfg.model.classification_heads["cifar10"] = n
        task_datasets["cifar10"] = train.repeat()
    if args.cifar100:
        train, _, _, n = build_cifar(
            "cifar100",
            cfg.training.batch_size,
            cfg.training.validation_fraction,
            cfg.training.seed,
            augmentation=cfg.augmentation,
        )
        cfg.model.classification_heads["cifar100"] = n
        task_datasets["cifar100"] = train.repeat()

    if args.caltech_root:
        records, categories = load_caltech101_records(args.caltech_root)
        train_records, _ = split_detection_records(
            records, cfg.training.validation_fraction, cfg.training.seed
        )
        cfg.model.detection_classes = len(categories)
        cfg.model.detection_queries = 1
        task_datasets["detection"] = build_detection_dataset(
            train_records,
            (224, 224),
            cfg.training.batch_size,
            True,
            cfg.training.seed,
            augmentation=cfg.augmentation,
        ).repeat()
        metadata["detection_classes"] = categories

    if args.flickr_images or args.flickr_captions:
        if not (args.flickr_images and args.flickr_captions):
            raise SystemExit("Provide both --flickr-images and --flickr-captions")
        records = read_caption_file(args.flickr_captions)
        train_records, _ = split_caption_records(
            records, cfg.training.validation_fraction, cfg.training.seed
        )
        vectorizer = build_text_vectorizer(
            train_records, cfg.model.vocab_size, cfg.model.sequence_length
        )
        cfg.model.vocab_size = max(vectorizer.vocabulary_size(), 4)
        task_datasets["captioning"] = build_caption_dataset(
            train_records,
            args.flickr_images,
            vectorizer,
            (299, 299),
            cfg.training.batch_size,
            True,
            cfg.training.seed,
            augmentation=cfg.augmentation,
        ).repeat()

    if not task_datasets:
        raise SystemExit("Select at least one task")
    cfg.validate()
    model = UnifiedMultitaskModel(cfg.model, name="unified_multitask_model")

    # Build every selected path before the optimizer allocates slots.
    if "cifar10" in task_datasets:
        _ = model.classify(tf.zeros([1, 32, 32, 3]), "cifar10")
    if "cifar100" in task_datasets:
        _ = model.classify(tf.zeros([1, 32, 32, 3]), "cifar100")
    if "detection" in task_datasets:
        _ = model.detect(tf.zeros([1, 224, 224, 3]))
    if "captioning" in task_datasets:
        _ = model.caption(
            tf.zeros([1, 299, 299, 3]),
            tf.ones([1, cfg.model.sequence_length - 1], tf.int64),
        )

    optimizer = build_optimizer(
        cfg.training.learning_rate, cfg.training.weight_decay, cfg.training.clipnorm
    )
    if hasattr(optimizer, "build"):
        optimizer.build(model.trainable_variables)

    iterators = {name: iter(ds) for name, ds in task_datasets.items()}
    order = list(task_datasets)
    history_path = output / "joint_history.tsv"
    history_path.write_text("epoch\tstep\ttask\tloss\n", encoding="utf-8")

    for epoch in range(cfg.training.epochs):
        task_cycle = itertools.cycle(order)
        for step in range(args.steps_per_epoch):
            task = next(task_cycle)
            batch = next(iterators[task])
            with tf.GradientTape() as tape:
                if task in {"cifar10", "cifar100"}:
                    images, labels = batch
                    logits = model.classify(images, task, training=True)
                    loss = classification_loss(labels, logits)
                elif task == "detection":
                    images, targets = batch
                    outputs = model.detect(images, training=True)
                    loss, _ = detection_loss(
                        targets["labels"], targets["boxes"], outputs
                    )
                else:
                    (images, text_tokens), targets = batch
                    logits = model.caption(images, text_tokens, training=True)
                    loss = masked_caption_loss(targets, logits)
                if model.losses:
                    loss += tf.add_n(model.losses)
            apply_gradients(optimizer, loss, tape, model.trainable_variables)
            if step % 50 == 0:
                value = float(loss.numpy())
                print(f"epoch={epoch + 1} step={step} task={task} loss={value:.5f}")
                with history_path.open("a", encoding="utf-8") as handle:
                    handle.write(f"{epoch + 1}\t{step}\t{task}\t{value:.8f}\n")

        model.save_weights(output / f"epoch_{epoch + 1:03d}.weights.h5")

    model.save_weights(output / "final.weights.h5")
    save_config(cfg, output / "resolved_config.yaml")
    if vectorizer is not None:
        save_vocabulary(vectorizer, output / "vocabulary.txt")
    if metadata:
        save_json(metadata, output / "metadata.json")


if __name__ == "__main__":
    main()
