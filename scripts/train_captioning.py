#!/usr/bin/env python3
from __future__ import annotations

import argparse

import tensorflow as tf

from unified_mtl.config import load_config, save_config
from unified_mtl.data.captioning import (
    build_caption_dataset,
    build_text_vectorizer,
    read_caption_file,
    save_vocabulary,
    split_caption_records,
)
from unified_mtl.models import CaptioningModel, UnifiedMultitaskModel
from unified_mtl.seed import set_global_seed
from unified_mtl.training.callbacks import standard_callbacks
from unified_mtl.training.losses import masked_caption_loss
from unified_mtl.training.optim import build_optimizer
from unified_mtl.training.trainer import MaskedTokenAccuracy
from unified_mtl.utils.io import ensure_dir, save_json


def parse_args():
    p = argparse.ArgumentParser(description="Train Flickr8k/Flickr30k image captioning.")
    p.add_argument("--config", default="configs/paper.yaml")
    p.add_argument("--images", required=True)
    p.add_argument("--captions", required=True)
    p.add_argument("--output", default="runs/captioning")
    p.add_argument("--epochs", type=int, default=None, help="Override the config epoch count.")
    p.add_argument("--skip-mismatch", action="store_true", help="Allow partial weight loading for transfer to a changed task head.")
    p.add_argument("--weights", default=None)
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

    records = read_caption_file(args.captions)
    train_records, val_records = split_caption_records(
        records, cfg.training.validation_fraction, cfg.training.seed
    )
    vectorizer = build_text_vectorizer(
        train_records, cfg.model.vocab_size, cfg.model.sequence_length
    )
    actual_vocab = vectorizer.vocabulary_size()
    cfg.model.vocab_size = max(actual_vocab, 4)
    cfg.validate()

    train_ds = build_caption_dataset(
        train_records,
        args.images,
        vectorizer,
        (299, 299),
        cfg.training.batch_size,
        True,
        cfg.training.seed,
        augmentation=cfg.augmentation,
    )
    val_ds = build_caption_dataset(
        val_records,
        args.images,
        vectorizer,
        (299, 299),
        cfg.training.batch_size,
        False,
        cfg.training.seed,
        augmentation=cfg.augmentation,
    )

    unified = UnifiedMultitaskModel(cfg.model, name="unified_multitask_model")
    model = CaptioningModel(unified, name="captioning_model")
    dummy_tokens = tf.ones([1, cfg.model.sequence_length - 1], dtype=tf.int64)
    _ = model((tf.zeros([1, 299, 299, 3]), dummy_tokens), training=False)
    if args.weights:
        model.load_weights(args.weights, skip_mismatch=args.skip_mismatch)

    model.compile(
        optimizer=build_optimizer(
            cfg.training.learning_rate, cfg.training.weight_decay, cfg.training.clipnorm
        ),
        loss=masked_caption_loss,
        metrics=[MaskedTokenAccuracy()],
    )
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=cfg.training.epochs,
        callbacks=standard_callbacks(output, patience=None),
    )
    model.save_weights(output / "final.weights.h5")
    save_vocabulary(vectorizer, output / "vocabulary.txt")
    save_config(cfg, output / "resolved_config.yaml")
    metrics = model.evaluate(val_ds, return_dict=True)
    save_json({k: float(v) for k, v in metrics.items()}, output / "evaluation.json")
    print(metrics)


if __name__ == "__main__":
    main()
