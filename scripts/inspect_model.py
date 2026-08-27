#!/usr/bin/env python3
from __future__ import annotations

import argparse

import tensorflow as tf

from unified_mtl.config import load_config
from unified_mtl.models import UnifiedMultitaskModel


def main():
    p = argparse.ArgumentParser(description="Build each task path and print model summaries.")
    p.add_argument("--config", default="configs/paper.yaml")
    p.add_argument("--task", choices=["classification", "detection", "captioning", "all"], default="all")
    p.add_argument("--classification-head", default="cifar10")
    args = p.parse_args()

    cfg = load_config(args.config)
    model = UnifiedMultitaskModel(cfg.model, name="unified_multitask_model")

    if args.task in {"classification", "all"}:
        if args.classification_head not in cfg.model.classification_heads:
            raise SystemExit(
                f"Unknown classification head {args.classification_head!r}; "
                f"available={sorted(cfg.model.classification_heads)}"
            )
        logits = model.classify(
            tf.zeros([1, 32, 32, 3]), args.classification_head, training=False
        )
        print("classification output:", logits.shape)

    if args.task in {"detection", "all"}:
        outputs = model.detect(tf.zeros([1, 224, 224, 3]), training=False)
        print("detection class output:", outputs["class_logits"].shape)
        print("detection box output:", outputs["boxes"].shape)

    if args.task in {"captioning", "all"}:
        logits = model.caption(
            tf.zeros([1, 299, 299, 3]),
            tf.ones([1, cfg.model.sequence_length - 1], dtype=tf.int64),
            training=False,
        )
        print("caption output:", logits.shape)

    print(f"built parameters: {model.count_params():,}")
    model.summary(expand_nested=True)


if __name__ == "__main__":
    main()
