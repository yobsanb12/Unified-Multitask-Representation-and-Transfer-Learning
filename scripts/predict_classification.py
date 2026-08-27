#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

import tensorflow as tf

from unified_mtl.config import load_config
from unified_mtl.models import ClassificationModel, UnifiedMultitaskModel


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--classes", required=True)
    p.add_argument("--head", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--image-size", type=int, nargs=2, default=(224, 224))
    args = p.parse_args()

    cfg = load_config(args.config)
    classes = json.loads(open(args.classes, encoding="utf-8").read())["classes"]
    unified = UnifiedMultitaskModel(cfg.model)
    model = ClassificationModel(unified, args.head)
    dummy = tf.zeros([1, *args.image_size, 3])
    _ = model(dummy)
    model.load_weights(args.weights)

    image = tf.io.decode_image(tf.io.read_file(args.image), channels=3, expand_animations=False)
    image = tf.image.resize(image, args.image_size)
    image = tf.cast(image, tf.float32) / 255.0
    logits = model(image[tf.newaxis, ...], training=False)[0]
    prob = tf.nn.softmax(logits)
    idx = int(tf.argmax(prob))
    print({"class": classes[idx], "probability": float(prob[idx])})


if __name__ == "__main__":
    main()
