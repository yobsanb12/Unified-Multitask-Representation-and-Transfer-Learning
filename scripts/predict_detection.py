#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

import tensorflow as tf

from unified_mtl.config import load_config
from unified_mtl.models import DetectionModel, UnifiedMultitaskModel


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--classes", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--save-plot", default=None, help="Write an annotated image to this path.")
    args = p.parse_args()

    cfg = load_config(args.config)
    classes = json.loads(open(args.classes, encoding="utf-8").read())["classes"]
    unified = UnifiedMultitaskModel(cfg.model)
    model = DetectionModel(unified)
    _ = model(tf.zeros([1, 224, 224, 3]))
    model.load_weights(args.weights)

    image = tf.io.decode_image(tf.io.read_file(args.image), channels=3, expand_animations=False)
    image = tf.image.resize(image, [224, 224])
    image = tf.cast(image, tf.float32) / 255.0
    out = model(image[tf.newaxis, ...], training=False)
    probs = tf.nn.softmax(out["class_logits"][0, 0])
    idx = int(tf.argmax(probs))
    box = [float(x) for x in out["boxes"][0, 0]]
    print({"class": classes[idx], "confidence": float(probs[idx]), "box_xyxy_normalized": box})

    if args.save_plot:
        from unified_mtl.utils.visualization import plot_detection

        plot_detection(
            image.numpy(),
            box,
            title=f"{classes[idx]} ({float(probs[idx]):.2f})",
            save_path=args.save_plot,
        )
        print(f"saved {args.save_plot}")


if __name__ == "__main__":
    main()
