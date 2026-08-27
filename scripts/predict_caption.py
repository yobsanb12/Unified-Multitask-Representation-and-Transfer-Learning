#!/usr/bin/env python3
from __future__ import annotations

import argparse

import tensorflow as tf

from unified_mtl.config import load_config
from unified_mtl.data.captioning import load_vocabulary
from unified_mtl.models import CaptioningModel, UnifiedMultitaskModel
from unified_mtl.seed import set_global_seed


def generate(
    model,
    image,
    vocabulary,
    max_length: int,
    top_k: int = 1,
    temperature: float = 1.0,
):
    token_to_id = {token: i for i, token in enumerate(vocabulary)}
    start_id = token_to_id.get("startseq")
    end_id = token_to_id.get("endseq")
    if start_id is None or end_id is None:
        raise ValueError("vocabulary.txt must contain startseq and endseq")
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    if temperature <= 0:
        raise ValueError("temperature must be > 0")

    ids = [start_id]
    for _ in range(max_length - 1):
        tokens = tf.constant([ids], dtype=tf.int64)
        logits = model((image[tf.newaxis, ...], tokens), training=False)[0, -1]
        logits = logits / tf.cast(temperature, logits.dtype)
        if top_k == 1:
            next_id = int(tf.argmax(logits))
        else:
            k = tf.minimum(tf.shape(logits)[0], tf.cast(top_k, tf.int32))
            values, indices = tf.math.top_k(logits, k=k)
            sampled = tf.random.categorical(values[tf.newaxis, :], 1)[0, 0]
            next_id = int(indices[sampled])
        if next_id == 0 or next_id == end_id:
            break
        ids.append(next_id)
    words = [vocabulary[i] for i in ids[1:] if 0 <= i < len(vocabulary)]
    return " ".join(words)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--vocabulary", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--top-k", type=int, default=1, help="1 = greedy; >1 = top-k sampling.")
    p.add_argument("--temperature", type=float, default=1.0)
    args = p.parse_args()

    cfg = load_config(args.config)
    set_global_seed(cfg.training.seed)
    vectorizer = load_vocabulary(
        args.vocabulary, cfg.model.vocab_size, cfg.model.sequence_length
    )
    vocab = vectorizer.get_vocabulary()
    cfg.model.vocab_size = len(vocab)
    cfg.validate()

    unified = UnifiedMultitaskModel(cfg.model)
    model = CaptioningModel(unified)
    _ = model((tf.zeros([1, 299, 299, 3]), tf.ones([1, 1], tf.int64)))
    model.load_weights(args.weights)

    image = tf.io.decode_image(tf.io.read_file(args.image), channels=3, expand_animations=False)
    image = tf.image.resize(image, [299, 299])
    image = tf.cast(image, tf.float32) / 255.0
    print(
        generate(
            model,
            image,
            vocab,
            cfg.model.sequence_length,
            top_k=args.top_k,
            temperature=args.temperature,
        )
    )


if __name__ == "__main__":
    main()
