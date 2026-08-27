#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import tensorflow as tf

from unified_mtl.config import load_config
from unified_mtl.data.captioning import (
    load_vocabulary,
    normalize_caption_text,
    read_caption_file,
    split_caption_records,
)
from unified_mtl.models import CaptioningModel, UnifiedMultitaskModel
from unified_mtl.seed import set_global_seed
from unified_mtl.training.metrics import bleu4, cider_cosine, rouge1_recall


def strip_markers(text: str) -> str:
    words = text.split()
    return normalize_caption_text(
        " ".join(w for w in words if w not in {"startseq", "endseq"})
    )


def generate_caption(
    model,
    image: tf.Tensor,
    vocabulary: list[str],
    max_length: int,
    top_k: int = 1,
    temperature: float = 1.0,
) -> str:
    token_to_id = {token: i for i, token in enumerate(vocabulary)}
    start_id = token_to_id.get("startseq")
    end_id = token_to_id.get("endseq")
    if start_id is None or end_id is None:
        raise ValueError("Saved vocabulary must contain startseq and endseq")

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
        if next_id in {0, end_id}:
            break
        ids.append(next_id)
    return " ".join(vocabulary[i] for i in ids[1:] if 0 <= i < len(vocabulary))


def load_image(path: Path) -> tf.Tensor:
    image = tf.io.decode_image(tf.io.read_file(str(path)), channels=3, expand_animations=False)
    image = tf.image.resize(image, [299, 299])
    return tf.cast(image, tf.float32) / 255.0


def main():
    p = argparse.ArgumentParser(description="Evaluate captioning with the paper's metrics.")
    p.add_argument("--config", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--vocabulary", required=True)
    p.add_argument("--images", required=True)
    p.add_argument("--captions", required=True)
    p.add_argument("--limit", type=int, default=None, help="Optional image limit for a smoke evaluation.")
    p.add_argument("--top-k", type=int, default=1, help="1 = greedy; >1 = top-k sampling.")
    p.add_argument("--temperature", type=float, default=1.0)
    args = p.parse_args()

    cfg = load_config(args.config)
    set_global_seed(cfg.training.seed)
    vectorizer = load_vocabulary(
        args.vocabulary, cfg.model.vocab_size, cfg.model.sequence_length
    )
    vocabulary = vectorizer.get_vocabulary()
    cfg.model.vocab_size = len(vocabulary)
    cfg.validate()

    records = read_caption_file(args.captions)
    _, val_records = split_caption_records(
        records, cfg.training.validation_fraction, cfg.training.seed
    )
    references: dict[str, list[str]] = defaultdict(list)
    for record in val_records:
        references[record.image].append(strip_markers(record.caption))
    image_names = sorted(references)
    if args.limit is not None:
        image_names = image_names[: args.limit]

    model = CaptioningModel(UnifiedMultitaskModel(cfg.model))
    _ = model((tf.zeros([1, 299, 299, 3]), tf.ones([1, 1], tf.int64)))
    model.load_weights(args.weights)

    bleu_scores = []
    rouge_scores = []
    cider_scores = []
    image_dir = Path(args.images)
    for index, image_name in enumerate(image_names, start=1):
        candidate = generate_caption(
            model,
            load_image(image_dir / image_name),
            vocabulary,
            cfg.model.sequence_length,
            top_k=args.top_k,
            temperature=args.temperature,
        )
        refs = references[image_name]
        bleu_scores.append(bleu4(candidate, refs))
        rouge_scores.append(rouge1_recall(candidate, refs))
        cider_scores.append(cider_cosine(candidate, refs))
        if index % 100 == 0:
            print(f"evaluated {index}/{len(image_names)} images")

    n = max(len(image_names), 1)
    bleu = sum(bleu_scores) / n
    rouge = sum(rouge_scores) / n
    cider = sum(cider_scores) / n
    print(
        {
            "images": len(image_names),
            "bleu4": bleu,
            "bleu4_percent": 100.0 * bleu,
            "rouge1_recall": rouge,
            "cider": cider,
            "cider_percent": 100.0 * cider,
        }
    )


if __name__ == "__main__":
    main()
