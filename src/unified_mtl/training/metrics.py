from __future__ import annotations

import math
from collections import Counter

import tensorflow as tf


def box_iou_xyxy(box_a: tf.Tensor, box_b: tf.Tensor) -> tf.Tensor:
    box_a = tf.cast(box_a, tf.float32)
    box_b = tf.cast(box_b, tf.float32)
    x1 = tf.maximum(box_a[..., 0], box_b[..., 0])
    y1 = tf.maximum(box_a[..., 1], box_b[..., 1])
    x2 = tf.minimum(box_a[..., 2], box_b[..., 2])
    y2 = tf.minimum(box_a[..., 3], box_b[..., 3])
    inter = tf.maximum(0.0, x2 - x1) * tf.maximum(0.0, y2 - y1)
    area_a = tf.maximum(0.0, box_a[..., 2] - box_a[..., 0]) * tf.maximum(
        0.0, box_a[..., 3] - box_a[..., 1]
    )
    area_b = tf.maximum(0.0, box_b[..., 2] - box_b[..., 0]) * tf.maximum(
        0.0, box_b[..., 3] - box_b[..., 1]
    )
    union = area_a + area_b - inter
    return inter / tf.maximum(union, 1e-7)


def detection_mean_iou(target_boxes: tf.Tensor, outputs: dict[str, tf.Tensor]) -> tf.Tensor:
    return tf.reduce_mean(box_iou_xyxy(target_boxes, outputs["boxes"][:, 0, :]))


def top_k_accuracy(labels: tf.Tensor, logits: tf.Tensor, k: int) -> tf.Tensor:
    labels = tf.cast(tf.reshape(labels, [-1]), tf.int32)
    return tf.reduce_mean(
        tf.cast(tf.nn.in_top_k(targets=labels, predictions=logits, k=k), tf.float32)
    )


def _ngrams(tokens: list[str], n: int) -> Counter:
    return Counter(tuple(tokens[i : i + n]) for i in range(max(0, len(tokens) - n + 1)))


def bleu4(candidate: str, references: list[str], smoothing: float = 1e-9) -> float:
    """Dependency-free BLEU-4."""
    cand = candidate.split()
    refs = [r.split() for r in references]
    if not cand or not refs:
        return 0.0
    precisions = []
    for n in range(1, 5):
        cand_counts = _ngrams(cand, n)
        if not cand_counts:
            precisions.append(smoothing)
            continue
        max_ref: Counter = Counter()
        for ref in refs:
            counts = _ngrams(ref, n)
            for gram, count in counts.items():
                max_ref[gram] = max(max_ref[gram], count)
        clipped = sum(min(count, max_ref[gram]) for gram, count in cand_counts.items())
        total = sum(cand_counts.values())
        precisions.append(max(clipped / max(total, 1), smoothing))
    cand_len = len(cand)
    ref_len = min((len(r) for r in refs), key=lambda x: abs(x - cand_len))
    bp = 1.0 if cand_len > ref_len else math.exp(1.0 - ref_len / max(cand_len, 1))
    return bp * math.exp(sum(math.log(p) for p in precisions) / 4.0)


def rouge1_recall(candidate: str, references: list[str]) -> float:
    cand_counts = Counter(candidate.split())
    if not references:
        return 0.0
    scores = []
    for ref in references:
        ref_counts = Counter(ref.split())
        overlap = sum(min(cand_counts[w], ref_counts[w]) for w in ref_counts)
        scores.append(overlap / max(sum(ref_counts.values()), 1))
    return max(scores)


def cider_cosine(candidate: str, references: list[str]) -> float:
    """Cosine-similarity CIDEr following Eq. 14 of the paper.

    This is the averaged-cosine form, not TF-IDF-weighted CIDEr-D.
    """
    cand = Counter(candidate.split())
    if not cand or not references:
        return 0.0

    def cosine(a: Counter, b: Counter) -> float:
        keys = set(a) | set(b)
        dot = sum(a[k] * b[k] for k in keys)
        na = math.sqrt(sum(v * v for v in a.values()))
        nb = math.sqrt(sum(v * v for v in b.values()))
        return dot / max(na * nb, 1e-12)

    return sum(cosine(cand, Counter(r.split())) for r in references) / len(references)
