import tensorflow as tf

from unified_mtl.config import ModelConfig
from unified_mtl.models import UnifiedMultitaskModel


def small_config() -> ModelConfig:
    # MobileNet is a paper ablation backbone and is light enough for CI.
    return ModelConfig(
        backbone="mobilenet",
        backbone_weights=None,
        freeze_backbone=True,
        embed_dim=32,
        encoder_layers=1,
        decoder_layers=1,
        self_attention_heads=4,
        cross_attention_heads=1,
        ff_dim=32,
        head_hidden_dim=16,
        dropout=0.0,
        use_batch_norm=False,
        positional_encoding="sinusoidal",
        max_position_embeddings=128,
        vocab_size=64,
        sequence_length=12,
        detection_queries=1,
        detection_classes=5,
        classification_heads={"toy": 7},
    )


def test_all_task_heads_have_expected_shapes():
    cfg = small_config()
    model = UnifiedMultitaskModel(cfg)
    images = tf.zeros([2, 32, 32, 3], dtype=tf.float32)

    cls = model.classify(images, "toy", training=False)
    assert cls.shape == (2, 7)

    det = model.detect(images, training=False)
    assert det["class_logits"].shape == (2, 1, 5)
    assert det["boxes"].shape == (2, 1, 4)

    tokens = tf.constant([[1, 2, 3, 0, 0, 0], [1, 4, 5, 6, 0, 0]], dtype=tf.int64)
    cap = model.caption(images, tokens, training=False)
    assert cap.shape == (2, 6, 64)
