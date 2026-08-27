from __future__ import annotations

import re

import tensorflow as tf

from unified_mtl.config import ModelConfig

from .backbone import ImageEncoder
from .heads import CaptionHead, ClassificationHead, DetectionHead
from .positional import PositionalEncoding
from .transformer import TransformerDecoder, TransformerEncoder, causal_attention_mask

TASK_IDS = {"classification": 0, "detection": 1, "captioning": 2}


def _safe_attr(name: str) -> str:
    return re.sub(r"[^0-9a-zA-Z_]+", "_", name)


class TextEncoder(tf.keras.layers.Layer):
    def __init__(self, cfg: ModelConfig, **kwargs) -> None:
        super().__init__(**kwargs)
        # mask_zero=False: padding is handled by the explicit attention masks
        # built in call(), and a Keras mask here would only be dropped downstream.
        self.embedding = tf.keras.layers.Embedding(cfg.vocab_size, cfg.embed_dim)
        self.position = PositionalEncoding(
            cfg.embed_dim,
            cfg.max_position_embeddings,
            cfg.positional_encoding,
            name="text_position",
        )
        self.encoder = TransformerEncoder(
            cfg.encoder_layers,
            cfg.embed_dim,
            cfg.self_attention_heads,
            cfg.ff_dim,
            cfg.dropout,
            cfg.use_batch_norm,
            name="text_transformer_encoder",
        )

    def call(self, tokens: tf.Tensor, training: bool = False, causal: bool = True) -> tf.Tensor:
        x = self.embedding(tokens)
        x = self.position(x)

        # Padding token id 0 must never be usable as an attention key/value.
        padding = tf.not_equal(tokens, 0)
        mask = padding[:, tf.newaxis, :]
        if causal:
            length = tf.shape(tokens)[1]
            causal_mask = causal_attention_mask(length, length)[tf.newaxis, :, :]
            mask = tf.logical_and(mask, causal_mask)
        return self.encoder(x, training=training, attention_mask=mask)


class TaskQueryEmbedding(tf.keras.layers.Layer):
    def __init__(self, embed_dim: int, max_queries: int, num_tasks: int = 3, **kwargs) -> None:
        super().__init__(**kwargs)
        self.task_embedding = tf.keras.layers.Embedding(num_tasks, embed_dim)
        self.slot_embedding = tf.keras.layers.Embedding(max_queries, embed_dim)

    def make_queries(
        self, task_id: int, batch_size: tf.Tensor, num_queries: tf.Tensor | int
    ) -> tf.Tensor:
        # A plain method, not ``call``: Keras layer ``__call__`` rejects the
        # non-tensor positional arguments this layer is indexed by.
        task = self.task_embedding(tf.constant(task_id, dtype=tf.int32))
        slots = self.slot_embedding(tf.range(num_queries))
        queries = slots + task[tf.newaxis, :]
        return tf.tile(queries[tf.newaxis, ...], tf.stack([batch_size, 1, 1]))


class UnifiedMultitaskModel(tf.keras.Model):
    """Parallel image/text encoders -> concatenated memory -> task-query decoder -> head."""

    def __init__(self, cfg: ModelConfig, **kwargs) -> None:
        super().__init__(**kwargs)
        cfg.validate()
        self.cfg = cfg
        self.image_encoder = ImageEncoder(
            backbone=cfg.backbone,
            backbone_weights=cfg.backbone_weights,
            freeze_backbone=cfg.freeze_backbone,
            embed_dim=cfg.embed_dim,
            encoder_layers=cfg.encoder_layers,
            attention_heads=cfg.self_attention_heads,
            ff_dim=cfg.ff_dim,
            dropout=cfg.dropout,
            use_batch_norm=cfg.use_batch_norm,
            positional_encoding=cfg.positional_encoding,
            max_positions=cfg.max_position_embeddings,
            name="custom_image_encoder",
        )
        self.text_encoder = TextEncoder(cfg, name="custom_text_encoder")
        self.decoder = TransformerDecoder(
            cfg.decoder_layers,
            cfg.embed_dim,
            cfg.self_attention_heads,
            cfg.cross_attention_heads,
            cfg.ff_dim,
            cfg.dropout,
            cfg.use_batch_norm,
            name="custom_decoder",
        )
        max_queries = max(cfg.sequence_length - 1, cfg.detection_queries, 1)
        self.task_queries = TaskQueryEmbedding(cfg.embed_dim, max_queries, name="task_queries")

        self._classification_head_attrs: dict[str, str] = {}
        for head_name, num_classes in cfg.classification_heads.items():
            attr = f"classification_head_{_safe_attr(head_name)}"
            setattr(
                self,
                attr,
                ClassificationHead(
                    num_classes, cfg.head_hidden_dim, cfg.dropout, name=attr
                ),
            )
            self._classification_head_attrs[head_name] = attr

        self.detection_head = DetectionHead(
            cfg.detection_classes, cfg.head_hidden_dim, cfg.dropout, name="detection_head"
        )
        self.caption_head = CaptionHead(cfg.vocab_size, name="caption_head")

    def _memory(
        self,
        images: tf.Tensor,
        text_tokens: tf.Tensor | None,
        training: bool,
    ) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor | None]:
        image_memory = self.image_encoder(images, training=training)
        if text_tokens is None:
            return image_memory, tf.shape(image_memory)[1], None
        text_memory = self.text_encoder(text_tokens, training=training, causal=True)
        text_padding = tf.not_equal(text_tokens, 0)
        return (
            tf.concat([image_memory, text_memory], axis=1),
            tf.shape(image_memory)[1],
            text_padding,
        )

    def _decode(
        self,
        memory: tf.Tensor,
        task: str,
        num_queries: tf.Tensor | int,
        image_token_count: tf.Tensor,
        text_token_count: tf.Tensor | None,
        text_padding_mask: tf.Tensor | None,
        training: bool,
    ) -> tf.Tensor:
        batch_size = tf.shape(memory)[0]
        queries = self.task_queries.make_queries(TASK_IDS[task], batch_size, num_queries)
        self_mask = None
        cross_mask = None
        if task == "captioning":
            q_len = tf.shape(queries)[1]
            self_mask = causal_attention_mask(q_len, q_len)
            if text_token_count is not None:
                # Queries see all image tokens, but only non-padding text tokens
                # at or before their own position.
                image_allow = tf.ones(
                    tf.stack([batch_size, q_len, image_token_count]), dtype=tf.bool
                )
                text_allow = causal_attention_mask(q_len, text_token_count)[tf.newaxis, :, :]
                if text_padding_mask is not None:
                    text_allow = tf.logical_and(
                        text_allow, text_padding_mask[:, tf.newaxis, :]
                    )
                cross_mask = tf.concat([image_allow, text_allow], axis=-1)
        return self.decoder(
            queries,
            memory,
            training=training,
            self_mask=self_mask,
            cross_mask=cross_mask,
        )

    def classify(
        self,
        images: tf.Tensor,
        head: str = "cifar10",
        training: bool = False,
    ) -> tf.Tensor:
        if head not in self._classification_head_attrs:
            raise KeyError(
                f"Unknown classification head '{head}'. "
                f"Available: {sorted(self._classification_head_attrs)}"
            )
        memory, image_len, _ = self._memory(images, None, training)
        decoded = self._decode(
            memory, "classification", 1, image_len, None, None, training
        )
        layer = getattr(self, self._classification_head_attrs[head])
        return layer(decoded, training=training)

    def detect(self, images: tf.Tensor, training: bool = False) -> dict[str, tf.Tensor]:
        memory, image_len, _ = self._memory(images, None, training)
        decoded = self._decode(
            memory,
            "detection",
            self.cfg.detection_queries,
            image_len,
            None,
            None,
            training,
        )
        return self.detection_head(decoded, training=training)

    def caption(
        self,
        images: tf.Tensor,
        text_tokens: tf.Tensor,
        training: bool = False,
    ) -> tf.Tensor:
        memory, image_len, text_padding = self._memory(images, text_tokens, training)
        text_len = tf.shape(text_tokens)[1]
        decoded = self._decode(
            memory,
            "captioning",
            text_len,
            image_len,
            text_len,
            text_padding,
            training,
        )
        return self.caption_head(decoded)


class ClassificationModel(tf.keras.Model):
    def __init__(self, unified: UnifiedMultitaskModel, head: str, **kwargs) -> None:
        super().__init__(**kwargs)
        self.unified = unified
        self.head = head

    def call(self, images: tf.Tensor, training: bool = False) -> tf.Tensor:
        return self.unified.classify(images, self.head, training=training)


class DetectionModel(tf.keras.Model):
    def __init__(self, unified: UnifiedMultitaskModel, **kwargs) -> None:
        super().__init__(**kwargs)
        self.unified = unified

    def call(self, images: tf.Tensor, training: bool = False) -> dict[str, tf.Tensor]:
        return self.unified.detect(images, training=training)


class CaptioningModel(tf.keras.Model):
    def __init__(self, unified: UnifiedMultitaskModel, **kwargs) -> None:
        super().__init__(**kwargs)
        self.unified = unified

    def call(self, inputs, training: bool = False) -> tf.Tensor:
        images, text_tokens = inputs
        return self.unified.caption(images, text_tokens, training=training)
