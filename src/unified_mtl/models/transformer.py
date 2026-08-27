from __future__ import annotations

import tensorflow as tf


def causal_attention_mask(query_len: tf.Tensor, key_len: tf.Tensor) -> tf.Tensor:
    """Boolean lower-triangular attention mask of shape [Tq, Tk]."""
    q = tf.range(query_len)[:, tf.newaxis]
    k = tf.range(key_len)[tf.newaxis, :]
    return k <= q


class FeedForward(tf.keras.layers.Layer):
    def __init__(self, embed_dim: int, ff_dim: int, dropout: float, **kwargs) -> None:
        super().__init__(**kwargs)
        self.net = tf.keras.Sequential(
            [
                tf.keras.layers.Dense(ff_dim, activation="gelu"),
                tf.keras.layers.Dropout(dropout),
                tf.keras.layers.Dense(embed_dim),
                tf.keras.layers.Dropout(dropout),
            ]
        )

    def call(self, x: tf.Tensor, training: bool = False) -> tf.Tensor:
        return self.net(x, training=training)


class TransformerEncoderBlock(tf.keras.layers.Layer):
    """Post-norm encoder block matching the paper's attention -> norm -> FFN -> norm flow."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        ff_dim: int,
        dropout: float = 0.2,
        use_batch_norm: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.attn = tf.keras.layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embed_dim // num_heads,
            output_shape=embed_dim,
            dropout=dropout,
        )
        self.attn_dropout = tf.keras.layers.Dropout(dropout)
        self.norm1 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.ffn = FeedForward(embed_dim, ff_dim, dropout)
        self.norm2 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.use_batch_norm = use_batch_norm
        self.bn1 = tf.keras.layers.BatchNormalization(axis=-1) if use_batch_norm else None
        self.bn2 = tf.keras.layers.BatchNormalization(axis=-1) if use_batch_norm else None

    def call(
        self,
        x: tf.Tensor,
        training: bool = False,
        attention_mask: tf.Tensor | None = None,
    ) -> tf.Tensor:
        y = self.attn(x, x, attention_mask=attention_mask, training=training)
        y = self.attn_dropout(y, training=training)
        x = self.norm1(x + y)
        if self.bn1 is not None:
            x = self.bn1(x, training=training)
        y = self.ffn(x, training=training)
        x = self.norm2(x + y)
        if self.bn2 is not None:
            x = self.bn2(x, training=training)
        return x


class TransformerEncoder(tf.keras.layers.Layer):
    def __init__(
        self,
        num_layers: int,
        embed_dim: int,
        num_heads: int,
        ff_dim: int,
        dropout: float = 0.2,
        use_batch_norm: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.blocks = [
            TransformerEncoderBlock(
                embed_dim,
                num_heads,
                ff_dim,
                dropout,
                use_batch_norm,
                name=f"encoder_block_{i + 1}",
            )
            for i in range(num_layers)
        ]

    def call(
        self,
        x: tf.Tensor,
        training: bool = False,
        attention_mask: tf.Tensor | None = None,
    ) -> tf.Tensor:
        for block in self.blocks:
            x = block(x, training=training, attention_mask=attention_mask)
        return x


class TransformerDecoderBlock(tf.keras.layers.Layer):
    """Decoder block with self-attention, cross-attention, and feed-forward sublayers."""

    def __init__(
        self,
        embed_dim: int,
        self_heads: int,
        cross_heads: int,
        ff_dim: int,
        dropout: float = 0.2,
        use_batch_norm: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.self_attn = tf.keras.layers.MultiHeadAttention(
            num_heads=self_heads,
            key_dim=embed_dim // self_heads,
            output_shape=embed_dim,
            dropout=dropout,
        )
        self.cross_attn = tf.keras.layers.MultiHeadAttention(
            num_heads=cross_heads,
            key_dim=embed_dim // cross_heads,
            output_shape=embed_dim,
            dropout=dropout,
        )
        self.norm1 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.norm2 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.norm3 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.ffn = FeedForward(embed_dim, ff_dim, dropout)
        self.dropout = tf.keras.layers.Dropout(dropout)
        self.use_batch_norm = use_batch_norm
        self.bn1 = tf.keras.layers.BatchNormalization(axis=-1) if use_batch_norm else None
        self.bn2 = tf.keras.layers.BatchNormalization(axis=-1) if use_batch_norm else None
        self.bn3 = tf.keras.layers.BatchNormalization(axis=-1) if use_batch_norm else None

    def call(
        self,
        x: tf.Tensor,
        memory: tf.Tensor,
        training: bool = False,
        self_mask: tf.Tensor | None = None,
        cross_mask: tf.Tensor | None = None,
    ) -> tf.Tensor:
        y = self.self_attn(x, x, attention_mask=self_mask, training=training)
        x = self.norm1(x + self.dropout(y, training=training))
        if self.bn1 is not None:
            x = self.bn1(x, training=training)

        y = self.cross_attn(
            query=x,
            value=memory,
            key=memory,
            attention_mask=cross_mask,
            training=training,
        )
        x = self.norm2(x + self.dropout(y, training=training))
        if self.bn2 is not None:
            x = self.bn2(x, training=training)

        y = self.ffn(x, training=training)
        x = self.norm3(x + y)
        if self.bn3 is not None:
            x = self.bn3(x, training=training)
        return x


class TransformerDecoder(tf.keras.layers.Layer):
    def __init__(
        self,
        num_layers: int,
        embed_dim: int,
        self_heads: int,
        cross_heads: int,
        ff_dim: int,
        dropout: float = 0.2,
        use_batch_norm: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.blocks = [
            TransformerDecoderBlock(
                embed_dim,
                self_heads,
                cross_heads,
                ff_dim,
                dropout,
                use_batch_norm,
                name=f"decoder_block_{i + 1}",
            )
            for i in range(num_layers)
        ]

    def call(
        self,
        x: tf.Tensor,
        memory: tf.Tensor,
        training: bool = False,
        self_mask: tf.Tensor | None = None,
        cross_mask: tf.Tensor | None = None,
    ) -> tf.Tensor:
        for block in self.blocks:
            x = block(
                x,
                memory,
                training=training,
                self_mask=self_mask,
                cross_mask=cross_mask,
            )
        return x
