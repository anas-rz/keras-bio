"""Keras 3 layers for IBM MoLFormer molecular language models.

Implements the Rotary Position Embedding (RoPE) + O(N) Generalized Random
Feature Linear Attention architecture of MoLFormer purely in multi-backend
`keras.ops`:
- MolFormerEmbeddings: Token embeddings + dropout (no absolute position embeddings)
- MolFormerRotaryEmbedding: Half-split RoPE applied to queries and keys
- MolFormerFeatureMap: Orthogonal random feature projection with ReLU kernel
- MolFormerSelfAttention: O(N) linear attention (with optional explicit attention map)
- MolFormerAttention: Self-attention + output projection, residual, and Post-LayerNorm
- MolFormerIntermediate: Intermediate dense projection with exact GELU activation
- MolFormerOutput: Feed-forward output projection with residual and Post-LayerNorm
- MolFormerLayer: Full MolFormer Transformer encoder block
- MolFormerLMHead: Prediction head transform (`dense -> gelu -> LayerNorm`) + bias-free decoder
- MolFormerClassificationHead: 2-layer residual MLP classification/regression head
"""

import math
from typing import Any, Dict, Optional, Tuple, Union

import keras
from keras import layers, ops
import numpy as np

from keras_bio.molecules.molformer.config import MolFormerConfig


def _apply_activation(x: keras.KerasTensor, act_name: str) -> keras.KerasTensor:
    if act_name == "gelu":
        return ops.gelu(x, approximate=False)
    if act_name == "gelu_new":
        return ops.gelu(x, approximate=True)
    if act_name == "relu":
        return ops.relu(x)
    return keras.activations.get(act_name)(x)


def _rotate_half(x: keras.KerasTensor) -> keras.KerasTensor:
    """Rotates half the hidden dims of the input (`cat(-x2, x1)`)."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return ops.concatenate([-x2, x1], axis=-1)


def _sample_orthogonal_weights_np(
    query_size: int, num_components: int, seed: Optional[int] = None
) -> np.ndarray:
    """Samples orthogonal random feature weights matching IBM MoLFormer."""
    rng = np.random.default_rng(seed)
    num_batches = math.ceil(num_components / query_size)
    blocks = []
    for _ in range(num_batches):
        block = rng.standard_normal((query_size, query_size)).astype(np.float32)
        norms = np.linalg.norm(block, axis=1, keepdims=False)[None, :]
        q_mat, _ = np.linalg.qr(block)
        blocks.append(q_mat * norms)
    return np.concatenate(blocks, axis=1)[:, :num_components].astype(np.float32)


@keras.saving.register_keras_serializable(package="keras_bio")
class MolFormerEmbeddings(layers.Layer):
    """Word embeddings + dropout (MolFormer relies on RoPE for positions)."""

    def __init__(self, config: MolFormerConfig, **kwargs: Any):
        super().__init__(**kwargs)
        self.config = config
        self.word_embeddings = layers.Embedding(
            config.vocab_size,
            config.hidden_size,
            embeddings_initializer=keras.initializers.TruncatedNormal(
                stddev=config.initializer_range
            ),
            name="word_embeddings",
        )
        self.dropout = layers.Dropout(config.embedding_dropout_prob)

    def build(self, input_shape: Any) -> None:
        self.word_embeddings.build(input_shape)
        super().build(input_shape)

    def call(
        self,
        input_ids: keras.KerasTensor,
        training: Optional[bool] = None,
    ) -> keras.KerasTensor:
        embeddings = self.word_embeddings(ops.cast(input_ids, "int32"))
        return self.dropout(embeddings, training=training)

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"config": self.config.to_dict()})
        return config

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "MolFormerEmbeddings":
        cfg = MolFormerConfig.from_dict(config.pop("config"))
        return cls(config=cfg, **config)


@keras.saving.register_keras_serializable(package="keras_bio")
class MolFormerRotaryEmbedding(layers.Layer):
    """Rotary Position Embeddings (RoPE) for MolFormer queries and keys."""

    def __init__(
        self,
        dim: int,
        base: float = 10000.0,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.dim = dim
        self.base = float(base)
        self._inv_freq_np = (
            1.0 / (self.base ** (np.arange(0, self.dim, 2, dtype=np.float32) / self.dim))
        ).astype(np.float32)

    def call(
        self,
        query: keras.KerasTensor,
        key: keras.KerasTensor,
        position_ids: Optional[keras.KerasTensor] = None,
    ) -> Tuple[keras.KerasTensor, keras.KerasTensor]:
        seq_len = ops.shape(query)[2]
        if position_ids is None:
            pos = ops.expand_dims(ops.arange(0, seq_len, dtype="int32"), axis=0)
        else:
            pos = ops.cast(position_ids, "int32")

        inv_freq = ops.convert_to_tensor(self._inv_freq_np, dtype="float32")
        freqs = ops.expand_dims(ops.cast(pos, "float32"), axis=-1) * ops.reshape(
            inv_freq, (1, 1, -1)
        )
        emb = ops.concatenate([freqs, freqs], axis=-1)  # (batch_or_1, seq_len, dim)
        cos = ops.cast(ops.expand_dims(ops.cos(emb), axis=1), query.dtype)
        sin = ops.cast(ops.expand_dims(ops.sin(emb), axis=1), query.dtype)

        q_embed = (query * cos) + (_rotate_half(query) * sin)
        k_embed = (key * cos) + (_rotate_half(key) * sin)
        return q_embed, k_embed

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"dim": self.dim, "base": self.base})
        return config


@keras.saving.register_keras_serializable(package="keras_bio")
class MolFormerFeatureMap(layers.Layer):
    """Generalized Random Feature (GRF) projection for O(N) linear attention.

    Projects `(query, key)` from `head_dim` to `num_random_features` using an
    orthogonal random weight matrix followed by a non-negative kernel (`relu`).
    When `deterministic_eval=True` and `training=False`, uses the stored
    `weight` buffer (enabling exact deterministic parity with HF checkpoints).
    """

    def __init__(self, config: MolFormerConfig, **kwargs: Any):
        super().__init__(**kwargs)
        self.config = config
        self.query_size = config.head_dim
        self.num_components = config.num_random_features
        self.kernel_name = config.feature_map_kernel
        self.deterministic_eval = config.deterministic_eval
        self._seed_gen = keras.random.SeedGenerator(42)

    def build(self, input_shape: Any) -> None:
        init_w = _sample_orthogonal_weights_np(
            self.query_size, self.num_components, seed=0
        )
        self.feature_weight = self.add_weight(
            name="weight",
            shape=(self.query_size, self.num_components),
            initializer=keras.initializers.Constant(init_w),
            trainable=False,
        )
        super().build(input_shape)

    def _draw_orthogonal_weights(self, dtype: Any) -> keras.KerasTensor:
        num_batches = math.ceil(self.num_components / self.query_size)
        blocks = []
        for _ in range(num_batches):
            block = keras.random.normal(
                (self.query_size, self.query_size),
                dtype="float32",
                seed=self._seed_gen,
            )
            norms = ops.expand_dims(
                ops.sqrt(ops.sum(ops.square(block), axis=1)), axis=0
            )
            q_mat, _ = ops.qr(block)
            blocks.append(q_mat * norms)
        w = ops.concatenate(blocks, axis=1)[:, : self.num_components]
        return ops.cast(w, dtype)

    def call(
        self,
        query: keras.KerasTensor,
        key: keras.KerasTensor,
        training: Optional[bool] = None,
    ) -> Tuple[keras.KerasTensor, keras.KerasTensor]:
        if training or not self.deterministic_eval:
            w = self._draw_orthogonal_weights(query.dtype)
        else:
            w = ops.cast(self.feature_weight, query.dtype)

        q_proj = ops.matmul(query, w)
        k_proj = ops.matmul(key, w)
        return (
            _apply_activation(q_proj, self.kernel_name),
            _apply_activation(k_proj, self.kernel_name),
        )

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"config": self.config.to_dict()})
        return config

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "MolFormerFeatureMap":
        cfg = MolFormerConfig.from_dict(config.pop("config"))
        return cls(config=cfg, **config)


@keras.saving.register_keras_serializable(package="keras_bio")
class MolFormerSelfAttention(layers.Layer):
    """Multi-head RoPE + O(N) Generalized Random Feature Linear Self-Attention."""

    def __init__(self, config: MolFormerConfig, **kwargs: Any):
        super().__init__(**kwargs)
        self.config = config
        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = config.head_dim
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        self.eps = config.linear_attention_eps

        init = keras.initializers.TruncatedNormal(stddev=config.initializer_range)
        self.query = layers.Dense(
            self.all_head_size, kernel_initializer=init, name="query"
        )
        self.key = layers.Dense(
            self.all_head_size, kernel_initializer=init, name="key"
        )
        self.value = layers.Dense(
            self.all_head_size, kernel_initializer=init, name="value"
        )
        self.rotary_embeddings = MolFormerRotaryEmbedding(
            dim=self.attention_head_size,
            base=config.rope_theta,
            name="rotary_embeddings",
        )
        self.feature_map = MolFormerFeatureMap(config, name="feature_map")

    def build(self, input_shape: Any) -> None:
        self.query.build(input_shape)
        self.key.build(input_shape)
        self.value.build(input_shape)
        self.feature_map.build(
            (input_shape[0], self.num_attention_heads, input_shape[1], self.attention_head_size)
        )
        super().build(input_shape)

    def _transpose_for_scores(self, x: keras.KerasTensor) -> keras.KerasTensor:
        shape = ops.shape(x)
        x = ops.reshape(
            x, (shape[0], shape[1], self.num_attention_heads, self.attention_head_size)
        )
        return ops.transpose(x, (0, 2, 1, 3))

    def call(
        self,
        hidden_states: keras.KerasTensor,
        attention_mask: Optional[keras.KerasTensor] = None,
        position_ids: Optional[keras.KerasTensor] = None,
        training: Optional[bool] = None,
        output_attentions: bool = False,
    ) -> Union[keras.KerasTensor, Tuple[keras.KerasTensor, keras.KerasTensor]]:
        q = self._transpose_for_scores(self.query(hidden_states))
        k = self._transpose_for_scores(self.key(hidden_states))
        v = self._transpose_for_scores(self.value(hidden_states))

        q, k = self.rotary_embeddings(q, k, position_ids=position_ids)
        q, k = self.feature_map(q, k, training=training)

        if attention_mask is not None:
            mask = ops.cast(attention_mask, k.dtype)
            # (batch, seq_len) -> (batch, 1, seq_len, 1)
            k = k * ops.expand_dims(ops.expand_dims(mask, axis=1), axis=-1)

        if output_attentions:
            # Explicit O(N^2) attention matrix for visualization/debugging
            scores = ops.matmul(q, ops.transpose(k, (0, 1, 3, 2)))
            if attention_mask is not None:
                m = ops.cast(attention_mask, scores.dtype)
                scores = scores * ops.expand_dims(ops.expand_dims(m, axis=1), axis=2)
            l1_norm = ops.maximum(
                ops.sum(ops.abs(scores), axis=-1, keepdims=True), self.eps
            )
            attn_probs = scores / l1_norm
            context = ops.matmul(attn_probs, v)
        else:
            # True O(N) linear attention: Q (K^T V) / clamp(Q sum(K), min=eps)
            kv = ops.matmul(ops.transpose(k, (0, 1, 3, 2)), v)
            k_sum = ops.expand_dims(ops.sum(k, axis=2), axis=-1)
            norm = ops.maximum(ops.matmul(q, k_sum), self.eps)
            context = ops.matmul(q, kv) / norm
            attn_probs = None

        context = ops.transpose(context, (0, 2, 1, 3))
        shape = ops.shape(hidden_states)
        context = ops.reshape(context, (shape[0], shape[1], self.all_head_size))

        if output_attentions:
            return context, attn_probs
        return context

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"config": self.config.to_dict()})
        return config

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "MolFormerSelfAttention":
        cfg = MolFormerConfig.from_dict(config.pop("config"))
        return cls(config=cfg, **config)


@keras.saving.register_keras_serializable(package="keras_bio")
class MolFormerAttention(layers.Layer):
    """Self-attention sublayer with output projection, residual, and Post-LayerNorm."""

    def __init__(self, config: MolFormerConfig, **kwargs: Any):
        super().__init__(**kwargs)
        self.config = config
        self.self_attn = MolFormerSelfAttention(config, name="self")
        self.dense = layers.Dense(
            config.hidden_size,
            kernel_initializer=keras.initializers.TruncatedNormal(
                stddev=config.initializer_range
            ),
            name="dense",
        )
        self.LayerNorm = layers.LayerNormalization(
            epsilon=config.layer_norm_eps, name="LayerNorm"
        )
        self.dropout = layers.Dropout(config.hidden_dropout_prob)

    def build(self, input_shape: Any) -> None:
        self.self_attn.build(input_shape)
        self.dense.build(input_shape)
        self.LayerNorm.build(input_shape)
        super().build(input_shape)

    def call(
        self,
        hidden_states: keras.KerasTensor,
        attention_mask: Optional[keras.KerasTensor] = None,
        position_ids: Optional[keras.KerasTensor] = None,
        training: Optional[bool] = None,
        output_attentions: bool = False,
    ) -> Union[keras.KerasTensor, Tuple[keras.KerasTensor, keras.KerasTensor]]:
        if output_attentions:
            self_out, attn_probs = self.self_attn(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                training=training,
                output_attentions=True,
            )
        else:
            self_out = self.self_attn(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                training=training,
                output_attentions=False,
            )
            attn_probs = None

        projected = self.dropout(self.dense(self_out), training=training)
        output = self.LayerNorm(projected + hidden_states)

        if output_attentions:
            return output, attn_probs
        return output

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"config": self.config.to_dict()})
        return config

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "MolFormerAttention":
        cfg = MolFormerConfig.from_dict(config.pop("config"))
        return cls(config=cfg, **config)


@keras.saving.register_keras_serializable(package="keras_bio")
class MolFormerIntermediate(layers.Layer):
    """Feed-forward intermediate projection with exact GELU activation."""

    def __init__(self, config: MolFormerConfig, **kwargs: Any):
        super().__init__(**kwargs)
        self.config = config
        self.dense = layers.Dense(
            config.intermediate_size,
            kernel_initializer=keras.initializers.TruncatedNormal(
                stddev=config.initializer_range
            ),
            name="dense",
        )

    def build(self, input_shape: Any) -> None:
        self.dense.build(input_shape)
        super().build(input_shape)

    def call(self, hidden_states: keras.KerasTensor) -> keras.KerasTensor:
        return _apply_activation(self.dense(hidden_states), self.config.hidden_act)

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"config": self.config.to_dict()})
        return config

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "MolFormerIntermediate":
        cfg = MolFormerConfig.from_dict(config.pop("config"))
        return cls(config=cfg, **config)


@keras.saving.register_keras_serializable(package="keras_bio")
class MolFormerOutput(layers.Layer):
    """Feed-forward output projection with residual connection and Post-LayerNorm."""

    def __init__(self, config: MolFormerConfig, **kwargs: Any):
        super().__init__(**kwargs)
        self.config = config
        self.dense = layers.Dense(
            config.hidden_size,
            kernel_initializer=keras.initializers.TruncatedNormal(
                stddev=config.initializer_range
            ),
            name="dense",
        )
        self.LayerNorm = layers.LayerNormalization(
            epsilon=config.layer_norm_eps, name="LayerNorm"
        )
        self.dropout = layers.Dropout(config.hidden_dropout_prob)

    def build(self, input_shape: Any) -> None:
        self.dense.build(input_shape)
        out_shape = (*input_shape[:-1], self.config.hidden_size)
        self.LayerNorm.build(out_shape)
        super().build(input_shape)

    def call(
        self,
        hidden_states: keras.KerasTensor,
        input_tensor: keras.KerasTensor,
        training: Optional[bool] = None,
    ) -> keras.KerasTensor:
        x = self.dropout(self.dense(hidden_states), training=training)
        return self.LayerNorm(x + input_tensor)

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"config": self.config.to_dict()})
        return config

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "MolFormerOutput":
        cfg = MolFormerConfig.from_dict(config.pop("config"))
        return cls(config=cfg, **config)


@keras.saving.register_keras_serializable(package="keras_bio")
class MolFormerLayer(layers.Layer):
    """Single MolFormer Transformer encoder layer."""

    def __init__(self, config: MolFormerConfig, **kwargs: Any):
        super().__init__(**kwargs)
        self.config = config
        self.attention = MolFormerAttention(config, name="attention")
        self.intermediate = MolFormerIntermediate(config, name="intermediate")
        self.ffn_output = MolFormerOutput(config, name="output")

    def build(self, input_shape: Any) -> None:
        self.attention.build(input_shape)
        self.intermediate.build(input_shape)
        inter_shape = (*input_shape[:-1], self.config.intermediate_size)
        self.ffn_output.build(inter_shape)
        super().build(input_shape)

    def call(
        self,
        hidden_states: keras.KerasTensor,
        attention_mask: Optional[keras.KerasTensor] = None,
        position_ids: Optional[keras.KerasTensor] = None,
        training: Optional[bool] = None,
        output_attentions: bool = False,
    ) -> Union[keras.KerasTensor, Tuple[keras.KerasTensor, keras.KerasTensor]]:
        if output_attentions:
            attn_out, attn_probs = self.attention(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                training=training,
                output_attentions=True,
            )
        else:
            attn_out = self.attention(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                training=training,
                output_attentions=False,
            )
            attn_probs = None

        inter = self.intermediate(attn_out)
        layer_out = self.ffn_output(inter, attn_out, training=training)

        if output_attentions:
            return layer_out, attn_probs
        return layer_out

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"config": self.config.to_dict()})
        return config

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "MolFormerLayer":
        cfg = MolFormerConfig.from_dict(config.pop("config"))
        return cls(config=cfg, **config)


@keras.saving.register_keras_serializable(package="keras_bio")
class MolFormerLMHead(layers.Layer):
    """MolFormer Masked LM head (`dense -> gelu -> LayerNorm -> bias-free decoder`)."""

    def __init__(self, config: MolFormerConfig, **kwargs: Any):
        super().__init__(**kwargs)
        self.config = config
        self.tie_word_embeddings = config.tie_word_embeddings
        init = keras.initializers.TruncatedNormal(stddev=config.initializer_range)
        self.transform_dense = layers.Dense(
            config.hidden_size, kernel_initializer=init, name="transform_dense"
        )
        self.transform_layer_norm = layers.LayerNormalization(
            epsilon=config.layer_norm_eps, name="transform_LayerNorm"
        )
        if not self.tie_word_embeddings:
            self.decoder = layers.Dense(
                config.vocab_size,
                use_bias=False,
                kernel_initializer=init,
                name="decoder",
            )
        else:
            self.decoder = None

    def build(self, input_shape: Any) -> None:
        self.transform_dense.build(input_shape)
        self.transform_layer_norm.build(input_shape)
        if self.decoder is not None:
            self.decoder.build(input_shape)
        super().build(input_shape)

    def call(
        self,
        hidden_states: keras.KerasTensor,
        tied_embedding_weights: Optional[keras.KerasTensor] = None,
    ) -> keras.KerasTensor:
        x = self.transform_dense(hidden_states)
        x = _apply_activation(x, self.config.hidden_act)
        x = self.transform_layer_norm(x)

        if self.tie_word_embeddings:
            if tied_embedding_weights is None:
                raise ValueError(
                    "MolFormerLMHead requires tied_embedding_weights when tie_word_embeddings=True."
                )
            return ops.matmul(x, ops.transpose(tied_embedding_weights))
        return self.decoder(x)

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"config": self.config.to_dict()})
        return config

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "MolFormerLMHead":
        cfg = MolFormerConfig.from_dict(config.pop("config"))
        return cls(config=cfg, **config)


@keras.saving.register_keras_serializable(package="keras_bio")
class MolFormerClassificationHead(layers.Layer):
    """MolFormer 2-layer residual MLP classification/regression head."""

    def __init__(self, config: MolFormerConfig, **kwargs: Any):
        super().__init__(**kwargs)
        self.config = config
        drop = (
            config.classifier_dropout_prob
            if config.classifier_dropout_prob is not None
            else config.hidden_dropout_prob
        )
        self.skip_connection = config.classifier_skip_connection
        init = keras.initializers.TruncatedNormal(stddev=config.initializer_range)
        self.dense = layers.Dense(
            config.hidden_size, kernel_initializer=init, name="dense"
        )
        self.dense2 = layers.Dense(
            config.hidden_size, kernel_initializer=init, name="dense2"
        )
        self.dropout = layers.Dropout(drop)
        self.out_proj = layers.Dense(
            config.num_labels, kernel_initializer=init, name="out_proj"
        )

    def build(self, input_shape: Any) -> None:
        self.dense.build(input_shape)
        hidden_shape = (*input_shape[:-1], self.config.hidden_size)
        self.dense2.build(hidden_shape)
        self.out_proj.build(hidden_shape)
        super().build(input_shape)

    def call(
        self,
        pooled_output: keras.KerasTensor,
        training: Optional[bool] = None,
    ) -> keras.KerasTensor:
        h = self.dense(pooled_output)
        h = self.dropout(h, training=training)
        h = _apply_activation(h, self.config.hidden_act)
        if self.skip_connection:
            h = residual = h + pooled_output
        h = self.dense2(h)
        h = self.dropout(h, training=training)
        h = _apply_activation(h, self.config.hidden_act)
        if self.skip_connection:
            h = h + residual
        return self.out_proj(h)

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"config": self.config.to_dict()})
        return config

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "MolFormerClassificationHead":
        cfg = MolFormerConfig.from_dict(config.pop("config"))
        return cls(config=cfg, **config)
