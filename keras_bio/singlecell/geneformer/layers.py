"""Keras 3 layers for Geneformer single-cell transcriptomics models.

Implements Post-LN BERT layers matching `ctheodoris/Geneformer` (V1 & V2)
purely in multi-backend `keras.ops`:
- GeneformerEmbeddings: Gene token, position, and token-type embeddings + Post-LN
- GeneformerSelfAttention: Multi-head scaled dot-product self-attention
- GeneformerAttention: Self-attention + output projection, residual, and Post-LN
- GeneformerIntermediate: Feed-forward expansion with configured activation (`relu`)
- GeneformerOutput: Feed-forward projection with residual and Post-LN
- GeneformerLayer: Full Geneformer Transformer encoder layer
- GeneformerPooler: First-token tanh dense pooler
- GeneformerLMHead: Masked gene prediction head (`dense -> act -> LayerNorm -> tied decoder`)
"""

from typing import Any, Dict, Optional, Tuple, Union

import keras
from keras import layers, ops

from keras_bio.singlecell.geneformer.config import GeneformerConfig


def _apply_activation(x: keras.KerasTensor, act_name: str) -> keras.KerasTensor:
    if act_name == "relu":
        return ops.relu(x)
    if act_name == "gelu":
        return ops.gelu(x, approximate=False)
    if act_name == "gelu_new":
        return ops.gelu(x, approximate=True)
    return keras.activations.get(act_name)(x)


@keras.saving.register_keras_serializable(package="keras_bio")
class GeneformerEmbeddings(layers.Layer):
    """Combines gene token, rank-position, and token-type embeddings with Post-LN."""

    def __init__(self, config: GeneformerConfig, **kwargs: Any):
        super().__init__(**kwargs)
        self.config = config
        init = keras.initializers.TruncatedNormal(stddev=config.initializer_range)
        self.word_embeddings = layers.Embedding(
            config.vocab_size,
            config.hidden_size,
            embeddings_initializer=init,
            name="word_embeddings",
        )
        self.position_embeddings = layers.Embedding(
            config.max_position_embeddings,
            config.hidden_size,
            embeddings_initializer=init,
            name="position_embeddings",
        )
        self.token_type_embeddings = layers.Embedding(
            config.type_vocab_size,
            config.hidden_size,
            embeddings_initializer=init,
            name="token_type_embeddings",
        )
        self.LayerNorm = layers.LayerNormalization(
            epsilon=config.layer_norm_eps, name="LayerNorm"
        )
        self.dropout = layers.Dropout(config.hidden_dropout_prob)

    def build(self, input_shape: Any) -> None:
        if self.built:
            return
        ids_shape = (
            input_shape.get("input_ids", (None, None))
            if isinstance(input_shape, dict)
            else input_shape
        )
        self.word_embeddings.build(ids_shape)
        self.position_embeddings.build(ids_shape)
        self.token_type_embeddings.build(ids_shape)
        self.LayerNorm.build((*ids_shape, self.config.hidden_size))
        super().build(input_shape)

    def call(
        self,
        input_ids: keras.KerasTensor,
        token_type_ids: Optional[keras.KerasTensor] = None,
        position_ids: Optional[keras.KerasTensor] = None,
        training: Optional[bool] = None,
    ) -> keras.KerasTensor:
        input_ids = ops.cast(input_ids, "int32")
        shape = ops.shape(input_ids)
        batch_size, seq_len = shape[0], shape[1]

        if position_ids is None:
            position_ids = ops.broadcast_to(
                ops.expand_dims(ops.arange(0, seq_len, dtype="int32"), axis=0),
                (batch_size, seq_len),
            )
        else:
            position_ids = ops.cast(position_ids, "int32")

        if token_type_ids is None:
            token_type_ids = ops.zeros((batch_size, seq_len), dtype="int32")
        else:
            token_type_ids = ops.cast(token_type_ids, "int32")

        embeddings = (
            self.word_embeddings(input_ids)
            + self.position_embeddings(position_ids)
            + self.token_type_embeddings(token_type_ids)
        )
        embeddings = self.LayerNorm(embeddings)
        return self.dropout(embeddings, training=training)

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"config": self.config.to_dict()})
        return config

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "GeneformerEmbeddings":
        cfg = GeneformerConfig.from_dict(config.pop("config"))
        return cls(config=cfg, **config)


@keras.saving.register_keras_serializable(package="keras_bio")
class GeneformerSelfAttention(layers.Layer):
    """Multi-head scaled dot-product self-attention over rank-ordered genes."""

    def __init__(self, config: GeneformerConfig, **kwargs: Any):
        super().__init__(**kwargs)
        self.config = config
        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = config.head_dim
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        self.scale = float(self.attention_head_size) ** -0.5

        init = keras.initializers.TruncatedNormal(stddev=config.initializer_range)
        self.query = layers.Dense(self.all_head_size, kernel_initializer=init, name="query")
        self.key = layers.Dense(self.all_head_size, kernel_initializer=init, name="key")
        self.value = layers.Dense(self.all_head_size, kernel_initializer=init, name="value")
        self.dropout = layers.Dropout(config.attention_probs_dropout_prob)

    def build(self, input_shape: Any) -> None:
        if self.built:
            return
        self.query.build(input_shape)
        self.key.build(input_shape)
        self.value.build(input_shape)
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
        training: Optional[bool] = None,
        output_attentions: bool = False,
    ) -> Union[keras.KerasTensor, Tuple[keras.KerasTensor, keras.KerasTensor]]:
        q = self._transpose_for_scores(self.query(hidden_states))
        k = self._transpose_for_scores(self.key(hidden_states))
        v = self._transpose_for_scores(self.value(hidden_states))

        scores = ops.matmul(q, ops.transpose(k, (0, 1, 3, 2))) * self.scale

        if attention_mask is not None:
            mask = ops.cast(attention_mask, scores.dtype)
            if len(attention_mask.shape) == 2:
                mask = ops.expand_dims(ops.expand_dims(mask, axis=1), axis=2)
            elif len(attention_mask.shape) == 3:
                mask = ops.expand_dims(mask, axis=1)
            scores = scores + (1.0 - mask) * -1e9

        attn_probs = self.dropout(ops.softmax(scores, axis=-1), training=training)
        context = ops.matmul(attn_probs, v)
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
    def from_config(cls, config: Dict[str, Any]) -> "GeneformerSelfAttention":
        cfg = GeneformerConfig.from_dict(config.pop("config"))
        return cls(config=cfg, **config)


@keras.saving.register_keras_serializable(package="keras_bio")
class GeneformerAttention(layers.Layer):
    """Self-attention sublayer with output projection, residual, and Post-LayerNorm."""

    def __init__(self, config: GeneformerConfig, **kwargs: Any):
        super().__init__(**kwargs)
        self.config = config
        self.self_attn = GeneformerSelfAttention(config, name="self")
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
        if self.built:
            return
        self.self_attn.build(input_shape)
        self.dense.build(input_shape)
        self.LayerNorm.build(input_shape)
        super().build(input_shape)

    def call(
        self,
        hidden_states: keras.KerasTensor,
        attention_mask: Optional[keras.KerasTensor] = None,
        training: Optional[bool] = None,
        output_attentions: bool = False,
    ) -> Union[keras.KerasTensor, Tuple[keras.KerasTensor, keras.KerasTensor]]:
        if output_attentions:
            self_out, attn_probs = self.self_attn(
                hidden_states,
                attention_mask=attention_mask,
                training=training,
                output_attentions=True,
            )
        else:
            self_out = self.self_attn(
                hidden_states,
                attention_mask=attention_mask,
                training=training,
                output_attentions=False,
            )
            attn_probs = None

        projected = self.dropout(self.dense(self_out), training=training)
        output = self.LayerNorm(hidden_states + projected)
        if output_attentions:
            return output, attn_probs
        return output

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"config": self.config.to_dict()})
        return config

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "GeneformerAttention":
        cfg = GeneformerConfig.from_dict(config.pop("config"))
        return cls(config=cfg, **config)


@keras.saving.register_keras_serializable(package="keras_bio")
class GeneformerIntermediate(layers.Layer):
    """Feed-forward expansion layer with configured activation (`relu` in Geneformer)."""

    def __init__(self, config: GeneformerConfig, **kwargs: Any):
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
        if self.built:
            return
        self.dense.build(input_shape)
        super().build(input_shape)

    def call(self, hidden_states: keras.KerasTensor) -> keras.KerasTensor:
        return _apply_activation(self.dense(hidden_states), self.config.hidden_act)

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"config": self.config.to_dict()})
        return config

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "GeneformerIntermediate":
        cfg = GeneformerConfig.from_dict(config.pop("config"))
        return cls(config=cfg, **config)


@keras.saving.register_keras_serializable(package="keras_bio")
class GeneformerOutput(layers.Layer):
    """Feed-forward output projection with residual connection and Post-LayerNorm."""

    def __init__(self, config: GeneformerConfig, **kwargs: Any):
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
        if self.built:
            return
        self.dense.build(input_shape)
        self.LayerNorm.build((*input_shape[:-1], self.config.hidden_size))
        super().build(input_shape)

    def call(
        self,
        hidden_states: keras.KerasTensor,
        input_tensor: keras.KerasTensor,
        training: Optional[bool] = None,
    ) -> keras.KerasTensor:
        x = self.dropout(self.dense(hidden_states), training=training)
        return self.LayerNorm(input_tensor + x)

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"config": self.config.to_dict()})
        return config

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "GeneformerOutput":
        cfg = GeneformerConfig.from_dict(config.pop("config"))
        return cls(config=cfg, **config)


@keras.saving.register_keras_serializable(package="keras_bio")
class GeneformerLayer(layers.Layer):
    """Single Geneformer Post-LN BERT Transformer encoder block."""

    def __init__(self, config: GeneformerConfig, **kwargs: Any):
        super().__init__(**kwargs)
        self.config = config
        self.attention = GeneformerAttention(config, name="attention")
        self.intermediate = GeneformerIntermediate(config, name="intermediate")
        self.ffn_output = GeneformerOutput(config, name="output")

    def build(self, input_shape: Any) -> None:
        if self.built:
            return
        self.attention.build(input_shape)
        self.intermediate.build(input_shape)
        self.ffn_output.build((*input_shape[:-1], self.config.intermediate_size))
        super().build(input_shape)

    def call(
        self,
        hidden_states: keras.KerasTensor,
        attention_mask: Optional[keras.KerasTensor] = None,
        training: Optional[bool] = None,
        output_attentions: bool = False,
    ) -> Union[keras.KerasTensor, Tuple[keras.KerasTensor, keras.KerasTensor]]:
        if output_attentions:
            attn_out, attn_probs = self.attention(
                hidden_states,
                attention_mask=attention_mask,
                training=training,
                output_attentions=True,
            )
        else:
            attn_out = self.attention(
                hidden_states,
                attention_mask=attention_mask,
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
    def from_config(cls, config: Dict[str, Any]) -> "GeneformerLayer":
        cfg = GeneformerConfig.from_dict(config.pop("config"))
        return cls(config=cfg, **config)


@keras.saving.register_keras_serializable(package="keras_bio")
class GeneformerPooler(layers.Layer):
    """Pools sequence representations from the first token via tanh dense projection."""

    def __init__(self, config: GeneformerConfig, **kwargs: Any):
        super().__init__(**kwargs)
        self.config = config
        self.dense = layers.Dense(
            config.hidden_size,
            activation="tanh",
            kernel_initializer=keras.initializers.TruncatedNormal(
                stddev=config.initializer_range
            ),
            name="dense",
        )

    def build(self, input_shape: Any) -> None:
        if self.built:
            return
        self.dense.build((input_shape[0], input_shape[-1]))
        super().build(input_shape)

    def call(self, hidden_states: keras.KerasTensor) -> keras.KerasTensor:
        return self.dense(hidden_states[:, 0])

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"config": self.config.to_dict()})
        return config

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "GeneformerPooler":
        cfg = GeneformerConfig.from_dict(config.pop("config"))
        return cls(config=cfg, **config)


@keras.saving.register_keras_serializable(package="keras_bio")
class GeneformerLMHead(layers.Layer):
    """Masked Gene Prediction head (`dense -> act -> LayerNorm -> tied/untied decoder`)."""

    def __init__(self, config: GeneformerConfig, **kwargs: Any):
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

    def build(self, input_shape: Any) -> None:
        if self.built:
            return
        self.transform_dense.build(input_shape)
        self.transform_layer_norm.build(input_shape)
        self.bias = self.add_weight(
            name="bias",
            shape=(self.config.vocab_size,),
            initializer="zeros",
            trainable=True,
        )
        if not self.tie_word_embeddings:
            self.decoder = layers.Dense(
                self.config.vocab_size, use_bias=False, name="decoder"
            )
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
                    "GeneformerLMHead requires tied_embedding_weights when tie_word_embeddings=True."
                )
            return ops.matmul(x, ops.transpose(tied_embedding_weights)) + self.bias
        return self.decoder(x) + self.bias

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"config": self.config.to_dict()})
        return config

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "GeneformerLMHead":
        cfg = GeneformerConfig.from_dict(config.pop("config"))
        return cls(config=cfg, **config)
