"""Keras 3 layers for ChemBERTa molecular language models.

Implements the RoBERTa Transformer encoder architecture used by ChemBERTa-1
and ChemBERTa-2, purely in multi-backend `keras.ops`:
- ChemBERTaEmbeddings: Word, RoBERTa pad-offset position, and token-type embeddings + Post-LN
- ChemBERTaSelfAttention: Multi-head scaled dot-product self-attention
- ChemBERTaAttention: Self-attention with output projection, residual, and Post-LN
- ChemBERTaIntermediate: Intermediate dense projection with exact GELU activation
- ChemBERTaOutput: Feed-forward output projection with residual and Post-LN
- ChemBERTaLayer: Full RoBERTa Transformer encoder block
- ChemBERTaPooler: First-token `[CLS]`/`<s>` tanh dense pooler
- ChemBERTaLMHead: Masked language modeling head (`dense -> gelu -> layer_norm -> decoder`)
- ChemBERTaClassificationHead: Sequence classification head (`dropout -> dense -> tanh -> dropout -> out_proj`)
- ChemBERTaRegressionHead: DeepChem MTR regression head (`dropout -> dense -> relu -> dropout -> out_proj`)
"""

from typing import Any, Dict, Optional, Tuple, Union

import keras
from keras import layers, ops
import numpy as np

from keras_bio.molecules.chemberta.config import ChemBERTaConfig


def _apply_activation(x: keras.KerasTensor, act_name: str) -> keras.KerasTensor:
    """Applies the configured activation matching HuggingFace PyTorch conventions."""
    if act_name == "gelu":
        return ops.gelu(x, approximate=False)
    if act_name == "gelu_new":
        return ops.gelu(x, approximate=True)
    return keras.activations.get(act_name)(x)


@keras.saving.register_keras_serializable(package="keras_bio")
class ChemBERTaEmbeddings(layers.Layer):
    """RoBERTa embeddings with pad-offset position IDs and Post-LayerNorm."""

    def __init__(self, config: ChemBERTaConfig, **kwargs: Any):
        super().__init__(**kwargs)
        self.config = config
        self.padding_idx = config.pad_token_id
        self.word_embeddings = layers.Embedding(
            config.vocab_size,
            config.hidden_size,
            embeddings_initializer=keras.initializers.TruncatedNormal(
                stddev=config.initializer_range
            ),
            name="word_embeddings",
        )
        self.position_embeddings = layers.Embedding(
            config.max_position_embeddings,
            config.hidden_size,
            embeddings_initializer=keras.initializers.TruncatedNormal(
                stddev=config.initializer_range
            ),
            name="position_embeddings",
        )
        self.token_type_embeddings = layers.Embedding(
            config.type_vocab_size,
            config.hidden_size,
            embeddings_initializer=keras.initializers.TruncatedNormal(
                stddev=config.initializer_range
            ),
            name="token_type_embeddings",
        )
        self.LayerNorm = layers.LayerNormalization(
            epsilon=config.layer_norm_eps, name="LayerNorm"
        )
        self.dropout = layers.Dropout(config.hidden_dropout_prob)

    def build(self, input_shape: Any) -> None:
        if isinstance(input_shape, dict):
            ids_shape = input_shape.get("input_ids", (None, None))
        elif isinstance(input_shape, (list, tuple)) and isinstance(
            input_shape[0], (list, tuple)
        ):
            ids_shape = input_shape[0]
        else:
            ids_shape = input_shape

        self.word_embeddings.build(ids_shape)
        self.position_embeddings.build(ids_shape)
        self.token_type_embeddings.build(ids_shape)
        embed_shape = (*ids_shape, self.config.hidden_size)
        self.LayerNorm.build(embed_shape)
        super().build(input_shape)

    def create_position_ids_from_input_ids(
        self, input_ids: keras.KerasTensor
    ) -> keras.KerasTensor:
        """Creates RoBERTa position IDs offset by `padding_idx`.

        Matches `transformers.models.roberta.modeling_roberta.create_position_ids_from_input_ids`:
        non-padding tokens receive `padding_idx + 1, padding_idx + 2, ...`, while
        padding tokens receive `padding_idx`.
        """
        mask = ops.cast(ops.not_equal(input_ids, self.padding_idx), "int32")
        incremental_indices = ops.cumsum(mask, axis=1) * mask
        return incremental_indices + self.padding_idx

    def call(
        self,
        input_ids: keras.KerasTensor,
        token_type_ids: Optional[keras.KerasTensor] = None,
        position_ids: Optional[keras.KerasTensor] = None,
        training: Optional[bool] = None,
    ) -> keras.KerasTensor:
        input_ids = ops.cast(input_ids, "int32")
        shape = ops.shape(input_ids)
        batch_size = shape[0]
        seq_len = shape[1]

        if position_ids is None:
            position_ids = self.create_position_ids_from_input_ids(input_ids)
        else:
            position_ids = ops.cast(position_ids, "int32")

        if token_type_ids is None:
            token_type_ids = ops.zeros((batch_size, seq_len), dtype="int32")
        else:
            token_type_ids = ops.cast(token_type_ids, "int32")

        words = self.word_embeddings(input_ids)
        positions = self.position_embeddings(position_ids)
        token_types = self.token_type_embeddings(token_type_ids)

        embeddings = words + positions + token_types
        embeddings = self.LayerNorm(embeddings)
        embeddings = self.dropout(embeddings, training=training)
        return embeddings

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"config": self.config.to_dict()})
        return config

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "ChemBERTaEmbeddings":
        cfg = ChemBERTaConfig.from_dict(config.pop("config"))
        return cls(config=cfg, **config)


@keras.saving.register_keras_serializable(package="keras_bio")
class ChemBERTaSelfAttention(layers.Layer):
    """Multi-head scaled dot-product self-attention for ChemBERTa."""

    def __init__(self, config: ChemBERTaConfig, **kwargs: Any):
        super().__init__(**kwargs)
        self.config = config
        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = config.head_dim
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        self.scale = float(self.attention_head_size) ** -0.5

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
        self.dropout = layers.Dropout(config.attention_probs_dropout_prob)

    def build(self, input_shape: Any) -> None:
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
            ndim = len(attention_mask.shape)
            if ndim == 2:
                # (batch, seq_len) -> (batch, 1, 1, seq_len)
                mask = ops.expand_dims(ops.expand_dims(mask, axis=1), axis=2)
            elif ndim == 3:
                mask = ops.expand_dims(mask, axis=1)
            additive_mask = (1.0 - mask) * -1e9
            scores = scores + additive_mask

        attn_probs = ops.softmax(scores, axis=-1)
        attn_probs = self.dropout(attn_probs, training=training)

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
    def from_config(cls, config: Dict[str, Any]) -> "ChemBERTaSelfAttention":
        cfg = ChemBERTaConfig.from_dict(config.pop("config"))
        return cls(config=cfg, **config)


@keras.saving.register_keras_serializable(package="keras_bio")
class ChemBERTaAttention(layers.Layer):
    """Self-attention sublayer with dense projection, residual, and Post-LayerNorm."""

    def __init__(self, config: ChemBERTaConfig, **kwargs: Any):
        super().__init__(**kwargs)
        self.config = config
        self.self_attn = ChemBERTaSelfAttention(config, name="self")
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
        training: Optional[bool] = None,
        output_attentions: bool = False,
    ) -> Union[keras.KerasTensor, Tuple[keras.KerasTensor, keras.KerasTensor]]:
        if output_attentions:
            self_output, attn_probs = self.self_attn(
                hidden_states,
                attention_mask=attention_mask,
                training=training,
                output_attentions=True,
            )
        else:
            self_output = self.self_attn(
                hidden_states,
                attention_mask=attention_mask,
                training=training,
                output_attentions=False,
            )
            attn_probs = None

        projected = self.dense(self_output)
        projected = self.dropout(projected, training=training)
        output = self.LayerNorm(hidden_states + projected)

        if output_attentions:
            return output, attn_probs
        return output

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"config": self.config.to_dict()})
        return config

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "ChemBERTaAttention":
        cfg = ChemBERTaConfig.from_dict(config.pop("config"))
        return cls(config=cfg, **config)


@keras.saving.register_keras_serializable(package="keras_bio")
class ChemBERTaIntermediate(layers.Layer):
    """Feed-forward expansion layer with configured activation (exact GELU)."""

    def __init__(self, config: ChemBERTaConfig, **kwargs: Any):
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
        x = self.dense(hidden_states)
        return _apply_activation(x, self.config.hidden_act)

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"config": self.config.to_dict()})
        return config

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "ChemBERTaIntermediate":
        cfg = ChemBERTaConfig.from_dict(config.pop("config"))
        return cls(config=cfg, **config)


@keras.saving.register_keras_serializable(package="keras_bio")
class ChemBERTaOutput(layers.Layer):
    """Feed-forward output projection with residual connection and Post-LayerNorm."""

    def __init__(self, config: ChemBERTaConfig, **kwargs: Any):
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
        x = self.dense(hidden_states)
        x = self.dropout(x, training=training)
        return self.LayerNorm(input_tensor + x)

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"config": self.config.to_dict()})
        return config

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "ChemBERTaOutput":
        cfg = ChemBERTaConfig.from_dict(config.pop("config"))
        return cls(config=cfg, **config)


@keras.saving.register_keras_serializable(package="keras_bio")
class ChemBERTaLayer(layers.Layer):
    """Single RoBERTa Transformer encoder layer for ChemBERTa."""

    def __init__(self, config: ChemBERTaConfig, **kwargs: Any):
        super().__init__(**kwargs)
        self.config = config
        self.attention = ChemBERTaAttention(config, name="attention")
        self.intermediate = ChemBERTaIntermediate(config, name="intermediate")
        self.ffn_output = ChemBERTaOutput(config, name="output")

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

        intermediate_out = self.intermediate(attn_out)
        layer_out = self.ffn_output(intermediate_out, attn_out, training=training)

        if output_attentions:
            return layer_out, attn_probs
        return layer_out

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"config": self.config.to_dict()})
        return config

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "ChemBERTaLayer":
        cfg = ChemBERTaConfig.from_dict(config.pop("config"))
        return cls(config=cfg, **config)


@keras.saving.register_keras_serializable(package="keras_bio")
class ChemBERTaPooler(layers.Layer):
    """Pools sequence representations from the first (`[CLS]` / `<s>`) token."""

    def __init__(self, config: ChemBERTaConfig, **kwargs: Any):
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
        self.dense.build((input_shape[0], input_shape[-1]))
        super().build(input_shape)

    def call(self, hidden_states: keras.KerasTensor) -> keras.KerasTensor:
        return self.dense(hidden_states[:, 0])

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"config": self.config.to_dict()})
        return config

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "ChemBERTaPooler":
        cfg = ChemBERTaConfig.from_dict(config.pop("config"))
        return cls(config=cfg, **config)


@keras.saving.register_keras_serializable(package="keras_bio")
class ChemBERTaLMHead(layers.Layer):
    """RoBERTa Masked Language Modeling head (`dense -> gelu -> layer_norm -> decoder`)."""

    def __init__(
        self,
        config: ChemBERTaConfig,
        tied_embedding_weights: Optional[keras.KerasTensor] = None,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.config = config
        self.tie_word_embeddings = config.tie_word_embeddings
        self._tied_weights = tied_embedding_weights

        init = keras.initializers.TruncatedNormal(stddev=config.initializer_range)
        self.dense = layers.Dense(
            config.hidden_size, kernel_initializer=init, name="dense"
        )
        self.layer_norm = layers.LayerNormalization(
            epsilon=config.layer_norm_eps, name="layer_norm"
        )

    def build(self, input_shape: Any) -> None:
        self.dense.build(input_shape)
        self.layer_norm.build(input_shape)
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
        x = self.dense(hidden_states)
        x = _apply_activation(x, self.config.hidden_act)
        x = self.layer_norm(x)

        emb_weights = (
            tied_embedding_weights
            if tied_embedding_weights is not None
            else self._tied_weights
        )
        if self.tie_word_embeddings and emb_weights is not None:
            return ops.matmul(x, ops.transpose(emb_weights)) + self.bias
        if not self.tie_word_embeddings and hasattr(self, "decoder"):
            return self.decoder(x) + self.bias
        if emb_weights is not None:
            return ops.matmul(x, ops.transpose(emb_weights)) + self.bias
        raise ValueError(
            "ChemBERTaLMHead requires tied_embedding_weights when tie_word_embeddings=True."
        )

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"config": self.config.to_dict()})
        return config

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "ChemBERTaLMHead":
        cfg = ChemBERTaConfig.from_dict(config.pop("config"))
        return cls(config=cfg, **config)


@keras.saving.register_keras_serializable(package="keras_bio")
class ChemBERTaClassificationHead(layers.Layer):
    """RoBERTa sequence classification head (`dropout -> dense -> tanh -> dropout -> out_proj`)."""

    def __init__(self, config: ChemBERTaConfig, **kwargs: Any):
        super().__init__(**kwargs)
        self.config = config
        drop = (
            config.classifier_dropout
            if config.classifier_dropout is not None
            else config.hidden_dropout_prob
        )
        init = keras.initializers.TruncatedNormal(stddev=config.initializer_range)
        self.dropout = layers.Dropout(drop)
        self.dense = layers.Dense(
            config.hidden_size, kernel_initializer=init, name="dense"
        )
        self.out_proj = layers.Dense(
            config.num_labels, kernel_initializer=init, name="out_proj"
        )

    def build(self, input_shape: Any) -> None:
        feat_shape = (input_shape[0], input_shape[-1])
        self.dense.build(feat_shape)
        self.out_proj.build((input_shape[0], self.config.hidden_size))
        super().build(input_shape)

    def call(
        self,
        features: keras.KerasTensor,
        training: Optional[bool] = None,
    ) -> keras.KerasTensor:
        x = features[:, 0, :]
        x = self.dropout(x, training=training)
        x = self.dense(x)
        x = ops.tanh(x)
        x = self.dropout(x, training=training)
        return self.out_proj(x)

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"config": self.config.to_dict()})
        return config

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "ChemBERTaClassificationHead":
        cfg = ChemBERTaConfig.from_dict(config.pop("config"))
        return cls(config=cfg, **config)


@keras.saving.register_keras_serializable(package="keras_bio")
class ChemBERTaRegressionHead(layers.Layer):
    """DeepChem ChemBERTa-2 MTR regression head (`dropout -> dense -> relu -> dropout -> out_proj`).

    Stores optional target normalization buffers (`norm_mean`, `norm_std`) so
    multi-task regression predictions can be returned either in normalized
    z-score space or denormalized physical descriptor units.
    """

    def __init__(self, config: ChemBERTaConfig, **kwargs: Any):
        super().__init__(**kwargs)
        self.config = config
        drop = (
            config.classifier_dropout
            if config.classifier_dropout is not None
            else config.hidden_dropout_prob
        )
        init = keras.initializers.TruncatedNormal(stddev=config.initializer_range)
        self.dropout = layers.Dropout(drop)
        self.dense = layers.Dense(
            config.hidden_size, kernel_initializer=init, name="dense"
        )
        self.out_proj = layers.Dense(
            config.num_labels, kernel_initializer=init, name="out_proj"
        )

    def build(self, input_shape: Any) -> None:
        feat_shape = (input_shape[0], input_shape[-1])
        self.dense.build(feat_shape)
        self.out_proj.build((input_shape[0], self.config.hidden_size))

        mean_init = (
            keras.initializers.Constant(
                np.asarray(self.config.norm_mean, dtype=np.float32)
            )
            if self.config.norm_mean is not None
            and len(self.config.norm_mean) == self.config.num_labels
            else "zeros"
        )
        std_init = (
            keras.initializers.Constant(
                np.asarray(self.config.norm_std, dtype=np.float32)
            )
            if self.config.norm_std is not None
            and len(self.config.norm_std) == self.config.num_labels
            else "ones"
        )
        self.norm_mean = self.add_weight(
            name="norm_mean",
            shape=(self.config.num_labels,),
            initializer=mean_init,
            trainable=False,
        )
        self.norm_std = self.add_weight(
            name="norm_std",
            shape=(self.config.num_labels,),
            initializer=std_init,
            trainable=False,
        )
        super().build(input_shape)

    def call(
        self,
        features: keras.KerasTensor,
        training: Optional[bool] = None,
        denormalize: bool = False,
    ) -> keras.KerasTensor:
        x = features[:, 0, :]
        x = self.dropout(x, training=training)
        x = self.dense(x)
        x = ops.relu(x)
        x = self.dropout(x, training=training)
        preds = self.out_proj(x)
        if denormalize:
            preds = preds * ops.cast(self.norm_std, preds.dtype) + ops.cast(
                self.norm_mean, preds.dtype
            )
        return preds

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"config": self.config.to_dict()})
        return config

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "ChemBERTaRegressionHead":
        cfg = ChemBERTaConfig.from_dict(config.pop("config"))
        return cls(config=cfg, **config)
