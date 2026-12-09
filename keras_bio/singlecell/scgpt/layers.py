"""Keras 3 layers for scGPT single-cell foundation models.

Implements the official `bowang-lab/scGPT` & `tdc/scGPT` building blocks purely
in multi-backend `keras.ops`:
- ScGPTGeneEncoder: Gene token embedding + LayerNorm
- ScGPTContinuousValueEncoder: Clamped continuous expression MLP (`linear1 -> relu -> linear2 -> LayerNorm -> dropout`)
- ScGPTCategoryValueEncoder: Discrete expression-bin embedding lookup + LayerNorm
- ScGPTBatchEncoder: Optional multi-batch conditioning embedding
- ScGPTSelfAttention: Fused QKV (`in_proj`) multi-head self-attention + `out_proj`
- ScGPTTransformerBlock: Pre-LN or Post-LN Transformer encoder block
- ScGPTExprDecoder: Per-gene expression decoder (`fc0 -> LeakyReLU -> fc2 -> LeakyReLU -> fc4`) + optional zero-inflation prob head
- ScGPTMVCDecoder: Masked Value Prediction for Cell (inner-product gene-cell decoder)
- ScGPTClsDecoder: Multi-layer cell-type classification decoder
"""

from typing import Any, Dict, Optional, Tuple, Union

import keras
from keras import layers, ops

from keras_bio.singlecell.scgpt.config import ScGPTConfig


def _apply_activation(x: keras.KerasTensor, act_name: str) -> keras.KerasTensor:
    if act_name == "relu":
        return ops.relu(x)
    if act_name == "gelu":
        return ops.gelu(x, approximate=False)
    if act_name == "leaky_relu":
        return ops.leaky_relu(x, negative_slope=0.01)
    return keras.activations.get(act_name)(x)


@keras.saving.register_keras_serializable(package="keras_bio")
class ScGPTGeneEncoder(layers.Layer):
    """Gene token embedding followed by LayerNormalization (`gene_encoder`)."""

    def __init__(self, config: ScGPTConfig, **kwargs: Any):
        super().__init__(**kwargs)
        self.config = config
        self.embedding = layers.Embedding(
            config.vocab_size, config.hidden_size, name="embedding"
        )
        self.enc_norm = layers.LayerNormalization(
            epsilon=config.layer_norm_eps, name="enc_norm"
        )

    def build(self, input_shape: Any) -> None:
        if self.built:
            return
        self.embedding.build(input_shape)
        self.enc_norm.build((*input_shape, self.config.hidden_size))
        super().build(input_shape)

    def call(self, gene_ids: keras.KerasTensor) -> keras.KerasTensor:
        x = self.embedding(ops.cast(gene_ids, "int32"))
        return self.enc_norm(x)

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"config": self.config.to_dict()})
        return config

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "ScGPTGeneEncoder":
        return cls(config=ScGPTConfig.from_dict(config.pop("config")), **config)


@keras.saving.register_keras_serializable(package="keras_bio")
class ScGPTContinuousValueEncoder(layers.Layer):
    """Encodes continuous/binned scalar expression values via a 2-layer MLP + LayerNorm."""

    def __init__(self, config: ScGPTConfig, **kwargs: Any):
        super().__init__(**kwargs)
        self.config = config
        self.max_value = float(config.max_value)
        self.linear1 = layers.Dense(config.hidden_size, name="linear1")
        self.linear2 = layers.Dense(config.hidden_size, name="linear2")
        self.norm = layers.LayerNormalization(
            epsilon=config.layer_norm_eps, name="norm"
        )
        self.dropout = layers.Dropout(config.dropout)

    def build(self, input_shape: Any) -> None:
        if self.built:
            return
        self.linear1.build((*input_shape, 1))
        self.linear2.build((*input_shape, self.config.hidden_size))
        self.norm.build((*input_shape, self.config.hidden_size))
        super().build(input_shape)

    def call(
        self,
        values: keras.KerasTensor,
        training: Optional[bool] = None,
    ) -> keras.KerasTensor:
        x = ops.expand_dims(ops.cast(values, "float32"), axis=-1)
        x = ops.minimum(x, self.max_value)
        x = ops.relu(self.linear1(x))
        x = self.linear2(x)
        x = self.norm(x)
        return self.dropout(x, training=training)

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"config": self.config.to_dict()})
        return config

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "ScGPTContinuousValueEncoder":
        return cls(config=ScGPTConfig.from_dict(config.pop("config")), **config)


@keras.saving.register_keras_serializable(package="keras_bio")
class ScGPTCategoryValueEncoder(layers.Layer):
    """Encodes discrete integer expression bin IDs via an embedding lookup + LayerNorm."""

    def __init__(self, config: ScGPTConfig, **kwargs: Any):
        super().__init__(**kwargs)
        self.config = config
        # Reserve extra slots for mask/pad shift (+2 offset: pad=-2 -> 0, mask=-1 -> 1, bin 0 -> 2...)
        self.num_embeddings = config.n_input_bins + 2
        self.embedding = layers.Embedding(
            self.num_embeddings, config.hidden_size, name="embedding"
        )
        self.enc_norm = layers.LayerNormalization(
            epsilon=config.layer_norm_eps, name="enc_norm"
        )

    def build(self, input_shape: Any) -> None:
        if self.built:
            return
        self.embedding.build(input_shape)
        self.enc_norm.build((*input_shape, self.config.hidden_size))
        super().build(input_shape)

    def call(
        self,
        values: keras.KerasTensor,
        training: Optional[bool] = None,
    ) -> keras.KerasTensor:
        idx = ops.cast(ops.round(ops.cast(values, "float32")) + 2.0, "int32")
        idx = ops.clip(idx, 0, self.num_embeddings - 1)
        return self.enc_norm(self.embedding(idx))

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"config": self.config.to_dict()})
        return config

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "ScGPTCategoryValueEncoder":
        return cls(config=ScGPTConfig.from_dict(config.pop("config")), **config)


@keras.saving.register_keras_serializable(package="keras_bio")
class ScGPTBatchEncoder(layers.Layer):
    """Batch-ID conditioning embedding for multi-batch single-cell integration."""

    def __init__(self, config: ScGPTConfig, **kwargs: Any):
        super().__init__(**kwargs)
        self.config = config
        self.embedding = layers.Embedding(
            max(1, config.num_batch_labels), config.hidden_size, name="embedding"
        )
        self.enc_norm = layers.LayerNormalization(
            epsilon=config.layer_norm_eps, name="enc_norm"
        )

    def build(self, input_shape: Any) -> None:
        if self.built:
            return
        self.embedding.build(input_shape)
        self.enc_norm.build((*input_shape, self.config.hidden_size))
        super().build(input_shape)

    def call(self, batch_labels: keras.KerasTensor) -> keras.KerasTensor:
        return self.enc_norm(self.embedding(ops.cast(batch_labels, "int32")))

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"config": self.config.to_dict()})
        return config

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "ScGPTBatchEncoder":
        return cls(config=ScGPTConfig.from_dict(config.pop("config")), **config)


@keras.saving.register_keras_serializable(package="keras_bio")
class ScGPTSelfAttention(layers.Layer):
    """Multi-head scaled dot-product attention with fused QKV (`in_proj`) projection."""

    def __init__(self, config: ScGPTConfig, **kwargs: Any):
        super().__init__(**kwargs)
        self.config = config
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.hidden_size = config.hidden_size
        self.scale = float(self.head_dim) ** -0.5

        self.in_proj = layers.Dense(3 * self.hidden_size, name="in_proj")
        self.out_proj = layers.Dense(self.hidden_size, name="out_proj")
        self.dropout = layers.Dropout(config.dropout)

    def build(self, input_shape: Any) -> None:
        if self.built:
            return
        self.in_proj.build(input_shape)
        self.out_proj.build(input_shape)
        super().build(input_shape)

    def call(
        self,
        hidden_states: keras.KerasTensor,
        attention_mask: Optional[keras.KerasTensor] = None,
        training: Optional[bool] = None,
        output_attentions: bool = False,
    ) -> Union[keras.KerasTensor, Tuple[keras.KerasTensor, keras.KerasTensor]]:
        shape = ops.shape(hidden_states)
        batch_size, seq_len = shape[0], shape[1]

        qkv = self.in_proj(hidden_states)  # (B, L, 3 * D)
        q, k, v = ops.split(qkv, 3, axis=-1)

        q = ops.transpose(
            ops.reshape(q, (batch_size, seq_len, self.num_heads, self.head_dim)),
            (0, 2, 1, 3),
        )
        k = ops.transpose(
            ops.reshape(k, (batch_size, seq_len, self.num_heads, self.head_dim)),
            (0, 2, 1, 3),
        )
        v = ops.transpose(
            ops.reshape(v, (batch_size, seq_len, self.num_heads, self.head_dim)),
            (0, 2, 1, 3),
        )

        scores = ops.matmul(q, ops.transpose(k, (0, 1, 3, 2))) * self.scale
        if attention_mask is not None:
            mask = ops.cast(attention_mask, scores.dtype)
            if len(attention_mask.shape) == 2:
                mask = ops.expand_dims(ops.expand_dims(mask, axis=1), axis=2)
            elif len(attention_mask.shape) == 3:
                mask = ops.expand_dims(mask, axis=1)
            scores = scores + (1.0 - mask) * -1e9

        attn_probs = self.dropout(ops.softmax(scores, axis=-1), training=training)
        ctx = ops.matmul(attn_probs, v)
        ctx = ops.transpose(ctx, (0, 2, 1, 3))
        ctx = ops.reshape(ctx, (batch_size, seq_len, self.hidden_size))
        out = self.out_proj(ctx)

        if output_attentions:
            return out, attn_probs
        return out

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"config": self.config.to_dict()})
        return config

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "ScGPTSelfAttention":
        return cls(config=ScGPTConfig.from_dict(config.pop("config")), **config)


@keras.saving.register_keras_serializable(package="keras_bio")
class ScGPTTransformerBlock(layers.Layer):
    """scGPT Transformer encoder block (supports Post-LN and Pre-LN schemes)."""

    def __init__(self, config: ScGPTConfig, **kwargs: Any):
        super().__init__(**kwargs)
        self.config = config
        self.pre_norm = config.pre_norm

        self.self_attn = ScGPTSelfAttention(config, name="self_attn")
        self.norm1 = layers.LayerNormalization(
            epsilon=config.layer_norm_eps, name="norm1"
        )
        self.norm2 = layers.LayerNormalization(
            epsilon=config.layer_norm_eps, name="norm2"
        )
        self.linear1 = layers.Dense(config.intermediate_size, name="linear1")
        self.linear2 = layers.Dense(config.hidden_size, name="linear2")
        self.dropout = layers.Dropout(config.dropout)
        self.dropout1 = layers.Dropout(config.dropout)
        self.dropout2 = layers.Dropout(config.dropout)

    def build(self, input_shape: Any) -> None:
        if self.built:
            return
        self.self_attn.build(input_shape)
        self.norm1.build(input_shape)
        self.norm2.build(input_shape)
        self.linear1.build(input_shape)
        self.linear2.build((*input_shape[:-1], self.config.intermediate_size))
        super().build(input_shape)

    def _ffn(
        self, x: keras.KerasTensor, training: Optional[bool] = None
    ) -> keras.KerasTensor:
        h = _apply_activation(self.linear1(x), self.config.hidden_act)
        h = self.dropout(h, training=training)
        return self.dropout2(self.linear2(h), training=training)

    def call(
        self,
        x: keras.KerasTensor,
        attention_mask: Optional[keras.KerasTensor] = None,
        training: Optional[bool] = None,
        output_attentions: bool = False,
    ) -> Union[keras.KerasTensor, Tuple[keras.KerasTensor, keras.KerasTensor]]:
        if self.pre_norm:
            normed = self.norm1(x)
            attn_res = self.self_attn(
                normed,
                attention_mask=attention_mask,
                training=training,
                output_attentions=output_attentions,
            )
            attn_out, attn_probs = attn_res if output_attentions else (attn_res, None)
            x = x + self.dropout1(attn_out, training=training)
            x = x + self._ffn(self.norm2(x), training=training)
        else:
            attn_res = self.self_attn(
                x,
                attention_mask=attention_mask,
                training=training,
                output_attentions=output_attentions,
            )
            attn_out, attn_probs = attn_res if output_attentions else (attn_res, None)
            x = self.norm1(x + self.dropout1(attn_out, training=training))
            x = self.norm2(x + self._ffn(x, training=training))

        if output_attentions:
            return x, attn_probs
        return x

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"config": self.config.to_dict()})
        return config

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "ScGPTTransformerBlock":
        return cls(config=ScGPTConfig.from_dict(config.pop("config")), **config)


@keras.saving.register_keras_serializable(package="keras_bio")
class ScGPTExprDecoder(layers.Layer):
    """Per-gene expression decoder (`fc0 -> LeakyReLU -> fc2 -> LeakyReLU -> fc4`)."""

    def __init__(self, config: ScGPTConfig, **kwargs: Any):
        super().__init__(**kwargs)
        self.config = config
        self.explicit_zero_prob = config.explicit_zero_prob

        self.fc0 = layers.Dense(config.hidden_size, name="fc0")
        self.fc2 = layers.Dense(config.hidden_size, name="fc2")
        self.fc4 = layers.Dense(1, name="fc4")

        if self.explicit_zero_prob:
            self.zero_fc0 = layers.Dense(config.hidden_size, name="zero_fc0")
            self.zero_fc2 = layers.Dense(config.hidden_size, name="zero_fc2")
            self.zero_fc4 = layers.Dense(1, name="zero_fc4")
        else:
            self.zero_fc0 = self.zero_fc2 = self.zero_fc4 = None

    def build(self, input_shape: Any) -> None:
        if self.built:
            return
        self.fc0.build(input_shape)
        self.fc2.build((*input_shape[:-1], self.config.hidden_size))
        self.fc4.build((*input_shape[:-1], self.config.hidden_size))
        if self.explicit_zero_prob:
            self.zero_fc0.build(input_shape)
            self.zero_fc2.build((*input_shape[:-1], self.config.hidden_size))
            self.zero_fc4.build((*input_shape[:-1], self.config.hidden_size))
        super().build(input_shape)

    def call(self, hidden_states: keras.KerasTensor) -> Dict[str, keras.KerasTensor]:
        x = ops.leaky_relu(self.fc0(hidden_states), negative_slope=0.01)
        x = ops.leaky_relu(self.fc2(x), negative_slope=0.01)
        pred = ops.squeeze(self.fc4(x), axis=-1)

        out: Dict[str, keras.KerasTensor] = {"pred": pred}
        if self.explicit_zero_prob:
            z = ops.leaky_relu(self.zero_fc0(hidden_states), negative_slope=0.01)
            z = ops.leaky_relu(self.zero_fc2(z), negative_slope=0.01)
            out["zero_probs"] = ops.sigmoid(ops.squeeze(self.zero_fc4(z), axis=-1))
        return out

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"config": self.config.to_dict()})
        return config

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "ScGPTExprDecoder":
        return cls(config=ScGPTConfig.from_dict(config.pop("config")), **config)


@keras.saving.register_keras_serializable(package="keras_bio")
class ScGPTMVCDecoder(layers.Layer):
    """Masked Value Prediction for Cell (MVC) inner-product expression decoder."""

    def __init__(self, config: ScGPTConfig, **kwargs: Any):
        super().__init__(**kwargs)
        self.config = config
        self.gene2query = layers.Dense(config.hidden_size, name="gene2query")
        self.query_activation = layers.Activation("sigmoid")
        self.W = layers.Dense(config.hidden_size, use_bias=False, name="W")

    def build(self, input_shape: Any) -> None:
        if self.built:
            return
        self.gene2query.build((None, None, self.config.hidden_size))
        self.W.build((None, self.config.hidden_size))
        super().build(input_shape)

    def call(
        self,
        cell_emb: keras.KerasTensor,
        gene_embs: keras.KerasTensor,
    ) -> keras.KerasTensor:
        query_vecs = self.query_activation(self.gene2query(gene_embs))  # (B, L, D)
        proj_cell = ops.expand_dims(self.W(cell_emb), axis=-1)  # (B, D, 1)
        return ops.squeeze(ops.matmul(query_vecs, proj_cell), axis=-1)  # (B, L)

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"config": self.config.to_dict()})
        return config

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "ScGPTMVCDecoder":
        return cls(config=ScGPTConfig.from_dict(config.pop("config")), **config)


@keras.saving.register_keras_serializable(package="keras_bio")
class ScGPTClsDecoder(layers.Layer):
    """Multi-layer cell-type classification decoder (`Dense -> ReLU -> LayerNorm` x N -> `out_layer`)."""

    def __init__(self, config: ScGPTConfig, **kwargs: Any):
        super().__init__(**kwargs)
        self.config = config
        n_hidden = max(1, config.nlayers_cls - 1)
        self.fc_layers = [
            layers.Dense(config.hidden_size, name=f"fc_{i}") for i in range(n_hidden)
        ]
        self.norm_layers = [
            layers.LayerNormalization(epsilon=config.layer_norm_eps, name=f"norm_{i}")
            for i in range(n_hidden)
        ]
        self.out_layer = layers.Dense(config.num_labels, name="out_layer")

    def build(self, input_shape: Any) -> None:
        if self.built:
            return
        cur = input_shape
        for fc, norm in zip(self.fc_layers, self.norm_layers):
            fc.build(cur)
            cur = (*cur[:-1], self.config.hidden_size)
            norm.build(cur)
        self.out_layer.build(cur)
        super().build(input_shape)

    def call(self, cell_emb: keras.KerasTensor) -> keras.KerasTensor:
        x = cell_emb
        for fc, norm in zip(self.fc_layers, self.norm_layers):
            x = norm(ops.relu(fc(x)))
        return self.out_layer(x)

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"config": self.config.to_dict()})
        return config

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "ScGPTClsDecoder":
        return cls(config=ScGPTConfig.from_dict(config.pop("config")), **config)
