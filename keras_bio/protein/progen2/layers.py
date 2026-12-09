"""Multi-backend Keras 3 layers for ProGen2 (GPT-J style parallel Transformer with partial RoPE)."""

import math
from typing import Any, Dict, Optional, Tuple

import keras
from keras import layers, ops
import numpy as np

from keras_bio.protein.progen2.config import ProGen2Config


def fixed_pos_embedding(seq_len: int, dim: int) -> Tuple[Any, Any]:
    """Computes ProGen2 rotary sin/cos tables of shape `[seq_len, dim // 2]`."""
    inv_freq = 1.0 / (10000.0 ** (np.arange(0, dim, 2, dtype=np.float32) / float(dim)))
    positions = np.arange(seq_len, dtype=np.float32)
    sinusoid = np.outer(positions, inv_freq).astype(np.float32)
    return (
        ops.convert_to_tensor(np.sin(sinusoid), dtype="float32"),
        ops.convert_to_tensor(np.cos(sinusoid), dtype="float32"),
    )


def rotate_every_two(x):
    """Interleaved pair rotation `(x0, x1, x2, x3, ...) -> (-x1, x0, -x3, x2, ...)`."""
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    stacked = ops.stack([-x2, x1], axis=-1)
    return ops.reshape(stacked, ops.shape(x))


def apply_progen2_rotary_pos_emb(x, sincos, offset: int = 0):
    """Applies GPT-J / ProGen2 rotary position embeddings to `[B, T, H, D_rot]`."""
    sin, cos = sincos
    t_len = ops.shape(x)[1]
    sin_slice = sin[offset : offset + t_len, :]  # [T, D_rot // 2]
    cos_slice = cos[offset : offset + t_len, :]

    # repeat_interleave(2, axis=-1) -> [1, T, 1, D_rot]
    sin_rep = ops.repeat(sin_slice, 2, axis=-1)[None, :, None, :]
    cos_rep = ops.repeat(cos_slice, 2, axis=-1)[None, :, None, :]
    return (x * cos_rep) + (rotate_every_two(x) * sin_rep)


@keras.saving.register_keras_serializable(package="keras_bio")
class ProGen2Attention(layers.Layer):
    """ProGen2 causal multi-head self-attention with partial RoPE and mp-split QKV."""

    def __init__(self, config: ProGen2Config, **kwargs: Any):
        super().__init__(**kwargs)
        self.supports_masking = True
        self.config = config
        self.embed_dim = int(config.embed_dim)
        self.num_heads = int(config.n_head)
        self.head_dim = self.embed_dim // self.num_heads
        self.rotary_dim = config.rotary_dim
        self.mp_num = int(config.mp_num)
        self.scale_attn = float(math.sqrt(self.head_dim))

        self.qkv_proj = layers.Dense(self.embed_dim * 3, use_bias=False, name="qkv_proj")
        self.out_proj = layers.Dense(self.embed_dim, use_bias=False, name="out_proj")
        self.attn_dropout = layers.Dropout(config.attn_pdrop, name="attn_dropout")
        self.resid_dropout = layers.Dropout(config.resid_pdrop, name="resid_dropout")

    def build(self, input_shape: Any = None) -> None:
        self.qkv_proj.build((None, None, self.embed_dim))
        self.out_proj.build((None, None, self.embed_dim))
        super().build(input_shape)

    def _split_heads(self, x):
        # x: [B, T, mp_num, embed_dim // mp_num] -> [B, T, n_head, head_dim]
        b = ops.shape(x)[0]
        t = ops.shape(x)[1]
        return ops.reshape(x, (b, t, self.num_heads, self.head_dim))

    def call(
        self,
        hidden_states,
        attention_mask=None,
        training: Optional[bool] = None,
    ):
        b = ops.shape(hidden_states)[0]
        t = ops.shape(hidden_states)[1]

        qkv = self.qkv_proj(hidden_states)  # [B, T, 3 * E]
        mp = self.mp_num if (self.embed_dim % self.mp_num == 0) else 1
        qkv_split = ops.reshape(qkv, (b, t, mp, 3 * (self.embed_dim // mp)))

        # Official ProGen2 order is (query, value, key)!
        query, value, key = ops.split(qkv_split, 3, axis=-1)

        query = self._split_heads(query)  # [B, T, H, D]
        key = self._split_heads(key)
        value = self._split_heads(value)
        value = ops.transpose(value, (0, 2, 1, 3))  # [B, H, T, D]

        seq_len_int = int(t) if isinstance(t, int) else self.config.n_positions
        if self.rotary_dim is not None:
            k_rot = key[:, :, :, : self.rotary_dim]
            k_pass = key[:, :, :, self.rotary_dim :]
            q_rot = query[:, :, :, : self.rotary_dim]
            q_pass = query[:, :, :, self.rotary_dim :]

            sincos = fixed_pos_embedding(seq_len_int, self.rotary_dim)
            k_rot = apply_progen2_rotary_pos_emb(k_rot, sincos)
            q_rot = apply_progen2_rotary_pos_emb(q_rot, sincos)

            key = ops.concatenate([k_rot, k_pass], axis=-1)
            query = ops.concatenate([q_rot, q_pass], axis=-1)
        else:
            sincos = fixed_pos_embedding(seq_len_int, self.head_dim)
            key = apply_progen2_rotary_pos_emb(key, sincos)
            query = apply_progen2_rotary_pos_emb(query, sincos)

        query = ops.transpose(query, (0, 2, 1, 3))  # [B, H, T, D]
        key = ops.transpose(key, (0, 2, 1, 3))

        attn_weights = ops.matmul(
            ops.cast(query, "float32"),
            ops.swapaxes(ops.cast(key, "float32"), -1, -2),
        ) / self.scale_attn

        # Causal lower-triangular mask
        causal = ops.tril(ops.ones((t, t), dtype="float32"))[None, None, :, :]
        attn_weights = ops.where(
            causal > 0.5,
            attn_weights,
            ops.full_like(attn_weights, -1e9),
        )

        if attention_mask is not None:
            attn_weights = attn_weights + ops.cast(attention_mask, "float32")

        attn_weights = ops.softmax(attn_weights, axis=-1)
        attn_weights = ops.cast(attn_weights, value.dtype)
        attn_weights = self.attn_dropout(attn_weights, training=training)

        attn_output = ops.matmul(attn_weights, value)  # [B, H, T, D]
        attn_output = ops.transpose(attn_output, (0, 2, 1, 3))
        attn_output = ops.reshape(attn_output, (b, t, self.embed_dim))
        attn_output = self.out_proj(attn_output)
        return self.resid_dropout(attn_output, training=training)

    def get_config(self) -> Dict[str, Any]:
        cfg = super().get_config()
        cfg.update({"config": self.config.to_dict()})
        return cfg

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "ProGen2Attention":
        pg_cfg = ProGen2Config.from_dict(config.pop("config"))
        return cls(config=pg_cfg, **config)


@keras.saving.register_keras_serializable(package="keras_bio")
class ProGen2MLP(layers.Layer):
    """ProGen2 feed-forward network with `gelu_new` (tanh-approx GELU)."""

    def __init__(self, config: ProGen2Config, **kwargs: Any):
        super().__init__(**kwargs)
        self.supports_masking = True
        self.config = config
        self.embed_dim = int(config.embed_dim)
        self.inner_dim = int(config.intermediate_size)
        self.use_approx_gelu = config.activation_function in ("gelu_new", "gelu_fast", "gelu_tanh")

        self.fc_in = layers.Dense(self.inner_dim, use_bias=True, name="fc_in")
        self.fc_out = layers.Dense(self.embed_dim, use_bias=True, name="fc_out")
        self.dropout = layers.Dropout(config.resid_pdrop, name="dropout")

    def build(self, input_shape: Any = None) -> None:
        self.fc_in.build((None, None, self.embed_dim))
        self.fc_out.build((None, None, self.inner_dim))
        super().build(input_shape)

    def call(self, hidden_states, training: Optional[bool] = None):
        h = self.fc_in(hidden_states)
        h = ops.gelu(h, approximate=self.use_approx_gelu)
        h = self.fc_out(h)
        return self.dropout(h, training=training)

    def get_config(self) -> Dict[str, Any]:
        cfg = super().get_config()
        cfg.update({"config": self.config.to_dict()})
        return cfg

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "ProGen2MLP":
        pg_cfg = ProGen2Config.from_dict(config.pop("config"))
        return cls(config=pg_cfg, **config)


@keras.saving.register_keras_serializable(package="keras_bio")
class ProGen2Block(layers.Layer):
    """Parallel GPT-J / ProGen2 Transformer block: `x + attn(ln_1(x)) + mlp(ln_1(x))`."""

    def __init__(self, config: ProGen2Config, **kwargs: Any):
        super().__init__(**kwargs)
        self.supports_masking = True
        self.config = config
        self.ln_1 = layers.LayerNormalization(
            axis=-1, epsilon=config.layer_norm_epsilon, name="ln_1"
        )
        self.attn = ProGen2Attention(config, name="attn")
        self.mlp = ProGen2MLP(config, name="mlp")

    def build(self, input_shape: Any = None) -> None:
        self.ln_1.build((None, None, self.config.embed_dim))
        self.attn.build((None, None, self.config.embed_dim))
        self.mlp.build((None, None, self.config.embed_dim))
        super().build(input_shape)

    def call(
        self,
        hidden_states,
        attention_mask=None,
        training: Optional[bool] = None,
    ):
        residual = hidden_states
        normed = self.ln_1(hidden_states)
        attn_out = self.attn(normed, attention_mask=attention_mask, training=training)
        mlp_out = self.mlp(normed, training=training)
        return attn_out + mlp_out + residual

    def get_config(self) -> Dict[str, Any]:
        cfg = super().get_config()
        cfg.update({"config": self.config.to_dict()})
        return cfg

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "ProGen2Block":
        pg_cfg = ProGen2Config.from_dict(config.pop("config"))
        return cls(config=pg_cfg, **config)


__all__ = [
    "fixed_pos_embedding",
    "rotate_every_two",
    "apply_progen2_rotary_pos_emb",
    "ProGen2Attention",
    "ProGen2MLP",
    "ProGen2Block",
]
