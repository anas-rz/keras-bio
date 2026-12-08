"""Multi-backend Keras 3 layers for SE(3) Frame Diffusion (FrameDiff-style).

Reuses `EsmFoldInvariantPointAttention`, `EsmFoldBackboneUpdate`, and
`EsmFoldStructureModuleTransition` from `keras_bio.structure.esmfold.layers`.
"""

import math
from typing import Any, Dict, Optional

import keras
from keras import layers, ops
import numpy as np

from keras_bio.design.frame_diffusion.config import FrameDiffusionConfig
from keras_bio.structure.esmfold.geometry import Rigid, Rotation, quat_to_rot
from keras_bio.structure.esmfold.layers import (
    EsmFoldBackboneUpdate,
    EsmFoldInvariantPointAttention,
    EsmFoldStructureModuleTransition,
)


def _sinusoidal_embedding(positions, dim: int, max_period: float = 10000.0):
    """Computes sinusoidal embeddings of shape `[..., dim]` for 1D positions/times."""
    half = dim // 2
    freqs = ops.convert_to_tensor(
        np.exp(-math.log(max_period) * np.arange(half, dtype=np.float32) / max(half, 1)),
        dtype="float32",
    )
    args = ops.expand_dims(ops.cast(positions, "float32"), axis=-1) * freqs
    emb = ops.concatenate([ops.sin(args), ops.cos(args)], axis=-1)
    if dim % 2 == 1:
        emb = ops.pad(emb, [(0, 0)] * (len(ops.shape(emb)) - 1) + [(0, 1)])
    return emb


@keras.saving.register_keras_serializable(package="keras_bio")
class FrameNodeEmbedder(layers.Layer):
    """Embeds residue sequence index, diffusion timestep `t`, and optional motif mask."""

    def __init__(self, node_dim: int, **kwargs: Any):
        super().__init__(**kwargs)
        self.supports_masking = True
        self.node_dim = int(node_dim)
        self.pos_dim = self.node_dim // 2
        self.time_dim = self.node_dim // 2

        self.mlp_1 = layers.Dense(self.node_dim, activation="relu", name="mlp_1")
        self.mlp_2 = layers.Dense(self.node_dim, name="mlp_2")
        self.norm = layers.LayerNormalization(axis=-1, epsilon=1e-5, name="norm")

    def call(self, seq_idx, t, fixed_mask=None):
        """Returns node embeddings `[B, L, node_dim]`."""
        pos_emb = _sinusoidal_embedding(seq_idx, self.pos_dim)
        t_scaled = ops.cast(t, "float32") * 1000.0
        # Broadcast t to [B, L]
        if len(ops.shape(t_scaled)) == 1:
            t_scaled = ops.broadcast_to(
                ops.expand_dims(t_scaled, axis=1), ops.shape(seq_idx)
            )
        time_emb = _sinusoidal_embedding(t_scaled, self.time_dim)

        if fixed_mask is None:
            fixed_feat = ops.zeros(ops.shape(seq_idx) + (1,), dtype="float32")
        else:
            fixed_feat = ops.expand_dims(ops.cast(fixed_mask, "float32"), axis=-1)

        feats = ops.concatenate([pos_emb, time_emb, fixed_feat], axis=-1)
        return self.norm(self.mlp_2(self.mlp_1(feats)))

    def get_config(self) -> Dict[str, Any]:
        cfg = super().get_config()
        cfg.update({"node_dim": self.node_dim})
        return cfg


@keras.saving.register_keras_serializable(package="keras_bio")
class FrameEdgeEmbedder(layers.Layer):
    """Embeds pairwise relative sequence offsets, C-alpha distances, and self-conditioning."""

    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        num_rbf: int = 22,
        max_rel_pos: int = 32,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.supports_masking = True
        self.node_dim = int(node_dim)
        self.edge_dim = int(edge_dim)
        self.num_rbf = int(num_rbf)
        self.max_rel_pos = int(max_rel_pos)

        self.proj_i = layers.Dense(self.edge_dim // 2, name="proj_i")
        self.proj_j = layers.Dense(self.edge_dim // 2, name="proj_j")
        self.rel_pos_emb = layers.Embedding(
            input_dim=2 * self.max_rel_pos + 1,
            output_dim=self.edge_dim // 2,
            name="rel_pos_emb",
        )
        self.mlp_1 = layers.Dense(self.edge_dim, activation="relu", name="mlp_1")
        self.mlp_2 = layers.Dense(self.edge_dim, name="mlp_2")
        self.norm = layers.LayerNormalization(axis=-1, epsilon=1e-5, name="norm")

    def _dist_rbf(self, coords):
        diff = ops.expand_dims(coords, axis=2) - ops.expand_dims(coords, axis=1)
        dist = ops.sqrt(ops.sum(ops.square(diff), axis=-1) + 1e-6)  # [B, L, L]
        centers = ops.convert_to_tensor(
            np.linspace(1.0, 22.0, self.num_rbf, dtype=np.float32)[None, None, None, :]
        )
        sigma = 21.0 / max(self.num_rbf, 1)
        return ops.exp(-ops.square((ops.expand_dims(dist, axis=-1) - centers) / sigma))

    def call(self, node_emb, ca_coords, seq_idx, self_cond_ca=None):
        """Returns pairwise edge embeddings `[B, L, L, edge_dim]`."""
        p_i = ops.expand_dims(self.proj_i(node_emb), axis=2)
        p_j = ops.expand_dims(self.proj_j(node_emb), axis=1)
        b = ops.shape(node_emb)[0]
        seq_len = ops.shape(node_emb)[1]
        half_e = self.edge_dim // 2
        outer = ops.concatenate(
            [
                ops.broadcast_to(p_i, (b, seq_len, seq_len, half_e)),
                ops.broadcast_to(p_j, (b, seq_len, seq_len, half_e)),
            ],
            axis=-1,
        )

        rel_pos = ops.expand_dims(seq_idx, axis=2) - ops.expand_dims(seq_idx, axis=1)
        rel_pos = ops.clip(rel_pos, -self.max_rel_pos, self.max_rel_pos) + self.max_rel_pos
        rel_feat = self.rel_pos_emb(ops.cast(rel_pos, "int32"))

        rbf_t = self._dist_rbf(ca_coords)
        if self_cond_ca is None:
            rbf_sc = ops.zeros_like(rbf_t)
        else:
            rbf_sc = self._dist_rbf(self_cond_ca)

        feats = ops.concatenate([outer, rel_feat, rbf_t, rbf_sc], axis=-1)
        return self.norm(self.mlp_2(self.mlp_1(feats)))

    def get_config(self) -> Dict[str, Any]:
        cfg = super().get_config()
        cfg.update(
            {
                "node_dim": self.node_dim,
                "edge_dim": self.edge_dim,
                "num_rbf": self.num_rbf,
                "max_rel_pos": self.max_rel_pos,
            }
        )
        return cfg


@keras.saving.register_keras_serializable(package="keras_bio")
class IPADiffusionBlock(layers.Layer):
    """Single SE(3) FrameDiff block: IPA -> Seq Transformer -> BackboneUpdate -> EdgeUpdate."""

    def __init__(self, config: FrameDiffusionConfig, **kwargs: Any):
        super().__init__(**kwargs)
        self.supports_masking = True
        self._allow_non_tensor_positional_args = True
        self.config = config

        self.ipa = EsmFoldInvariantPointAttention(
            sequence_dim=config.node_dim,
            pairwise_dim=config.edge_dim,
            ipa_dim=config.ipa_dim,
            num_heads=config.num_heads_ipa,
            num_qk_points=config.num_qk_points,
            num_v_points=config.num_v_points,
            name="ipa",
        )
        self.ipa_norm = layers.LayerNormalization(axis=-1, epsilon=1e-5, name="ipa_norm")
        self.seq_mha = layers.MultiHeadAttention(
            num_heads=config.num_transformer_heads,
            key_dim=max(1, config.node_dim // config.num_transformer_heads),
            dropout=config.dropout,
            name="seq_mha",
        )
        self.seq_norm = layers.LayerNormalization(axis=-1, epsilon=1e-5, name="seq_norm")
        self.transition = EsmFoldStructureModuleTransition(
            sequence_dim=config.node_dim,
            num_layers=1,
            dropout_rate=config.dropout,
            name="transition",
        )
        self.bb_update = EsmFoldBackboneUpdate(config.node_dim, name="bb_update")

        # Pairwise edge update from updated node embeddings
        self.edge_down = layers.Dense(config.edge_dim // 2, name="edge_down")
        self.edge_mlp_1 = layers.Dense(config.edge_dim, activation="relu", name="edge_mlp_1")
        self.edge_mlp_2 = layers.Dense(config.edge_dim, name="edge_mlp_2")
        self.edge_norm = layers.LayerNormalization(axis=-1, epsilon=1e-5, name="edge_norm")

    def call(
        self,
        s,
        z,
        rigids: Rigid,
        mask,
        fixed_mask=None,
        training: Optional[bool] = None,
    ):
        # 1. Invariant Point Attention
        s = self.ipa_norm(s + self.ipa(s, z, rigids, mask))

        # 2. Sequence self-attention
        attn_mask = ops.cast(
            ops.expand_dims(mask, axis=1) * ops.expand_dims(mask, axis=2) > 0.5,
            "bool",
        )
        s = self.seq_norm(
            s + self.seq_mha(s, s, attention_mask=attn_mask, training=training)
        )
        s = self.transition(s)
        s = s * ops.expand_dims(mask, axis=-1)

        # 3. SE(3) rigid frame update (zeroed on fixed motif positions)
        update_vec = self.bb_update(s)
        if fixed_mask is not None:
            design_mask = 1.0 - ops.expand_dims(ops.cast(fixed_mask, s.dtype), axis=-1)
            update_vec = update_vec * design_mask
        update_vec = update_vec * ops.expand_dims(mask, axis=-1)

        # Compose 6D update (3D quaternion vector + 3D local translation) onto rot_mats-based Rigid
        b_vec = update_vec[..., :3]
        t_vec = update_vec[..., 3:]
        ones = ops.ones_like(b_vec[..., :1])
        q_raw = ops.concatenate([ones, b_vec], axis=-1)
        q_norm = q_raw / ops.sqrt(ops.sum(ops.square(q_raw), axis=-1, keepdims=True) + 1e-8)
        delta_rot = quat_to_rot(q_norm)
        new_rot_mats = ops.matmul(rigids.get_rots().get_rot_mats(), delta_rot)
        new_trans = rigids.get_trans() + rigids.get_rots().apply(t_vec)
        rigids = Rigid(Rotation(rot_mats=new_rot_mats), new_trans)

        # 4. Edge update
        s_down = self.edge_down(s)
        b = ops.shape(s)[0]
        seq_len = ops.shape(s)[1]
        half_e = self.config.edge_dim // 2
        e_in = ops.concatenate(
            [
                z,
                ops.broadcast_to(ops.expand_dims(s_down, axis=2), (b, seq_len, seq_len, half_e)),
                ops.broadcast_to(ops.expand_dims(s_down, axis=1), (b, seq_len, seq_len, half_e)),
            ],
            axis=-1,
        )
        z = self.edge_norm(z + self.edge_mlp_2(self.edge_mlp_1(e_in)))
        pair_mask = ops.expand_dims(mask, axis=2) * ops.expand_dims(mask, axis=1)
        z = z * ops.expand_dims(pair_mask, axis=-1)
        return s, z, rigids

    def get_config(self) -> Dict[str, Any]:
        cfg = super().get_config()
        cfg.update({"config": self.config.to_dict()})
        return cfg

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "IPADiffusionBlock":
        fd_cfg = FrameDiffusionConfig.from_dict(config.pop("config"))
        return cls(config=fd_cfg, **config)


__all__ = [
    "FrameNodeEmbedder",
    "FrameEdgeEmbedder",
    "IPADiffusionBlock",
]
