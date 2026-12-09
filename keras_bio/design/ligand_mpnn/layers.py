"""Keras 3 layers for LigandMPNN atomic-context inverse folding.

Implements the exact geometric ligand featurizer (`ProteinFeaturesLigand`) and
ligand-atom graph message-passing layer (`DecLayerJ`) from Dauparas et al.
(*Nature Methods* 2025), reusing the multi-backend `EncLayer`, `DecLayer`,
`PositionalEncodings`, and `PositionWiseFeedForward` primitives from
`keras_bio.design.protein_mpnn`.
"""

from typing import Any, Dict, Optional, Tuple

import keras
from keras import layers, ops
import numpy as np

from keras_bio.design.protein_mpnn.layers import (
    PositionWiseFeedForward,
    PositionalEncodings,
    gather_edges,
)

# Exact periodic-table group (0..18) and period (0..7) lookup tables for atomic numbers 0..118
# Matching `dauparas/LigandMPNN/model_utils.py:ProteinFeaturesLigand.periodic_table_features`
PERIODIC_GROUPS: Tuple[int, ...] = (
    0,
    1, 18,
    1, 2, 13, 14, 15, 16, 17, 18,
    1, 2, 13, 14, 15, 16, 17, 18,
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18,
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18,
    1, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18,
    1, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18,
)
PERIODIC_PERIODS: Tuple[int, ...] = (
    0,
    1, 1,
    2, 2, 2, 2, 2, 2, 2, 2,
    3, 3, 3, 3, 3, 3, 3, 3,
    4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
    5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
    6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
    7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
)


def select_ligand_context_for_backbone(
    backbone_coords: np.ndarray,
    ligand_coords: np.ndarray,
    ligand_atomic_numbers: np.ndarray,
    atom_context_num: int = 25,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Selects the `M = atom_context_num` closest ligand atoms per residue (by virtual C-beta).

    Args:
        backbone_coords: `(L, 4, 3)` float32 `(N, CA, C, O)` backbone coordinates.
        ligand_coords: `(N_lig, 3)` float32 coordinates of all ligand/cofactor/metal atoms.
        ligand_atomic_numbers: `(N_lig,)` int32 periodic-table atomic numbers (`1..118`).
        atom_context_num: Context window size `M` per residue (default 25).

    Returns:
        Tuple `(Y, Y_t, Y_m)` of shapes `(L, M, 3)` float32, `(L, M)` int32, `(L, M)` float32.
    """
    L = backbone_coords.shape[0]
    M = int(atom_context_num)
    Y = np.zeros((L, M, 3), dtype=np.float32)
    Y_t = np.zeros((L, M), dtype=np.int32)
    Y_m = np.zeros((L, M), dtype=np.float32)

    n_lig = int(ligand_coords.shape[0])
    if n_lig == 0:
        return Y, Y_t, Y_m

    N = backbone_coords[:, 0, :]
    Ca = backbone_coords[:, 1, :]
    C = backbone_coords[:, 2, :]
    b = Ca - N
    c = C - Ca
    a = np.cross(b, c)
    Cb = -0.58273431 * a + 0.56802827 * b - 0.54067466 * c + Ca  # (L, 3)

    # Pairwise squared distance from each residue's Cb to every ligand atom: (L, N_lig)
    diff = Cb[:, None, :] - ligand_coords[None, :, :]
    dist_sq = np.sum(diff**2, axis=-1)

    k = min(M, n_lig)
    # argsort ascending to pick exact k closest atoms per residue
    order = np.argsort(dist_sq, axis=-1)[:, :k]
    Y[:, :k, :] = ligand_coords[order]
    Y_t[:, :k] = np.clip(ligand_atomic_numbers[order], 0, 118)
    Y_m[:, :k] = 1.0
    return Y, Y_t, Y_m


@keras.saving.register_keras_serializable(package="keras_bio")
class ProteinFeaturesLigand(layers.Layer):
    """Extracts backbone graph edges + protein-to-ligand and ligand-to-ligand features."""

    def __init__(
        self,
        edge_features: int = 128,
        node_features: int = 128,
        num_positional_embeddings: int = 16,
        num_rbf: int = 16,
        top_k: int = 32,
        max_relative_feature: int = 32,
        augment_eps: float = 0.0,
        atom_context_num: int = 25,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.edge_features = int(edge_features)
        self.node_features = int(node_features)
        self.num_positional_embeddings = int(num_positional_embeddings)
        self.num_rbf = int(num_rbf)
        self.top_k = int(top_k)
        self.max_relative_feature = int(max_relative_feature)
        self.augment_eps = float(augment_eps)
        self.atom_context_num = int(atom_context_num)

        self.embeddings = PositionalEncodings(
            num_embeddings=self.num_positional_embeddings,
            max_relative_feature=self.max_relative_feature,
            name="embeddings",
        )
        self.edge_embedding = layers.Dense(
            self.edge_features, use_bias=False, name="edge_embedding"
        )
        self.norm_edges = layers.LayerNormalization(
            axis=-1, epsilon=1e-5, name="norm_edges"
        )

        self.node_project_down = layers.Dense(
            self.node_features, use_bias=True, name="node_project_down"
        )
        self.norm_nodes = layers.LayerNormalization(
            axis=-1, epsilon=1e-5, name="norm_nodes"
        )
        self.type_linear = layers.Dense(64, use_bias=True, name="type_linear")

        self.y_nodes = layers.Dense(
            self.node_features, use_bias=False, name="y_nodes"
        )
        self.y_edges = layers.Dense(
            self.node_features, use_bias=False, name="y_edges"
        )
        self.norm_y_edges = layers.LayerNormalization(
            axis=-1, epsilon=1e-5, name="norm_y_edges"
        )
        self.norm_y_nodes = layers.LayerNormalization(
            axis=-1, epsilon=1e-5, name="norm_y_nodes"
        )

        self._d_mu = np.linspace(2.0, 22.0, self.num_rbf, dtype=np.float32)
        self._d_sigma = float((22.0 - 2.0) / self.num_rbf)
        self._groups_np = np.array(PERIODIC_GROUPS, dtype=np.int32)
        self._periods_np = np.array(PERIODIC_PERIODS, dtype=np.int32)

    def _dist(
        self, X_ca: keras.KerasTensor, mask: keras.KerasTensor, eps: float = 1e-6
    ) -> Tuple[keras.KerasTensor, keras.KerasTensor]:
        mask_2d = ops.expand_dims(mask, axis=1) * ops.expand_dims(mask, axis=2)
        dX = ops.expand_dims(X_ca, axis=1) - ops.expand_dims(X_ca, axis=2)
        D = mask_2d * ops.sqrt(ops.sum(ops.square(dX), axis=3) + eps)
        D_max = ops.max(D, axis=-1, keepdims=True)
        D_adjust = D + (1.0 - mask_2d) * D_max
        L = ops.shape(X_ca)[1]
        k = ops.minimum(self.top_k, L)
        neg_d_neighbors, e_idx = ops.top_k(-D_adjust, k=k, sorted=True)
        return -neg_d_neighbors, ops.cast(e_idx, "int32")

    def _rbf(self, D: keras.KerasTensor) -> keras.KerasTensor:
        d_mu = ops.convert_to_tensor(self._d_mu, dtype=D.dtype)
        return ops.exp(-ops.square((ops.expand_dims(D, axis=-1) - d_mu) / self._d_sigma))

    def _get_rbf(
        self, A: keras.KerasTensor, B: keras.KerasTensor, e_idx: keras.KerasTensor
    ) -> keras.KerasTensor:
        diff = ops.expand_dims(A, axis=2) - ops.expand_dims(B, axis=1)
        D_ab = ops.sqrt(ops.sum(ops.square(diff), axis=-1) + 1e-6)
        D_nbrs = gather_edges(ops.expand_dims(D_ab, axis=-1), e_idx)[..., 0]
        return self._rbf(D_nbrs)

    def _make_angle_features(
        self,
        A: keras.KerasTensor,
        B: keras.KerasTensor,
        C: keras.KerasTensor,
        Y: keras.KerasTensor,
    ) -> keras.KerasTensor:
        """Computes 4D spherical orientation features of ligand atoms `Y` in residue `(N, CA, C)` frame."""
        v1 = A - B
        v2 = C - B
        e1 = v1 / ops.maximum(ops.sqrt(ops.sum(ops.square(v1), axis=-1, keepdims=True)), 1e-12)
        e1_v2_dot = ops.sum(e1 * v2, axis=-1, keepdims=True)
        u2 = v2 - e1 * e1_v2_dot
        e2 = u2 / ops.maximum(ops.sqrt(ops.sum(ops.square(u2), axis=-1, keepdims=True)), 1e-12)
        e3 = ops.cross(e1, e2)
        # R_residue: (B, L, 3, 3) with columns (e1, e2, e3)
        R_res = ops.stack([e1, e2, e3], axis=-1)
        rel = Y - ops.expand_dims(B, axis=2)  # (B, L, M, 3)
        local_vec = ops.einsum("blqp,blyq->blyp", R_res, rel)

        rxy = ops.sqrt(
            ops.square(local_vec[..., 0]) + ops.square(local_vec[..., 1]) + 1e-8
        )
        f1 = local_vec[..., 0] / rxy
        f2 = local_vec[..., 1] / rxy
        rxyz = ops.sqrt(ops.sum(ops.square(local_vec), axis=-1)) + 1e-8
        f3 = rxy / rxyz
        f4 = local_vec[..., 2] / rxyz
        return ops.stack([f1, f2, f3, f4], axis=-1)

    def call(
        self,
        X: keras.KerasTensor,
        mask: keras.KerasTensor,
        residue_idx: keras.KerasTensor,
        chain_labels: keras.KerasTensor,
        Y: keras.KerasTensor,
        Y_t: keras.KerasTensor,
        Y_m: keras.KerasTensor,
        training: Optional[bool] = None,
    ) -> Tuple[
        keras.KerasTensor,
        keras.KerasTensor,
        keras.KerasTensor,
        keras.KerasTensor,
        keras.KerasTensor,
        keras.KerasTensor,
    ]:
        if training and self.augment_eps > 0.0:
            X = X + self.augment_eps * keras.random.normal(ops.shape(X), dtype=X.dtype)
            Y = Y + self.augment_eps * keras.random.normal(ops.shape(Y), dtype=Y.dtype)

        N = X[:, :, 0, :]
        Ca = X[:, :, 1, :]
        C = X[:, :, 2, :]
        O = X[:, :, 3, :]

        b = Ca - N
        c = C - Ca
        a = ops.cross(b, c)
        Cb = -0.58273431 * a + 0.56802827 * b - 0.54067466 * c + Ca

        d_neighbors, e_idx = self._dist(Ca, mask)

        rbf_all = [
            self._rbf(d_neighbors),
            self._get_rbf(N, N, e_idx),
            self._get_rbf(C, C, e_idx),
            self._get_rbf(O, O, e_idx),
            self._get_rbf(Cb, Cb, e_idx),
            self._get_rbf(Ca, N, e_idx),
            self._get_rbf(Ca, C, e_idx),
            self._get_rbf(Ca, O, e_idx),
            self._get_rbf(Ca, Cb, e_idx),
            self._get_rbf(N, C, e_idx),
            self._get_rbf(N, O, e_idx),
            self._get_rbf(N, Cb, e_idx),
            self._get_rbf(Cb, C, e_idx),
            self._get_rbf(Cb, O, e_idx),
            self._get_rbf(O, C, e_idx),
            self._get_rbf(N, Ca, e_idx),
            self._get_rbf(C, Ca, e_idx),
            self._get_rbf(O, Ca, e_idx),
            self._get_rbf(Cb, Ca, e_idx),
            self._get_rbf(C, N, e_idx),
            self._get_rbf(O, N, e_idx),
            self._get_rbf(Cb, N, e_idx),
            self._get_rbf(C, Cb, e_idx),
            self._get_rbf(O, Cb, e_idx),
            self._get_rbf(C, O, e_idx),
        ]
        rbf_cat = ops.concatenate(rbf_all, axis=-1)

        offset = ops.expand_dims(residue_idx, axis=2) - ops.expand_dims(
            residue_idx, axis=1
        )
        offset = gather_edges(ops.expand_dims(offset, axis=-1), e_idx)[..., 0]

        same_chain = ops.cast(
            ops.equal(
                ops.expand_dims(chain_labels, axis=2),
                ops.expand_dims(chain_labels, axis=1),
            ),
            "int32",
        )
        e_chains = gather_edges(ops.expand_dims(same_chain, axis=-1), e_idx)[..., 0]
        e_pos = self.embeddings(offset, e_chains)

        E = self.norm_edges(self.edge_embedding(ops.concatenate([e_pos, rbf_cat], axis=-1)))

        # Periodic-table 147-dim atomic encoding: [Z (120), group (19), period (8)]
        y_t_int = ops.clip(ops.cast(Y_t, "int32"), 0, 118)
        groups_tbl = ops.convert_to_tensor(self._groups_np, dtype="int32")
        periods_tbl = ops.convert_to_tensor(self._periods_np, dtype="int32")
        y_g = ops.take(groups_tbl, y_t_int)
        y_p = ops.take(periods_tbl, y_t_int)

        y_t_1hot_raw = ops.concatenate(
            [
                ops.one_hot(y_t_int, 120, dtype=X.dtype),
                ops.one_hot(y_g, 19, dtype=X.dtype),
                ops.one_hot(y_p, 8, dtype=X.dtype),
            ],
            axis=-1,
        )  # (B, L, M, 147)
        y_t_proj = self.type_linear(y_t_1hot_raw)  # (B, L, M, 64)

        def _bb_to_y_rbf(atom_xyz):
            d = ops.sqrt(
                ops.sum(ops.square(ops.expand_dims(atom_xyz, axis=2) - Y), axis=-1)
                + 1e-6
            )
            return self._rbf(d)

        f_angles = self._make_angle_features(N, Ca, C, Y)  # (B, L, M, 4)
        d_all = ops.concatenate(
            [
                _bb_to_y_rbf(N),
                _bb_to_y_rbf(Ca),
                _bb_to_y_rbf(C),
                _bb_to_y_rbf(O),
                _bb_to_y_rbf(Cb),
                y_t_proj,
                f_angles,
            ],
            axis=-1,
        )  # (B, L, M, 148)
        V = self.norm_nodes(self.node_project_down(d_all))

        y_dist = ops.sqrt(
            ops.sum(
                ops.square(ops.expand_dims(Y, axis=3) - ops.expand_dims(Y, axis=2)),
                axis=-1,
            )
            + 1e-6
        )  # (B, L, M, M)
        Y_edges = self.norm_y_edges(self.y_edges(self._rbf(y_dist)))
        Y_nodes = self.norm_y_nodes(self.y_nodes(y_t_1hot_raw))

        return V, E, e_idx, Y_nodes, Y_edges, Y_m

    def get_config(self) -> Dict[str, Any]:
        cfg = super().get_config()
        cfg.update(
            {
                "edge_features": self.edge_features,
                "node_features": self.node_features,
                "num_positional_embeddings": self.num_positional_embeddings,
                "num_rbf": self.num_rbf,
                "top_k": self.top_k,
                "max_relative_feature": self.max_relative_feature,
                "augment_eps": self.augment_eps,
                "atom_context_num": self.atom_context_num,
            }
        )
        return cfg


@keras.saving.register_keras_serializable(package="keras_bio")
class DecLayerJ(layers.Layer):
    """Ligand-atom message-passing layer operating on 4D/5D `(B, L, M, M, D)` ligand graphs."""

    def __init__(
        self,
        num_hidden: int,
        num_in: int,
        dropout: float = 0.0,
        scale: float = 30.0,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.num_hidden = int(num_hidden)
        self.num_in = int(num_in)
        self.dropout_rate = float(dropout)
        self.scale = float(scale)

        self.dropout1 = layers.Dropout(self.dropout_rate, name="dropout1")
        self.dropout2 = layers.Dropout(self.dropout_rate, name="dropout2")
        self.norm1 = layers.LayerNormalization(axis=-1, epsilon=1e-5, name="norm1")
        self.norm2 = layers.LayerNormalization(axis=-1, epsilon=1e-5, name="norm2")

        self.W1 = layers.Dense(self.num_hidden, use_bias=True, name="W1")
        self.W2 = layers.Dense(self.num_hidden, use_bias=True, name="W2")
        self.W3 = layers.Dense(self.num_hidden, use_bias=True, name="W3")
        self.dense = PositionWiseFeedForward(
            self.num_hidden, self.num_hidden * 4, name="dense"
        )

    def call(
        self,
        h_V: keras.KerasTensor,
        h_E: keras.KerasTensor,
        mask_V: Optional[keras.KerasTensor] = None,
        mask_attend: Optional[keras.KerasTensor] = None,
        training: Optional[bool] = None,
    ) -> keras.KerasTensor:
        # h_V: (B, L, M, D), h_E: (B, L, M, M, num_in)
        m_size = ops.shape(h_E)[3]
        h_v_exp = ops.repeat(ops.expand_dims(h_V, axis=-2), m_size, axis=-2)
        h_ev = ops.concatenate([h_v_exp, h_E], axis=-1)

        h_msg = self.W3(
            ops.gelu(self.W2(ops.gelu(self.W1(h_ev), approximate=False)), approximate=False)
        )
        if mask_attend is not None:
            h_msg = ops.expand_dims(ops.cast(mask_attend, h_msg.dtype), axis=-1) * h_msg
        dh = ops.sum(h_msg, axis=-2) / self.scale
        h_V = self.norm1(h_V + self.dropout1(dh, training=training))

        dh = self.dense(h_V)
        h_V = self.norm2(h_V + self.dropout2(dh, training=training))
        if mask_V is not None:
            h_V = ops.expand_dims(ops.cast(mask_V, h_V.dtype), axis=-1) * h_V
        return h_V

    def get_config(self) -> Dict[str, Any]:
        cfg = super().get_config()
        cfg.update(
            {
                "num_hidden": self.num_hidden,
                "num_in": self.num_in,
                "dropout": self.dropout_rate,
                "scale": self.scale,
            }
        )
        return cfg
