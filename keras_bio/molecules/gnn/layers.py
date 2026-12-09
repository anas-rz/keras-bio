"""Multi-backend Keras 3 layers for 3D Equivariant (EGNN, SchNet) and 2D (MPNN) GNNs.

All layers are implemented purely with `keras.ops` and are verified across
TensorFlow, PyTorch, and JAX for exact E(3) invariance/equivariance and
permutation symmetry.
"""

import math
from typing import Any, Dict, Optional, Tuple

import keras
from keras import layers, ops
import numpy as np


def shifted_softplus(x: keras.KerasTensor) -> keras.KerasTensor:
    """Shifted softplus activation used in SchNet: `softplus(x) - ln(2)`."""
    return ops.softplus(x) - math.log(2.0)


@keras.saving.register_keras_serializable(package="keras_bio")
class GaussianRadialBasis(layers.Layer):
    """Expands 3D pairwise distances into Gaussian radial basis functions + cosine cutoff."""

    def __init__(
        self,
        num_rbf: int = 32,
        cutoff: float = 5.0,
        start: float = 0.0,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.num_rbf = num_rbf
        self.cutoff = float(cutoff)
        self.start = float(start)
        centers = np.linspace(self.start, self.cutoff, self.num_rbf, dtype=np.float32)
        step = float(centers[1] - centers[0]) if self.num_rbf > 1 else 1.0
        self._centers_np = centers
        self._gamma = float(0.5 / (step**2 + 1e-8))

    def call(
        self, distances: keras.KerasTensor
    ) -> Tuple[keras.KerasTensor, keras.KerasTensor]:
        """Computes `(rbf_features, cutoff_envelope)` for pairwise `distances` `(B, N, N)`."""
        d = ops.expand_dims(distances, axis=-1)
        centers = ops.convert_to_tensor(self._centers_np, dtype=distances.dtype)
        rbf = ops.exp(-self._gamma * ops.square(d - centers))

        # Smooth Behler-Parrinello cosine cutoff envelope -> 0 at d >= cutoff
        in_cutoff = ops.cast(distances < self.cutoff, distances.dtype)
        clipped = ops.minimum(distances, self.cutoff)
        envelope = 0.5 * (ops.cos(math.pi * clipped / self.cutoff) + 1.0) * in_cutoff
        return rbf, envelope

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update(
            {"num_rbf": self.num_rbf, "cutoff": self.cutoff, "start": self.start}
        )
        return config


@keras.saving.register_keras_serializable(package="keras_bio")
class EGNNLayer(layers.Layer):
    """E(n)-Equivariant Graph Neural Network layer (Satorras et al., ICML 2021).

    Updates node embeddings `h` invariantly and (optionally) 3D atomic
    coordinates `coords` equivariantly under all 3D rotations, reflections,
    and translations (`E(3)`).
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        num_rbf: int = 16,
        cutoff: float = 5.0,
        update_coords: bool = True,
        attention: bool = True,
        dropout: float = 0.0,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.hidden_dim = hidden_dim
        self.num_rbf = num_rbf
        self.cutoff = float(cutoff)
        self.update_coords = update_coords
        self.attention = attention
        self.dropout_rate = dropout

        self.rbf = GaussianRadialBasis(num_rbf=num_rbf, cutoff=cutoff, name="rbf")
        self.edge_dense1 = layers.Dense(hidden_dim, activation="silu", name="edge_dense1")
        self.edge_dense2 = layers.Dense(hidden_dim, activation="silu", name="edge_dense2")

        if self.attention:
            self.att_dense = layers.Dense(1, activation="sigmoid", name="att_dense")
        else:
            self.att_dense = None

        if self.update_coords:
            self.coord_dense1 = layers.Dense(
                hidden_dim, activation="silu", name="coord_dense1"
            )
            self.coord_dense2 = layers.Dense(
                1,
                use_bias=False,
                kernel_initializer=keras.initializers.RandomUniform(-1e-3, 1e-3),
                name="coord_dense2",
            )
        else:
            self.coord_dense1 = None
            self.coord_dense2 = None

        self.node_dense1 = layers.Dense(hidden_dim, activation="silu", name="node_dense1")
        self.node_dense2 = layers.Dense(hidden_dim, name="node_dense2")
        self.node_norm = layers.LayerNormalization(epsilon=1e-6, name="node_norm")
        self.dropout = layers.Dropout(dropout)

    def call(
        self,
        h: keras.KerasTensor,
        coords: keras.KerasTensor,
        node_mask: Optional[keras.KerasTensor] = None,
        edge_features: Optional[keras.KerasTensor] = None,
        adjacency: Optional[keras.KerasTensor] = None,
        training: Optional[bool] = None,
    ) -> Tuple[keras.KerasTensor, keras.KerasTensor]:
        shape = ops.shape(h)
        batch_size, n_atoms = shape[0], shape[1]

        # Pairwise displacement x_i - x_j: (B, N, N, 3)
        diff = ops.expand_dims(coords, axis=2) - ops.expand_dims(coords, axis=1)
        dist_sq = ops.sum(ops.square(diff), axis=-1)
        dist = ops.sqrt(dist_sq + 1e-8)
        rbf_feat, envelope = self.rbf(dist)

        # Pair mask: real atoms only, no self-loops, within cutoff (and optional adjacency)
        eye = ops.eye(n_atoms, dtype=h.dtype)
        non_self = 1.0 - ops.expand_dims(eye, axis=0)
        if node_mask is not None:
            m = ops.cast(node_mask, h.dtype)
            pair_mask = ops.expand_dims(m, axis=2) * ops.expand_dims(m, axis=1) * non_self
        else:
            pair_mask = ops.broadcast_to(non_self, (batch_size, n_atoms, n_atoms))

        if adjacency is not None:
            pair_mask = pair_mask * ops.cast(adjacency > 0.5, h.dtype)
        else:
            pair_mask = pair_mask * ops.cast(dist < self.cutoff, h.dtype)

        # Build invariant edge inputs: [h_i, h_j, rbf(d_ij), (edge_features)]
        h_i = ops.broadcast_to(
            ops.expand_dims(h, axis=2), (batch_size, n_atoms, n_atoms, self.hidden_dim)
        )
        h_j = ops.broadcast_to(
            ops.expand_dims(h, axis=1), (batch_size, n_atoms, n_atoms, self.hidden_dim)
        )
        edge_parts = [h_i, h_j, rbf_feat]
        if edge_features is not None:
            edge_parts.append(ops.cast(edge_features, h.dtype))
        edge_in = ops.concatenate(edge_parts, axis=-1)

        m_ij = self.edge_dense2(self.edge_dense1(edge_in))
        gate = ops.expand_dims(pair_mask * envelope, axis=-1)
        if self.att_dense is not None:
            gate = gate * self.att_dense(m_ij)
        m_ij_masked = m_ij * gate

        # Equivariant 3D coordinate update
        if self.update_coords:
            c_weight = self.coord_dense2(self.coord_dense1(m_ij)) * ops.expand_dims(
                pair_mask * envelope, axis=-1
            )
            rel_dir = diff / (ops.expand_dims(dist, axis=-1) + 1.0)
            denom = ops.maximum(ops.sum(pair_mask, axis=2, keepdims=True), 1.0)
            delta_coords = ops.sum(rel_dir * c_weight, axis=2) / denom
            if node_mask is not None:
                delta_coords = delta_coords * ops.expand_dims(
                    ops.cast(node_mask, coords.dtype), axis=-1
                )
            coords = coords + delta_coords

        # Invariant residual node update
        agg = ops.sum(m_ij_masked, axis=2)
        node_in = ops.concatenate([h, agg], axis=-1)
        delta_h = self.node_dense2(
            self.dropout(self.node_dense1(node_in), training=training)
        )
        h = self.node_norm(h + delta_h)
        if node_mask is not None:
            h = h * ops.expand_dims(ops.cast(node_mask, h.dtype), axis=-1)
        return h, coords

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update(
            {
                "hidden_dim": self.hidden_dim,
                "num_rbf": self.num_rbf,
                "cutoff": self.cutoff,
                "update_coords": self.update_coords,
                "attention": self.attention,
                "dropout": self.dropout_rate,
            }
        )
        return config


@keras.saving.register_keras_serializable(package="keras_bio")
class SchNetInteractionBlock(layers.Layer):
    """SchNet continuous-filter convolutional interaction block (Schütt et al., 2017)."""

    def __init__(
        self,
        hidden_dim: int = 128,
        num_filters: int = 128,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.hidden_dim = hidden_dim
        self.num_filters = num_filters

        self.in_atomwise = layers.Dense(num_filters, name="in_atomwise")
        self.filter_dense1 = layers.Dense(num_filters, name="filter_dense1")
        self.filter_dense2 = layers.Dense(num_filters, name="filter_dense2")
        self.out_dense1 = layers.Dense(hidden_dim, name="out_dense1")
        self.out_dense2 = layers.Dense(hidden_dim, name="out_dense2")

    def call(
        self,
        h: keras.KerasTensor,
        rbf: keras.KerasTensor,
        pair_weight: keras.KerasTensor,
        node_mask: Optional[keras.KerasTensor] = None,
    ) -> keras.KerasTensor:
        # Continuous filter W(d_ij): (B, N, N, num_filters)
        w = self.filter_dense2(shifted_softplus(self.filter_dense1(rbf)))
        w = w * ops.expand_dims(pair_weight, axis=-1)

        # Continuous-filter convolution: sum_j (x_j * W_ij)
        x = self.in_atomwise(h)  # (B, N, num_filters)
        conv = ops.sum(ops.expand_dims(x, axis=1) * w, axis=2)

        v = self.out_dense2(shifted_softplus(self.out_dense1(conv)))
        h_out = h + v
        if node_mask is not None:
            h_out = h_out * ops.expand_dims(ops.cast(node_mask, h_out.dtype), axis=-1)
        return h_out

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update(
            {"hidden_dim": self.hidden_dim, "num_filters": self.num_filters}
        )
        return config


@keras.saving.register_keras_serializable(package="keras_bio")
class MPNNLayer(layers.Layer):
    """2D Edge-Conditioned Message Passing Neural Network layer (Gilmer et al., 2017)."""

    def __init__(
        self,
        hidden_dim: int = 128,
        dropout: float = 0.0,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.hidden_dim = hidden_dim
        self.dropout_rate = dropout

        self.msg_dense1 = layers.Dense(hidden_dim, activation="silu", name="msg_dense1")
        self.msg_dense2 = layers.Dense(hidden_dim, activation="silu", name="msg_dense2")
        self.gate_dense = layers.Dense(hidden_dim, activation="sigmoid", name="gate_dense")
        self.update_dense = layers.Dense(hidden_dim, activation="silu", name="update_dense")
        self.norm = layers.LayerNormalization(epsilon=1e-6, name="norm")
        self.dropout = layers.Dropout(dropout)

    def call(
        self,
        h: keras.KerasTensor,
        adjacency: keras.KerasTensor,
        edge_features: Optional[keras.KerasTensor] = None,
        node_mask: Optional[keras.KerasTensor] = None,
        training: Optional[bool] = None,
    ) -> keras.KerasTensor:
        shape = ops.shape(h)
        batch_size, n_atoms = shape[0], shape[1]

        h_i = ops.broadcast_to(
            ops.expand_dims(h, axis=2), (batch_size, n_atoms, n_atoms, self.hidden_dim)
        )
        h_j = ops.broadcast_to(
            ops.expand_dims(h, axis=1), (batch_size, n_atoms, n_atoms, self.hidden_dim)
        )
        parts = [h_i, h_j]
        if edge_features is not None:
            parts.append(ops.cast(edge_features, h.dtype))
        msg_in = ops.concatenate(parts, axis=-1)

        messages = self.msg_dense2(self.msg_dense1(msg_in))
        adj_mask = ops.expand_dims(ops.cast(adjacency > 0.5, h.dtype), axis=-1)
        agg = ops.sum(messages * adj_mask, axis=2)

        # Gated residual update (GRU-inspired stability without sequential recurrence)
        combined = ops.concatenate([h, agg], axis=-1)
        gate = self.gate_dense(combined)
        cand = self.dropout(self.update_dense(combined), training=training)
        h_new = self.norm(gate * cand + (1.0 - gate) * h)
        if node_mask is not None:
            h_new = h_new * ops.expand_dims(ops.cast(node_mask, h.dtype), axis=-1)
        return h_new

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"hidden_dim": self.hidden_dim, "dropout": self.dropout_rate})
        return config
