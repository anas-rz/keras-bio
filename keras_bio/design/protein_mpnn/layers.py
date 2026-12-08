"""Multi-backend Keras 3 layers for ProteinMPNN.

Implements pure `keras.ops` graph neighbor gather primitives, radial basis
distance featurization, relative positional encodings, message-passing encoder
layers, and autoregressive decoder layers compatible with TensorFlow, PyTorch,
and JAX.
"""

from typing import Any, Dict, Optional, Tuple

import keras
from keras import layers, ops
import numpy as np


def gather_edges(edges, neighbor_idx):
    """Gathers edge features `[B, N, N, C]` at neighbor indices `[B, N, K]` -> `[B, N, K, C]`."""
    idx = ops.expand_dims(ops.cast(neighbor_idx, "int32"), axis=-1)
    return ops.take_along_axis(edges, idx, axis=2)


def gather_nodes(nodes, neighbor_idx):
    """Gathers node features `[B, N, C]` at neighbor indices `[B, N, K]` -> `[B, N, K, C]`."""
    idx_shape = ops.shape(neighbor_idx)
    b = idx_shape[0]
    n = idx_shape[1]
    k = idx_shape[2]
    c = ops.shape(nodes)[-1]

    neighbors_flat = ops.reshape(ops.cast(neighbor_idx, "int32"), (b, n * k, 1))
    gathered = ops.take_along_axis(nodes, neighbors_flat, axis=1)
    return ops.reshape(gathered, (b, n, k, c))


def cat_neighbors_nodes(h_nodes, h_neighbors, e_idx):
    """Gathers neighbor node states and concatenates with edge features along last axis."""
    h_nodes_gathered = gather_nodes(h_nodes, e_idx)
    return ops.concatenate([h_neighbors, h_nodes_gathered], axis=-1)


@keras.saving.register_keras_serializable(package="keras_bio")
class PositionalEncodings(layers.Layer):
    """Relative sequence offset and chain-identity positional encoding layer."""

    def __init__(
        self,
        num_embeddings: int = 16,
        max_relative_feature: int = 32,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.supports_masking = True
        self.num_embeddings = int(num_embeddings)
        self.max_relative_feature = int(max_relative_feature)
        self.num_bins = 2 * self.max_relative_feature + 2
        self.linear = layers.Dense(self.num_embeddings, use_bias=True, name="linear")

    def build(self, input_shape: Any = None) -> None:
        self.linear.build((None, None, None, self.num_bins))
        super().build(input_shape)

    def call(self, offset, mask):
        offset_i = ops.cast(offset, "int32")
        mask_i = ops.cast(mask, "int32")
        clipped = ops.clip(
            offset_i + self.max_relative_feature,
            0,
            2 * self.max_relative_feature,
        )
        d = clipped * mask_i + (1 - mask_i) * (2 * self.max_relative_feature + 1)
        d_onehot = ops.one_hot(d, self.num_bins, dtype="float32")
        return self.linear(d_onehot)

    def get_config(self) -> Dict[str, Any]:
        cfg = super().get_config()
        cfg.update(
            {
                "num_embeddings": self.num_embeddings,
                "max_relative_feature": self.max_relative_feature,
            }
        )
        return cfg


@keras.saving.register_keras_serializable(package="keras_bio")
class PositionWiseFeedForward(layers.Layer):
    """Two-layer feed-forward network with exact GELU activation."""

    def __init__(self, num_hidden: int, num_ff: int, **kwargs: Any):
        super().__init__(**kwargs)
        self.supports_masking = True
        self.num_hidden = int(num_hidden)
        self.num_ff = int(num_ff)
        self.W_in = layers.Dense(self.num_ff, use_bias=True, name="W_in")
        self.W_out = layers.Dense(self.num_hidden, use_bias=True, name="W_out")

    def build(self, input_shape: Any = None) -> None:
        self.W_in.build((None, None, self.num_hidden))
        self.W_out.build((None, None, self.num_ff))
        super().build(input_shape)

    def call(self, h_V):
        h = ops.gelu(self.W_in(h_V), approximate=False)
        return self.W_out(h)

    def get_config(self) -> Dict[str, Any]:
        cfg = super().get_config()
        cfg.update({"num_hidden": self.num_hidden, "num_ff": self.num_ff})
        return cfg


@keras.saving.register_keras_serializable(package="keras_bio")
class ProteinFeatures(layers.Layer):
    """Extracts k-NN backbone graph features from `[N, CA, C, O]` 3D coordinates.

    Computes a virtual C-beta atom from `(N, CA, C)`, builds the k-nearest
    neighbor graph on C-alpha distances, encodes all 25 pairwise atom distances
    using Gaussian radial basis functions, and combines with relative sequence
    positional encodings.
    """

    def __init__(
        self,
        edge_features: int = 128,
        node_features: int = 128,
        num_positional_embeddings: int = 16,
        num_rbf: int = 16,
        top_k: int = 48,
        max_relative_feature: int = 32,
        augment_eps: float = 0.0,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.supports_masking = True
        self.edge_features = int(edge_features)
        self.node_features = int(node_features)
        self.num_positional_embeddings = int(num_positional_embeddings)
        self.num_rbf = int(num_rbf)
        self.top_k = int(top_k)
        self.max_relative_feature = int(max_relative_feature)
        self.augment_eps = float(augment_eps)

        self.embeddings = PositionalEncodings(
            num_embeddings=self.num_positional_embeddings,
            max_relative_feature=self.max_relative_feature,
            name="embeddings",
        )
        edge_in = self.num_positional_embeddings + self.num_rbf * 25
        self.edge_in = edge_in
        self.edge_embedding = layers.Dense(
            self.edge_features, use_bias=False, name="edge_embedding"
        )
        self.norm_edges = layers.LayerNormalization(
            axis=-1, epsilon=1e-5, name="norm_edges"
        )

    def build(self, input_shape: Any = None) -> None:
        self.embeddings.build()
        self.edge_embedding.build((None, None, None, self.edge_in))
        self.norm_edges.build((None, None, None, self.edge_features))
        super().build(input_shape)

    def _dist(self, ca, mask, eps: float = 1e-6):
        mask_2d = ops.expand_dims(mask, axis=1) * ops.expand_dims(mask, axis=2)
        d_x = ops.expand_dims(ca, axis=1) - ops.expand_dims(ca, axis=2)
        dist = mask_2d * ops.sqrt(ops.sum(ops.square(d_x), axis=3) + eps)
        d_max = ops.max(dist, axis=-1, keepdims=True)
        d_adjust = dist + (1.0 - mask_2d) * d_max

        seq_len = ops.shape(ca)[1]
        k = self.top_k
        if isinstance(seq_len, int):
            k = min(self.top_k, seq_len)

        neg_d_neighbors, e_idx = ops.top_k(-d_adjust, k=k, sorted=True)
        d_neighbors = -neg_d_neighbors
        return d_neighbors, ops.cast(e_idx, "int32")

    def _rbf(self, dist):
        d_min, d_max, d_count = 2.0, 22.0, self.num_rbf
        d_mu = ops.convert_to_tensor(
            np.linspace(d_min, d_max, d_count, dtype=np.float32)[None, None, None, :]
        )
        d_sigma = (d_max - d_min) / d_count
        d_expand = ops.expand_dims(dist, axis=-1)
        return ops.exp(-ops.square((d_expand - d_mu) / d_sigma))

    def _get_rbf(self, a, b, e_idx):
        d_ab = ops.sqrt(
            ops.sum(
                ops.square(ops.expand_dims(a, axis=2) - ops.expand_dims(b, axis=1)),
                axis=-1,
            )
            + 1e-6
        )
        d_ab_neighbors = gather_edges(ops.expand_dims(d_ab, axis=-1), e_idx)[..., 0]
        return self._rbf(d_ab_neighbors)

    def call(
        self,
        X,
        mask,
        residue_idx,
        chain_labels,
        training: Optional[bool] = None,
    ) -> Tuple[Any, Any]:
        if training and self.augment_eps > 0.0:
            X = X + self.augment_eps * keras.random.normal(ops.shape(X), dtype=X.dtype)

        N = X[:, :, 0, :]
        Ca = X[:, :, 1, :]
        C = X[:, :, 2, :]
        O = X[:, :, 3, :]

        # Virtual C-beta atom from ideal tetrahedral geometry
        b = Ca - N
        c = C - Ca
        a = ops.cross(b, c)
        Cb = -0.58273431 * a + 0.56802827 * b - 0.54067466 * c + Ca

        d_neighbors, e_idx = self._dist(Ca, mask)

        rbf_all = [
            self._rbf(d_neighbors),  # Ca-Ca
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
        e_positional = self.embeddings(offset, e_chains)

        E = ops.concatenate([e_positional, rbf_cat], axis=-1)
        E = self.edge_embedding(E)
        E = self.norm_edges(E)
        return E, e_idx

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
            }
        )
        return cfg


@keras.saving.register_keras_serializable(package="keras_bio")
class EncLayer(layers.Layer):
    """ProteinMPNN graph encoder layer updating both node (`h_V`) and edge (`h_E`) states."""

    def __init__(
        self,
        num_hidden: int,
        num_in: int,
        dropout: float = 0.1,
        scale: float = 30.0,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.supports_masking = True
        self.num_hidden = int(num_hidden)
        self.num_in = int(num_in)
        self.dropout_rate = float(dropout)
        self.scale = float(scale)

        self.dropout1 = layers.Dropout(self.dropout_rate, name="dropout1")
        self.dropout2 = layers.Dropout(self.dropout_rate, name="dropout2")
        self.dropout3 = layers.Dropout(self.dropout_rate, name="dropout3")
        self.norm1 = layers.LayerNormalization(axis=-1, epsilon=1e-5, name="norm1")
        self.norm2 = layers.LayerNormalization(axis=-1, epsilon=1e-5, name="norm2")
        self.norm3 = layers.LayerNormalization(axis=-1, epsilon=1e-5, name="norm3")

        self.W1 = layers.Dense(self.num_hidden, use_bias=True, name="W1")
        self.W2 = layers.Dense(self.num_hidden, use_bias=True, name="W2")
        self.W3 = layers.Dense(self.num_hidden, use_bias=True, name="W3")
        self.W11 = layers.Dense(self.num_hidden, use_bias=True, name="W11")
        self.W12 = layers.Dense(self.num_hidden, use_bias=True, name="W12")
        self.W13 = layers.Dense(self.num_hidden, use_bias=True, name="W13")
        self.dense = PositionWiseFeedForward(
            self.num_hidden, self.num_hidden * 4, name="dense"
        )

    def build(self, input_shape: Any = None) -> None:
        in_dim = self.num_hidden + self.num_in
        self.W1.build((None, None, None, in_dim))
        self.W2.build((None, None, None, self.num_hidden))
        self.W3.build((None, None, None, self.num_hidden))
        self.W11.build((None, None, None, in_dim))
        self.W12.build((None, None, None, self.num_hidden))
        self.W13.build((None, None, None, self.num_hidden))
        self.norm1.build((None, None, self.num_hidden))
        self.norm2.build((None, None, self.num_hidden))
        self.norm3.build((None, None, None, self.num_hidden))
        self.dense.build((None, None, self.num_hidden))
        super().build(input_shape)

    def call(
        self,
        h_V,
        h_E,
        E_idx,
        mask_V=None,
        mask_attend=None,
        training: Optional[bool] = None,
    ):
        # Node update
        h_EV = cat_neighbors_nodes(h_V, h_E, E_idx)
        k = ops.shape(h_EV)[2]
        h_V_expand = ops.broadcast_to(
            ops.expand_dims(h_V, axis=-2),
            (ops.shape(h_V)[0], ops.shape(h_V)[1], k, self.num_hidden),
        )
        h_EV = ops.concatenate([h_V_expand, h_EV], axis=-1)

        h_msg = self.W3(
            ops.gelu(self.W2(ops.gelu(self.W1(h_EV), approximate=False)), approximate=False)
        )
        if mask_attend is not None:
            h_msg = ops.expand_dims(mask_attend, axis=-1) * h_msg
        dh = ops.sum(h_msg, axis=-2) / self.scale
        h_V = self.norm1(h_V + self.dropout1(dh, training=training))

        dh = self.dense(h_V)
        h_V = self.norm2(h_V + self.dropout2(dh, training=training))
        if mask_V is not None:
            h_V = ops.expand_dims(mask_V, axis=-1) * h_V

        # Edge update
        h_EV = cat_neighbors_nodes(h_V, h_E, E_idx)
        h_V_expand = ops.broadcast_to(
            ops.expand_dims(h_V, axis=-2),
            (ops.shape(h_V)[0], ops.shape(h_V)[1], k, self.num_hidden),
        )
        h_EV = ops.concatenate([h_V_expand, h_EV], axis=-1)
        h_msg = self.W13(
            ops.gelu(
                self.W12(ops.gelu(self.W11(h_EV), approximate=False)), approximate=False
            )
        )
        h_E = self.norm3(h_E + self.dropout3(h_msg, training=training))
        return h_V, h_E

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


@keras.saving.register_keras_serializable(package="keras_bio")
class DecLayer(layers.Layer):
    """ProteinMPNN autoregressive graph decoder layer."""

    def __init__(
        self,
        num_hidden: int,
        num_in: int,
        dropout: float = 0.1,
        scale: float = 30.0,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.supports_masking = True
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

    def build(self, input_shape: Any = None) -> None:
        in_dim = self.num_hidden + self.num_in
        self.W1.build((None, None, None, in_dim))
        self.W2.build((None, None, None, self.num_hidden))
        self.W3.build((None, None, None, self.num_hidden))
        self.norm1.build((None, None, self.num_hidden))
        self.norm2.build((None, None, self.num_hidden))
        self.dense.build((None, None, self.num_hidden))
        super().build(input_shape)

    def call(
        self,
        h_V,
        h_E,
        mask_V=None,
        mask_attend=None,
        training: Optional[bool] = None,
    ):
        k = ops.shape(h_E)[2]
        h_V_expand = ops.broadcast_to(
            ops.expand_dims(h_V, axis=-2),
            (ops.shape(h_V)[0], ops.shape(h_V)[1], k, self.num_hidden),
        )
        h_EV = ops.concatenate([h_V_expand, h_E], axis=-1)

        h_msg = self.W3(
            ops.gelu(self.W2(ops.gelu(self.W1(h_EV), approximate=False)), approximate=False)
        )
        if mask_attend is not None:
            h_msg = ops.expand_dims(mask_attend, axis=-1) * h_msg
        dh = ops.sum(h_msg, axis=-2) / self.scale
        h_V = self.norm1(h_V + self.dropout1(dh, training=training))

        dh = self.dense(h_V)
        h_V = self.norm2(h_V + self.dropout2(dh, training=training))
        if mask_V is not None:
            h_V = ops.expand_dims(mask_V, axis=-1) * h_V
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


__all__ = [
    "gather_edges",
    "gather_nodes",
    "cat_neighbors_nodes",
    "PositionalEncodings",
    "PositionWiseFeedForward",
    "ProteinFeatures",
    "EncLayer",
    "DecLayer",
]
