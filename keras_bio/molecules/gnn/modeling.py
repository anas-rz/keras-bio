"""3D Equivariant (EGNN, SchNet) and 2D Graph (MPNN) molecular models in Keras 3.

All models support TensorFlow, PyTorch, and JAX backends and serialize cleanly
via `model.save(...)` / `keras.saving.load_model(...)`.
"""

from typing import Any, Dict, Optional, Sequence, Union

import keras
from keras import layers, ops

from keras_bio.molecules.featurizer import (
    MolecularGraph,
    collate_molecular_graphs,
    smiles_to_graph,
)
from keras_bio.hub import KerasBioHubMixin
from keras_bio.molecules.gnn.config import EGNNConfig, MPNNConfig, SchNetConfig
from keras_bio.molecules.gnn.layers import (
    EGNNLayer,
    GaussianRadialBasis,
    MPNNLayer,
    SchNetInteractionBlock,
    shifted_softplus,
)


def _masked_pool(
    h: keras.KerasTensor,
    node_mask: Optional[keras.KerasTensor],
    mode: str = "mean",
) -> keras.KerasTensor:
    if node_mask is not None:
        m = ops.expand_dims(ops.cast(node_mask, h.dtype), axis=-1)
        h_masked = h * m
        count = ops.maximum(ops.sum(m, axis=1), 1.0)
    else:
        h_masked = h
        count = ops.cast(ops.shape(h)[1], h.dtype)

    if mode == "sum":
        return ops.sum(h_masked, axis=1)
    if mode == "mean":
        return ops.sum(h_masked, axis=1) / count
    if mode == "mean_max":
        mean_p = ops.sum(h_masked, axis=1) / count
        if node_mask is not None:
            max_p = ops.max(h + (1.0 - m) * -1e9, axis=1)
        else:
            max_p = ops.max(h, axis=1)
        return ops.concatenate([mean_p, max_p], axis=-1)
    raise ValueError(f"Unsupported readout mode '{mode}'.")


@keras.saving.register_keras_serializable(package="keras_bio")
class EGNNModel(KerasBioHubMixin, keras.Model):
    """3D E(n)-Equivariant Graph Neural Network for molecular property & geometry modeling.

    Scalar outputs (`graph_embedding`, `predictions`) are strictly **E(3)-invariant**
    and permutation-invariant; updated coordinates (`coords`) are strictly
    **E(3)-equivariant** under arbitrary 3D rotations, reflections, and translations.
    """

    CONFIG_CLASS = EGNNConfig
    DEFAULT_PRETRAINED_PRESET = None

    def __init__(self, config: Optional[EGNNConfig] = None, **kwargs: Any):
        if config is None:
            valid = set(EGNNConfig.__dataclass_fields__.keys())
            cfg_kw = {k: kwargs.pop(k) for k in list(kwargs.keys()) if k in valid}
            config = EGNNConfig(**cfg_kw) if cfg_kw else EGNNConfig()
        super().__init__(**kwargs)
        self.config = config

        self.atom_proj = layers.Dense(config.hidden_dim, name="atom_proj")
        self.egnn_layers = [
            EGNNLayer(
                hidden_dim=config.hidden_dim,
                num_rbf=config.num_rbf,
                cutoff=config.cutoff,
                update_coords=config.update_coords,
                attention=config.attention,
                dropout=config.dropout,
                name=f"egnn_layer_{i}",
            )
            for i in range(config.num_layers)
        ]
        self.head_dense = layers.Dense(
            config.hidden_dim, activation="silu", name="head_dense"
        )
        self.head_out = layers.Dense(config.num_tasks, name="head_out")

    def call(
        self,
        inputs: Dict[str, keras.KerasTensor],
        training: Optional[bool] = None,
    ) -> Dict[str, keras.KerasTensor]:
        atom_features = inputs["atom_features"]
        coords = inputs["coords"]
        node_mask = inputs.get("node_mask", None)
        edge_features = inputs.get("edge_features", None)
        adjacency = inputs.get("adjacency", None) if self.config.use_adjacency else None

        h = self.atom_proj(atom_features)
        if node_mask is not None:
            h = h * ops.expand_dims(ops.cast(node_mask, h.dtype), axis=-1)

        for layer in self.egnn_layers:
            h, coords = layer(
                h,
                coords,
                node_mask=node_mask,
                edge_features=edge_features,
                adjacency=adjacency,
                training=training,
            )

        graph_emb = _masked_pool(h, node_mask, mode=self.config.readout)
        preds = self.head_out(self.head_dense(graph_emb))
        return {
            "node_features": h,
            "coords": coords,
            "graph_embedding": graph_emb,
            "predictions": preds,
        }

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"config": self.config.to_dict()})
        return config

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "EGNNModel":
        cfg = EGNNConfig.from_dict(config.pop("config"))
        return cls(config=cfg, **config)


@keras.saving.register_keras_serializable(package="keras_bio")
class SchNetModel(KerasBioHubMixin, keras.Model):
    """SchNet 3D E(3)-invariant continuous-filter convolutional neural network.

    Takes `atomic_numbers`, `coords`, and optional `node_mask`, producing
    strictly E(3)-invariant and permutation-invariant molecular embeddings and
    quantum/physicochemical property predictions.
    """

    CONFIG_CLASS = SchNetConfig
    DEFAULT_PRETRAINED_PRESET = None

    def __init__(self, config: Optional[SchNetConfig] = None, **kwargs: Any):
        if config is None:
            valid = set(SchNetConfig.__dataclass_fields__.keys())
            cfg_kw = {k: kwargs.pop(k) for k in list(kwargs.keys()) if k in valid}
            config = SchNetConfig(**cfg_kw) if cfg_kw else SchNetConfig()
        super().__init__(**kwargs)
        self.config = config

        self.atom_embedding = layers.Embedding(
            config.max_atomic_number, config.hidden_dim, name="atom_embedding"
        )
        self.rbf = GaussianRadialBasis(
            num_rbf=config.num_rbf, cutoff=config.cutoff, name="rbf"
        )
        self.interactions = [
            SchNetInteractionBlock(
                hidden_dim=config.hidden_dim,
                num_filters=config.num_filters,
                name=f"interaction_{i}",
            )
            for i in range(config.num_interactions)
        ]
        self.out_dense1 = layers.Dense(config.hidden_dim // 2, name="out_dense1")
        self.out_dense2 = layers.Dense(config.num_tasks, name="out_dense2")

    def call(
        self,
        inputs: Dict[str, keras.KerasTensor],
        training: Optional[bool] = None,
    ) -> Dict[str, keras.KerasTensor]:
        atomic_numbers = ops.cast(inputs["atomic_numbers"], "int32")
        coords = inputs["coords"]
        node_mask = inputs.get("node_mask", None)

        h = self.atom_embedding(atomic_numbers)
        if node_mask is not None:
            h = h * ops.expand_dims(ops.cast(node_mask, h.dtype), axis=-1)

        shape = ops.shape(coords)
        batch_size, n_atoms = shape[0], shape[1]
        diff = ops.expand_dims(coords, axis=2) - ops.expand_dims(coords, axis=1)
        dist = ops.sqrt(ops.sum(ops.square(diff), axis=-1) + 1e-8)
        rbf_feat, envelope = self.rbf(dist)

        eye = ops.eye(n_atoms, dtype=h.dtype)
        non_self = 1.0 - ops.expand_dims(eye, axis=0)
        if node_mask is not None:
            m = ops.cast(node_mask, h.dtype)
            pair_mask = ops.expand_dims(m, axis=2) * ops.expand_dims(m, axis=1) * non_self
        else:
            pair_mask = ops.broadcast_to(non_self, (batch_size, n_atoms, n_atoms))
        pair_weight = pair_mask * envelope

        for block in self.interactions:
            h = block(h, rbf_feat, pair_weight, node_mask=node_mask)

        # Atom-wise energy/property contributions -> masked sum or mean readout
        atom_out = self.out_dense2(shifted_softplus(self.out_dense1(h)))
        predictions = _masked_pool(atom_out, node_mask, mode=self.config.readout)
        graph_emb = _masked_pool(h, node_mask, mode="mean")
        return {
            "node_features": h,
            "graph_embedding": graph_emb,
            "predictions": predictions,
        }

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"config": self.config.to_dict()})
        return config

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "SchNetModel":
        cfg = SchNetConfig.from_dict(config.pop("config"))
        return cls(config=cfg, **config)


@keras.saving.register_keras_serializable(package="keras_bio")
class MPNNModel(KerasBioHubMixin, keras.Model):
    """2D Edge-Conditioned Message Passing Neural Network for SMILES molecular graphs."""

    CONFIG_CLASS = MPNNConfig
    DEFAULT_PRETRAINED_PRESET = None

    def __init__(self, config: Optional[MPNNConfig] = None, **kwargs: Any):
        if config is None:
            valid = set(MPNNConfig.__dataclass_fields__.keys())
            cfg_kw = {k: kwargs.pop(k) for k in list(kwargs.keys()) if k in valid}
            config = MPNNConfig(**cfg_kw) if cfg_kw else MPNNConfig()
        super().__init__(**kwargs)
        self.config = config

        self.atom_proj = layers.Dense(config.hidden_dim, name="atom_proj")
        self.mpnn_layers = [
            MPNNLayer(
                hidden_dim=config.hidden_dim,
                dropout=config.dropout,
                name=f"mpnn_layer_{i}",
            )
            for i in range(config.num_layers)
        ]
        self.head_dense = layers.Dense(
            config.hidden_dim, activation="silu", name="head_dense"
        )
        self.head_dropout = layers.Dropout(config.dropout)
        self.head_out = layers.Dense(config.num_tasks, name="head_out")

    def call(
        self,
        inputs: Dict[str, keras.KerasTensor],
        training: Optional[bool] = None,
    ) -> Dict[str, keras.KerasTensor]:
        atom_features = inputs["atom_features"]
        adjacency = inputs["adjacency"]
        edge_features = inputs.get("edge_features", None)
        node_mask = inputs.get("node_mask", None)

        h = self.atom_proj(atom_features)
        if node_mask is not None:
            h = h * ops.expand_dims(ops.cast(node_mask, h.dtype), axis=-1)

        for layer in self.mpnn_layers:
            h = layer(
                h,
                adjacency=adjacency,
                edge_features=edge_features,
                node_mask=node_mask,
                training=training,
            )

        graph_emb = _masked_pool(h, node_mask, mode=self.config.readout)
        preds = self.head_out(
            self.head_dropout(self.head_dense(graph_emb), training=training)
        )
        return {
            "node_features": h,
            "graph_embedding": graph_emb,
            "predictions": preds,
        }

    def embed_smiles(
        self,
        smiles: Union[str, Sequence[str]],
        normalize: bool = False,
    ) -> keras.KerasTensor:
        """Directly encodes one or more SMILES strings into 2D GNN graph embeddings."""
        smiles_list = [smiles] if isinstance(smiles, str) else list(smiles)
        graphs = [smiles_to_graph(s) for s in smiles_list]
        batch = collate_molecular_graphs(graphs)
        emb = self(batch, training=False)["graph_embedding"]
        if normalize:
            norm = ops.sqrt(
                ops.maximum(ops.sum(ops.square(emb), axis=-1, keepdims=True), 1e-12)
            )
            emb = emb / norm
        return emb

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"config": self.config.to_dict()})
        return config

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "MPNNModel":
        cfg = MPNNConfig.from_dict(config.pop("config"))
        return cls(config=cfg, **config)
