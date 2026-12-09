"""Configurations for 3D Equivariant (EGNN, SchNet) and 2D Graph (MPNN) molecular models."""

from dataclasses import asdict, dataclass, fields
from typing import Any, Dict

from keras_bio.molecules.featurizer import ATOM_FEATURE_DIM, EDGE_FEATURE_DIM


@dataclass
class EGNNConfig:
    """Configuration for E(n)-Equivariant Graph Neural Networks (Satorras et al., 2021).

    Args:
        atom_feature_dim: Input per-atom feature dimension (default 19 from `smiles_to_graph`).
        edge_feature_dim: Input per-edge feature dimension (default 6).
        hidden_dim: Hidden node & message dimensionality.
        num_layers: Number of stacked `EGNNLayer` message-passing blocks.
        num_rbf: Number of Gaussian radial basis functions for pairwise distances.
        cutoff: Interaction cutoff radius in Angstroms.
        update_coords: Whether layers update 3D atomic coordinates equivariantly.
        attention: Whether to apply learned sigmoid attention gating on messages.
        readout: Graph-level pooling strategy (`"sum"` or `"mean"`).
        num_tasks: Number of scalar regression/classification outputs.
        dropout: Dropout rate inside node/readout MLPs.
        use_adjacency: If True, restricts message passing to covalent bonds when provided;
            if False, uses all atom pairs within `cutoff`.
    """

    atom_feature_dim: int = ATOM_FEATURE_DIM
    edge_feature_dim: int = EDGE_FEATURE_DIM
    hidden_dim: int = 128
    num_layers: int = 4
    num_rbf: int = 16
    cutoff: float = 5.0
    update_coords: bool = True
    attention: bool = True
    readout: str = "mean"
    num_tasks: int = 1
    dropout: float = 0.0
    use_adjacency: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "EGNNConfig":
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in valid})


@dataclass
class SchNetConfig:
    """Configuration for SchNet continuous-filter 3D molecular networks (Schütt et al., 2017).

    Args:
        max_atomic_number: Maximum atomic number supported in atom embedding table.
        hidden_dim: Atom representation dimension.
        num_filters: Continuous-filter convolution channel width.
        num_interactions: Number of `SchNetInteractionBlock` layers.
        num_rbf: Number of Gaussian radial basis centers.
        cutoff: Cosine cutoff radius in Angstroms.
        readout: Atom-to-molecule aggregation (`"sum"` for extensive energies, `"mean"` for intensive properties).
        num_tasks: Number of molecular property outputs.
    """

    max_atomic_number: int = 100
    hidden_dim: int = 128
    num_filters: int = 128
    num_interactions: int = 3
    num_rbf: int = 32
    cutoff: float = 5.0
    readout: str = "sum"
    num_tasks: int = 1

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SchNetConfig":
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in valid})


@dataclass
class MPNNConfig:
    """Configuration for 2D Edge-Conditioned Message Passing Neural Networks (Gilmer et al., 2017).

    Operates directly on 2D molecular graphs parsed from SMILES (no 3D coordinates needed).

    Args:
        atom_feature_dim: Per-atom input feature dimension.
        edge_feature_dim: Per-bond input feature dimension.
        hidden_dim: Node and message embedding dimension.
        num_layers: Number of message-passing iterations.
        readout: Graph pooling (`"mean"`, `"sum"`, or `"mean_max"`).
        num_tasks: Number of output properties/classes.
        dropout: Dropout probability in message and readout layers.
    """

    atom_feature_dim: int = ATOM_FEATURE_DIM
    edge_feature_dim: int = EDGE_FEATURE_DIM
    hidden_dim: int = 128
    num_layers: int = 4
    readout: str = "mean_max"
    num_tasks: int = 1
    dropout: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "MPNNConfig":
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in valid})
