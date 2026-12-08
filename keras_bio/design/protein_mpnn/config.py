"""Configuration for ProteinMPNN inverse folding models."""

from dataclasses import asdict, dataclass, fields
from typing import Any, Dict

PROTEIN_MPNN_PRESETS: Dict[str, Dict[str, Any]] = {
    "v_48_002": {
        "k_neighbors": 48,
        "hidden_dim": 128,
        "node_features": 128,
        "edge_features": 128,
        "num_encoder_layers": 3,
        "num_decoder_layers": 3,
        "augment_eps": 0.0,
    },
    "v_48_010": {
        "k_neighbors": 48,
        "hidden_dim": 128,
        "node_features": 128,
        "edge_features": 128,
        "num_encoder_layers": 3,
        "num_decoder_layers": 3,
        "augment_eps": 0.0,
    },
    "v_48_020": {
        "k_neighbors": 48,
        "hidden_dim": 128,
        "node_features": 128,
        "edge_features": 128,
        "num_encoder_layers": 3,
        "num_decoder_layers": 3,
        "augment_eps": 0.0,
    },
    "v_48_030": {
        "k_neighbors": 48,
        "hidden_dim": 128,
        "node_features": 128,
        "edge_features": 128,
        "num_encoder_layers": 3,
        "num_decoder_layers": 3,
        "augment_eps": 0.0,
    },
    "s_48_002": {
        "k_neighbors": 48,
        "hidden_dim": 128,
        "node_features": 128,
        "edge_features": 128,
        "num_encoder_layers": 3,
        "num_decoder_layers": 3,
        "augment_eps": 0.0,
    },
    "s_48_010": {
        "k_neighbors": 48,
        "hidden_dim": 128,
        "node_features": 128,
        "edge_features": 128,
        "num_encoder_layers": 3,
        "num_decoder_layers": 3,
        "augment_eps": 0.0,
    },
    "s_48_020": {
        "k_neighbors": 48,
        "hidden_dim": 128,
        "node_features": 128,
        "edge_features": 128,
        "num_encoder_layers": 3,
        "num_decoder_layers": 3,
        "augment_eps": 0.0,
    },
    "s_48_030": {
        "k_neighbors": 48,
        "hidden_dim": 128,
        "node_features": 128,
        "edge_features": 128,
        "num_encoder_layers": 3,
        "num_decoder_layers": 3,
        "augment_eps": 0.0,
    },
    "protein_mpnn_tiny": {
        "k_neighbors": 16,
        "hidden_dim": 32,
        "node_features": 32,
        "edge_features": 32,
        "num_encoder_layers": 2,
        "num_decoder_layers": 2,
        "num_positional_embeddings": 8,
        "num_rbf": 8,
        "augment_eps": 0.0,
        "dropout": 0.0,
    },
}


@dataclass
class ProteinMPNNConfig:
    """Architecture configuration for ProteinMPNN.

    Args:
        num_letters: Number of output amino acid classes (default 21: 20 AAs + X).
        vocab_size: Input token vocabulary size (default 21).
        node_features: Node feature dimension (default 128).
        edge_features: Edge feature dimension (default 128).
        hidden_dim: Hidden representation dimension in encoder/decoder (default 128).
        num_encoder_layers: Number of message-passing encoder layers (default 3).
        num_decoder_layers: Number of autoregressive decoder layers (default 3).
        k_neighbors: Number of k-nearest spatial neighbors per residue (default 48).
        num_positional_embeddings: Relative sequence offset embedding dim (default 16).
        num_rbf: Number of radial basis functions per atom pair (default 16).
        max_relative_feature: Clamping window for relative sequence offset (default 32).
        augment_eps: Coordinate Gaussian noise std during training (default 0.0).
        dropout: Dropout rate in encoder/decoder layers (default 0.1).
        scale: Message aggregation normalization denominator (default 30.0).
    """

    num_letters: int = 21
    vocab_size: int = 21
    node_features: int = 128
    edge_features: int = 128
    hidden_dim: int = 128
    num_encoder_layers: int = 3
    num_decoder_layers: int = 3
    k_neighbors: int = 48
    num_positional_embeddings: int = 16
    num_rbf: int = 16
    max_relative_feature: int = 32
    augment_eps: float = 0.0
    dropout: float = 0.1
    scale: float = 30.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "ProteinMPNNConfig":
        valid_keys = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in config_dict.items() if k in valid_keys}
        return cls(**filtered)

    @classmethod
    def from_preset(cls, preset_name: str) -> "ProteinMPNNConfig":
        if preset_name not in PROTEIN_MPNN_PRESETS:
            raise ValueError(
                f"Unknown ProteinMPNN preset '{preset_name}'. "
                f"Available: {list(PROTEIN_MPNN_PRESETS.keys())}"
            )
        return cls.from_dict(PROTEIN_MPNN_PRESETS[preset_name])


__all__ = ["PROTEIN_MPNN_PRESETS", "ProteinMPNNConfig"]
