"""Configuration for LigandMPNN atomic-context inverse folding models in Keras 3.

Supports official Dauparas et al. (*Nature Methods* 2025) `dauparas/LigandMPNN`
checkpoints (`ligandmpnn_v_32_005_25`, `ligandmpnn_v_32_010_25`,
`ligandmpnn_v_32_020_25`, `ligandmpnn_v_32_030_25`) conditioned on protein
backbones plus small-molecule ligands, substrates, cofactors, nucleic acids,
and metal ions.
"""

from dataclasses import asdict, dataclass, fields
from typing import Any, Dict


LIGAND_MPNN_PRESETS: Dict[str, Dict[str, Any]] = {
    "ligandmpnn_v_32_005_25": {
        "k_neighbors": 32,
        "atom_context_num": 25,
        "noise_level": 0.05,
        "url": "https://files.ipd.uw.edu/pub/ligandmpnn/ligandmpnn_v_32_005_25.pt",
    },
    "ligandmpnn_v_32_010_25": {
        "k_neighbors": 32,
        "atom_context_num": 25,
        "noise_level": 0.10,
        "url": "https://files.ipd.uw.edu/pub/ligandmpnn/ligandmpnn_v_32_010_25.pt",
    },
    "ligandmpnn_v_32_020_25": {
        "k_neighbors": 32,
        "atom_context_num": 25,
        "noise_level": 0.20,
        "url": "https://files.ipd.uw.edu/pub/ligandmpnn/ligandmpnn_v_32_020_25.pt",
    },
    "ligandmpnn_v_32_030_25": {
        "k_neighbors": 32,
        "atom_context_num": 25,
        "noise_level": 0.30,
        "url": "https://files.ipd.uw.edu/pub/ligandmpnn/ligandmpnn_v_32_030_25.pt",
    },
}


@dataclass
class LigandMPNNConfig:
    """Architecture configuration for LigandMPNN atomic-context inverse folding.

    Args:
        num_letters: Output amino acid vocabulary size (21: 20 AAs + X).
        node_features: Protein-ligand context feature dimension (128).
        edge_features: Backbone edge feature dimension (128).
        hidden_dim: Hidden dimension throughout encoder, context, and decoder layers (128).
        num_encoder_layers: Number of backbone `EncLayer` blocks (3).
        num_context_layers: Number of ligand-context `DecLayerJ` + `DecLayer` blocks (2).
        num_decoder_layers: Number of autoregressive sequence `DecLayer` blocks (3).
        vocab: Token vocabulary size (21).
        k_neighbors: Number of nearest protein backbone neighbors per residue (32).
        atom_context_num: Number of nearest non-protein ligand/metal atoms per residue (25).
        num_rbf: Number of radial basis functions per distance (16).
        num_positional_embeddings: Relative sequence positional embedding dim (16).
        max_relative_feature: Relative offset clipping range (32).
        augment_eps: Coordinate Gaussian noise std during training (0.0 for inference).
        dropout: Dropout rate across encoder/context/decoder layers.
        scale: Message aggregation normalization denominator (30.0).
    """

    num_letters: int = 21
    node_features: int = 128
    edge_features: int = 128
    hidden_dim: int = 128
    num_encoder_layers: int = 3
    num_context_layers: int = 2
    num_decoder_layers: int = 3
    vocab: int = 21
    k_neighbors: int = 32
    atom_context_num: int = 25
    num_rbf: int = 16
    num_positional_embeddings: int = 16
    max_relative_feature: int = 32
    augment_eps: float = 0.0
    dropout: float = 0.0
    scale: float = 30.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "LigandMPNNConfig":
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in valid})

    @classmethod
    def from_preset(cls, preset_name: str, **overrides: Any) -> "LigandMPNNConfig":
        key = preset_name.lower().replace("-", "_")
        if key not in LIGAND_MPNN_PRESETS:
            available = ", ".join(sorted(LIGAND_MPNN_PRESETS.keys()))
            raise ValueError(
                f"Unknown LigandMPNN preset '{preset_name}'. Available presets: {available}"
            )
        p = dict(LIGAND_MPNN_PRESETS[key])
        p.pop("url", None)
        p.pop("noise_level", None)
        p.update(overrides)
        return cls.from_dict(p)
