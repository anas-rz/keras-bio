"""Configuration for SE(3) Frame Diffusion protein backbone generator."""

from dataclasses import asdict, dataclass, fields
from typing import Any, Dict

FRAME_DIFFUSION_PRESETS: Dict[str, Dict[str, Any]] = {
    "framediff_tiny": {
        "node_dim": 64,
        "edge_dim": 32,
        "ipa_dim": 16,
        "num_heads_ipa": 4,
        "num_qk_points": 4,
        "num_v_points": 4,
        "num_blocks": 2,
        "num_transformer_heads": 4,
        "num_rbf": 16,
        "max_rel_pos": 32,
        "dropout": 0.0,
    },
    "framediff_base": {
        "node_dim": 256,
        "edge_dim": 128,
        "ipa_dim": 16,
        "num_heads_ipa": 8,
        "num_qk_points": 8,
        "num_v_points": 12,
        "num_blocks": 4,
        "num_transformer_heads": 4,
        "num_rbf": 22,
        "max_rel_pos": 32,
        "dropout": 0.0,
    },
    "framediff_paper": {
        "node_dim": 256,
        "edge_dim": 128,
        "ipa_dim": 16,
        "num_heads_ipa": 8,
        "num_qk_points": 8,
        "num_v_points": 12,
        "num_blocks": 6,
        "num_transformer_heads": 4,
        "num_rbf": 22,
        "max_rel_pos": 32,
        "dropout": 0.0,
    },
}


@dataclass
class FrameDiffusionConfig:
    """Architecture and diffusion schedule configuration for `SE3FrameDiffusionModel`.

    Args:
        node_dim: Per-residue node embedding dimension.
        edge_dim: Pairwise edge embedding dimension.
        ipa_dim: Scalar attention head width in Invariant Point Attention.
        num_heads_ipa: Number of IPA attention heads.
        num_qk_points: Number of 3D query/key points per IPA head.
        num_v_points: Number of 3D value points per IPA head.
        num_blocks: Number of stacked IPA + Transformer + BackboneUpdate blocks.
        num_transformer_heads: Number of heads in sequence Transformer layer.
        num_rbf: Number of distance RBF bins for edge featurization.
        max_rel_pos: Relative sequence offset clipping range.
        coord_scale: Translation coordinate scaling factor (Angstroms -> model units).
        dropout: Dropout rate.
        min_beta: Minimum VP-SDE translation beta.
        max_beta: Maximum VP-SDE translation beta.
        min_sigma_rot: Minimum IGSO(3) rotation noise std.
        max_sigma_rot: Maximum IGSO(3) rotation noise std.
    """

    node_dim: int = 256
    edge_dim: int = 128
    ipa_dim: int = 16
    num_heads_ipa: int = 8
    num_qk_points: int = 8
    num_v_points: int = 12
    num_blocks: int = 4
    num_transformer_heads: int = 4
    num_rbf: int = 22
    max_rel_pos: int = 32
    coord_scale: float = 10.0
    dropout: float = 0.0
    min_beta: float = 0.1
    max_beta: float = 20.0
    min_sigma_rot: float = 0.01
    max_sigma_rot: float = 1.5

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "FrameDiffusionConfig":
        valid = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in config_dict.items() if k in valid}
        return cls(**filtered)

    @classmethod
    def from_preset(cls, preset_name: str) -> "FrameDiffusionConfig":
        if preset_name not in FRAME_DIFFUSION_PRESETS:
            raise ValueError(
                f"Unknown preset '{preset_name}'. Available: {list(FRAME_DIFFUSION_PRESETS.keys())}"
            )
        return cls.from_dict(FRAME_DIFFUSION_PRESETS[preset_name])


__all__ = ["FRAME_DIFFUSION_PRESETS", "FrameDiffusionConfig"]
