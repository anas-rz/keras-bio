"""Configuration for ProGen2 autoregressive protein language models."""

from dataclasses import asdict, dataclass, fields
from typing import Any, Dict, Optional

PROGEN2_PRESETS: Dict[str, Dict[str, Any]] = {
    "progen2_tiny": {
        "vocab_size": 32,
        "embed_dim": 64,
        "n_layer": 2,
        "n_head": 4,
        "rotary_dim": 8,
        "n_positions": 256,
        "mp_num": 8,
    },
    "progen2_small": {
        "vocab_size": 32,
        "embed_dim": 1024,
        "n_layer": 12,
        "n_head": 16,
        "rotary_dim": 32,
        "n_positions": 1024,
        "mp_num": 8,
    },
    "progen2_medium": {
        "vocab_size": 32,
        "embed_dim": 1536,
        "n_layer": 27,
        "n_head": 24,
        "rotary_dim": 64,
        "n_positions": 1024,
        "mp_num": 8,
    },
    "progen2_base": {
        "vocab_size": 32,
        "embed_dim": 1536,
        "n_layer": 27,
        "n_head": 24,
        "rotary_dim": 64,
        "n_positions": 1024,
        "mp_num": 8,
    },
    "progen2_large": {
        "vocab_size": 32,
        "embed_dim": 2560,
        "n_layer": 32,
        "n_head": 32,
        "rotary_dim": 64,
        "n_positions": 1024,
        "mp_num": 8,
    },
    "progen2_xlarge": {
        "vocab_size": 32,
        "embed_dim": 4096,
        "n_layer": 32,
        "n_head": 16,
        "rotary_dim": 64,
        "n_positions": 1024,
        "mp_num": 8,
    },
}


@dataclass
class ProGen2Config:
    """Architecture configuration for ProGen2 causal protein language models.

    Args:
        vocab_size: Vocabulary size (default 32).
        embed_dim: Hidden embedding dimension (`n_embd`).
        n_layer: Number of parallel Transformer decoder blocks.
        n_head: Number of attention heads.
        n_inner: Optional MLP intermediate dimension (defaults to `4 * embed_dim`).
        n_positions: Maximum sequence length.
        rotary_dim: Number of head dimensions rotated by RoPE (`None` rotates all).
        activation_function: MLP activation (`"gelu_new"` or `"gelu"`).
        layer_norm_epsilon: LayerNorm epsilon (default `1e-5`).
        attn_pdrop: Attention dropout rate.
        resid_pdrop: Residual dropout rate.
        embd_pdrop: Embedding dropout rate.
        bos_token_id: BOS token ID (default 1).
        eos_token_id: EOS token ID (default 2).
        pad_token_id: PAD token ID (default 0).
        mp_num: Model-parallel QKV split factor matching official checkpoints (default 8).
    """

    vocab_size: int = 32
    embed_dim: int = 1024
    n_layer: int = 12
    n_head: int = 16
    n_inner: Optional[int] = None
    n_positions: int = 1024
    rotary_dim: Optional[int] = 32
    activation_function: str = "gelu_new"
    layer_norm_epsilon: float = 1e-5
    attn_pdrop: float = 0.0
    resid_pdrop: float = 0.0
    embd_pdrop: float = 0.0
    bos_token_id: int = 1
    eos_token_id: int = 2
    pad_token_id: int = 0
    mp_num: int = 8

    @property
    def head_dim(self) -> int:
        return self.embed_dim // self.n_head

    @property
    def intermediate_size(self) -> int:
        return self.n_inner if self.n_inner is not None else 4 * self.embed_dim

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "ProGen2Config":
        valid = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in config_dict.items() if k in valid}
        return cls(**filtered)

    @classmethod
    def from_preset(cls, preset_name: str) -> "ProGen2Config":
        if preset_name not in PROGEN2_PRESETS:
            raise ValueError(
                f"Unknown ProGen2 preset '{preset_name}'. "
                f"Available: {list(PROGEN2_PRESETS.keys())}"
            )
        return cls.from_dict(PROGEN2_PRESETS[preset_name])

    @classmethod
    def from_hf(cls, hf_config_dict: Dict[str, Any]) -> "ProGen2Config":
        d = dict(hf_config_dict)
        return cls(
            vocab_size=d.get("vocab_size_lm_head", d.get("vocab_size", 32)),
            embed_dim=d.get("embed_dim", d.get("n_embd", 1024)),
            n_layer=d.get("n_layer", 12),
            n_head=d.get("n_head", 16),
            n_inner=d.get("n_inner", None),
            n_positions=d.get("n_positions", 1024),
            rotary_dim=d.get("rotary_dim", 32),
            activation_function=d.get("activation_function", "gelu_new"),
            layer_norm_epsilon=float(d.get("layer_norm_epsilon", 1e-5)),
            attn_pdrop=float(d.get("attn_pdrop", 0.0)),
            resid_pdrop=float(d.get("resid_pdrop", 0.0)),
            embd_pdrop=float(d.get("embd_pdrop", 0.0)),
            bos_token_id=int(d.get("bos_token_id", 1)),
            eos_token_id=int(d.get("eos_token_id", 2)),
            pad_token_id=int(d.get("pad_token_id", 0)),
            mp_num=int(d.get("mp_num", 8)),
        )


__all__ = ["PROGEN2_PRESETS", "ProGen2Config"]
