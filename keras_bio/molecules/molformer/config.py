"""Configuration for IBM MoLFormer molecular language models in Keras 3.

Supports `ibm/MoLFormer-XL-both-10pct` (12 layers, 768 hidden dim, 12 heads,
Rotary Position Embeddings + O(N) Generalized Random Feature Linear Attention)
as well as custom MolFormer architectures.
"""

from dataclasses import asdict, dataclass, fields
from typing import Any, Dict, Optional


MOLFORMER_PRESETS: Dict[str, Dict[str, Any]] = {
    "molformer_xl_both_10pct": {
        "vocab_size": 2362,
        "hidden_size": 768,
        "num_hidden_layers": 12,
        "num_attention_heads": 12,
        "intermediate_size": 768,
        "hidden_act": "gelu",
        "hidden_dropout_prob": 0.1,
        "embedding_dropout_prob": 0.2,
        "classifier_dropout_prob": None,
        "classifier_skip_connection": True,
        "max_position_embeddings": 202,
        "initializer_range": 0.02,
        "layer_norm_eps": 1e-12,
        "num_random_features": 32,
        "feature_map_kernel": "relu",
        "linear_attention_eps": 1e-6,
        "deterministic_eval": True,
        "rope_theta": 10000.0,
        "pad_token_id": 2,
        "bos_token_id": 0,
        "eos_token_id": 1,
        "mask_token_id": 3,
        "unk_token_id": 2361,
        "tie_word_embeddings": False,
        "num_labels": 2,
        "hf_repo_id": "ibm/MoLFormer-XL-both-10pct",
    },
}


@dataclass
class MolFormerConfig:
    """Architecture configuration for MolFormer linear-attention Transformers.

    Args:
        vocab_size: SMILES vocabulary size (2362 for `ibm/MoLFormer-XL-both-10pct`).
        hidden_size: Hidden dimensionality of encoder layers and embeddings.
        num_hidden_layers: Number of Transformer encoder layers.
        num_attention_heads: Number of linear-attention heads per layer.
        intermediate_size: Feed-forward intermediate layer width (768 in MoLFormer-XL).
        hidden_act: Activation function for FFN, LM head, and classification head ("gelu").
        hidden_dropout_prob: Dropout probability for encoder residual & classification layers.
        embedding_dropout_prob: Dropout probability applied after token embeddings.
        classifier_dropout_prob: Optional dropout override for the classification head.
        classifier_skip_connection: Whether `MolFormerClassificationHead` adds residual skips.
        max_position_embeddings: Default cached sequence length for Rotary Embeddings.
        initializer_range: Standard deviation for weight initialization.
        layer_norm_eps: Layer normalization epsilon (`1e-12` in MoLFormer-XL).
        num_random_features: Number of orthogonal random feature components per head (32).
        feature_map_kernel: Non-negative kernel applied to projected queries/keys ("relu").
        linear_attention_eps: Numerical stabilizer epsilon for linear attention denominator.
        deterministic_eval: If True, uses stored orthogonal feature weights during inference
            (`training=False`) for reproducible predictions & exact PyTorch parity. If False,
            redraws orthogonal random features on every forward pass.
        rope_theta: Base frequency for Rotary Position Embeddings (10000.0).
        pad_token_id: Vocabulary ID for `<pad>` (2).
        bos_token_id: Vocabulary ID for `<bos>` (0).
        eos_token_id: Vocabulary ID for `<eos>` (1).
        mask_token_id: Vocabulary ID for `<mask>` (3).
        unk_token_id: Vocabulary ID for `<unk>` (2361).
        tie_word_embeddings: Whether MLM decoder shares weights with word embeddings.
        num_labels: Number of output classes/targets for `MolFormerForSequenceClassification`.
    """

    vocab_size: int = 2362
    hidden_size: int = 768
    num_hidden_layers: int = 12
    num_attention_heads: int = 12
    intermediate_size: int = 768
    hidden_act: str = "gelu"
    hidden_dropout_prob: float = 0.1
    embedding_dropout_prob: float = 0.2
    classifier_dropout_prob: Optional[float] = None
    classifier_skip_connection: bool = True
    max_position_embeddings: int = 202
    initializer_range: float = 0.02
    layer_norm_eps: float = 1e-12
    num_random_features: int = 32
    feature_map_kernel: str = "relu"
    linear_attention_eps: float = 1e-6
    deterministic_eval: bool = True
    rope_theta: float = 10000.0
    pad_token_id: int = 2
    bos_token_id: int = 0
    eos_token_id: int = 1
    mask_token_id: int = 3
    unk_token_id: int = 2361
    tie_word_embeddings: bool = False
    num_labels: int = 2

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "MolFormerConfig":
        valid = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in config_dict.items() if k in valid}
        return cls(**filtered)

    @classmethod
    def from_preset(cls, preset_name: str, **overrides: Any) -> "MolFormerConfig":
        """Creates a MolFormerConfig from a named preset."""
        key = preset_name.lower().replace("-", "_")
        if key not in MOLFORMER_PRESETS:
            available = ", ".join(sorted(MOLFORMER_PRESETS.keys()))
            raise ValueError(
                f"Unknown MolFormer preset '{preset_name}'. Available presets: {available}"
            )
        preset = dict(MOLFORMER_PRESETS[key])
        preset.pop("hf_repo_id", None)
        preset.update(overrides)
        return cls.from_dict(preset)

    @classmethod
    def from_hf(cls, hf_config: Any, **overrides: Any) -> "MolFormerConfig":
        """Maps a Hugging Face `MolformerConfig` dict or object to `MolFormerConfig`."""
        if hasattr(hf_config, "to_dict"):
            d = hf_config.to_dict()
        elif isinstance(hf_config, dict):
            d = dict(hf_config)
        else:
            raise TypeError(
                f"Expected dict or HuggingFace config object, got {type(hf_config)}"
            )

        num_labels = d.get("num_labels")
        if num_labels is None:
            if isinstance(d.get("id2label"), dict) and len(d["id2label"]) > 0:
                num_labels = len(d["id2label"])
            elif hasattr(hf_config, "num_labels") and hf_config.num_labels is not None:
                num_labels = int(hf_config.num_labels)
            else:
                num_labels = 2

        cfg = cls(
            vocab_size=d.get("vocab_size", 2362),
            hidden_size=d.get("hidden_size", 768),
            num_hidden_layers=d.get("num_hidden_layers", 12),
            num_attention_heads=d.get("num_attention_heads", 12),
            intermediate_size=d.get("intermediate_size", 768),
            hidden_act=d.get("hidden_act", "gelu"),
            hidden_dropout_prob=d.get("hidden_dropout_prob", 0.1),
            embedding_dropout_prob=d.get("embedding_dropout_prob", 0.2),
            classifier_dropout_prob=d.get("classifier_dropout_prob", None),
            classifier_skip_connection=d.get("classifier_skip_connection", True),
            max_position_embeddings=d.get("max_position_embeddings", 202),
            initializer_range=d.get("initializer_range", 0.02),
            layer_norm_eps=d.get("layer_norm_eps", 1e-12),
            num_random_features=d.get("num_random_features", 32),
            feature_map_kernel=d.get("feature_map_kernel", "relu"),
            linear_attention_eps=d.get("linear_attention_eps", 1e-6),
            deterministic_eval=d.get("deterministic_eval", True),
            rope_theta=d.get("rope_theta", 10000.0),
            pad_token_id=d.get("pad_token_id", 2),
            bos_token_id=d.get("bos_token_id", 0),
            eos_token_id=d.get("eos_token_id", 1),
            mask_token_id=d.get("mask_token_id", 3),
            unk_token_id=d.get("unk_token_id", 2361),
            tie_word_embeddings=d.get("tie_word_embeddings", False),
            num_labels=num_labels,
        )
        for k, v in overrides.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
        return cfg
