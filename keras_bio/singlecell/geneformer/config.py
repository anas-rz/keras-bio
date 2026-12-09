"""Configuration for Geneformer single-cell transcriptomics foundation models.

Supports official `ctheodoris/Geneformer` checkpoints (Theodoris et al., Nature 2023):
- `geneformer_v1_10m` (`Geneformer-V1-10M`: 6L, 256d, 2048 genes, 30M cells)
- `geneformer_v2_104m` (`Geneformer-V2-104M`: 12L, 768d, 4096 genes, 104M cells)
- `geneformer_v2_104m_cancer` (`Geneformer-V2-104M_CLcancer`)
- `geneformer_v2_316m` (`Geneformer-V2-316M`: 18L, 1152d, 4096 genes, 104M cells)
"""

from dataclasses import asdict, dataclass, fields
from typing import Any, Dict, Optional


GENEFORMER_PRESETS: Dict[str, Dict[str, Any]] = {
    "geneformer_v1_10m": {
        "vocab_size": 25426,
        "hidden_size": 256,
        "num_hidden_layers": 6,
        "num_attention_heads": 4,
        "intermediate_size": 512,
        "max_position_embeddings": 2048,
        "type_vocab_size": 2,
        "hidden_act": "relu",
        "layer_norm_eps": 1e-12,
        "hidden_dropout_prob": 0.02,
        "attention_probs_dropout_prob": 0.02,
        "pad_token_id": 0,
        "mask_token_id": 1,
        "cls_token_id": None,
        "eos_token_id": None,
        "model_version": "V1",
        "hf_repo_id": "ctheodoris/Geneformer",
        "hf_subfolder": "Geneformer-V1-10M",
    },
    "geneformer_v2_104m": {
        "vocab_size": 20275,
        "hidden_size": 768,
        "num_hidden_layers": 12,
        "num_attention_heads": 12,
        "intermediate_size": 3072,
        "max_position_embeddings": 4096,
        "type_vocab_size": 2,
        "hidden_act": "relu",
        "layer_norm_eps": 1e-12,
        "hidden_dropout_prob": 0.02,
        "attention_probs_dropout_prob": 0.02,
        "pad_token_id": 0,
        "mask_token_id": 1,
        "cls_token_id": 2,
        "eos_token_id": 3,
        "model_version": "V2",
        "hf_repo_id": "ctheodoris/Geneformer",
        "hf_subfolder": "Geneformer-V2-104M",
    },
    "geneformer_v2_104m_cancer": {
        "vocab_size": 20275,
        "hidden_size": 768,
        "num_hidden_layers": 12,
        "num_attention_heads": 12,
        "intermediate_size": 3072,
        "max_position_embeddings": 4096,
        "type_vocab_size": 2,
        "hidden_act": "relu",
        "layer_norm_eps": 1e-12,
        "hidden_dropout_prob": 0.02,
        "attention_probs_dropout_prob": 0.02,
        "pad_token_id": 0,
        "mask_token_id": 1,
        "cls_token_id": 2,
        "eos_token_id": 3,
        "model_version": "V2",
        "hf_repo_id": "ctheodoris/Geneformer",
        "hf_subfolder": "Geneformer-V2-104M_CLcancer",
    },
    "geneformer_v2_316m": {
        "vocab_size": 20275,
        "hidden_size": 1152,
        "num_hidden_layers": 18,
        "num_attention_heads": 18,
        "intermediate_size": 4608,
        "max_position_embeddings": 4096,
        "type_vocab_size": 2,
        "hidden_act": "relu",
        "layer_norm_eps": 1e-12,
        "hidden_dropout_prob": 0.02,
        "attention_probs_dropout_prob": 0.02,
        "pad_token_id": 0,
        "mask_token_id": 1,
        "cls_token_id": 2,
        "eos_token_id": 3,
        "model_version": "V2",
        "hf_repo_id": "ctheodoris/Geneformer",
        "hf_subfolder": "Geneformer-V2-316M",
    },
}


@dataclass
class GeneformerConfig:
    """Architecture configuration for Geneformer BERT-based single-cell encoders.

    Args:
        vocab_size: Number of gene tokens + special tokens (25426 for V1, 20275 for V2).
        hidden_size: Encoder hidden dimensionality (256, 768, or 1152).
        num_hidden_layers: Number of Transformer encoder blocks (6, 12, or 18).
        num_attention_heads: Number of self-attention heads per layer.
        intermediate_size: Feed-forward intermediate projection size.
        max_position_embeddings: Maximum rank-ordered gene sequence length (2048 or 4096).
        type_vocab_size: Token-type embedding vocabulary size (2).
        hidden_act: Activation function (`"relu"` in official Geneformer checkpoints).
        layer_norm_eps: Layer normalization epsilon (`1e-12`).
        hidden_dropout_prob: Dropout probability on embeddings and residual sublayers.
        attention_probs_dropout_prob: Dropout probability on attention weights.
        classifier_dropout: Optional dropout override for classification heads.
        initializer_range: TruncatedNormal initializer standard deviation.
        pad_token_id: Padding token ID (`0`).
        mask_token_id: Mask token ID (`1`).
        cls_token_id: Optional CLS token ID (`None` for V1, `2` for V2).
        eos_token_id: Optional EOS token ID (`None` for V1, `3` for V2).
        tie_word_embeddings: Whether MLM decoder ties input word embeddings (`True`).
        num_labels: Output class count for cell-type or gene-level classification heads.
        model_version: `"V1"` (30M corpus, no CLS/EOS) or `"V2"` (104M corpus, CLS/EOS).
    """

    vocab_size: int = 25426
    hidden_size: int = 256
    num_hidden_layers: int = 6
    num_attention_heads: int = 4
    intermediate_size: int = 512
    max_position_embeddings: int = 2048
    type_vocab_size: int = 2
    hidden_act: str = "relu"
    layer_norm_eps: float = 1e-12
    hidden_dropout_prob: float = 0.02
    attention_probs_dropout_prob: float = 0.02
    classifier_dropout: Optional[float] = None
    initializer_range: float = 0.02
    pad_token_id: int = 0
    mask_token_id: int = 1
    cls_token_id: Optional[int] = None
    eos_token_id: Optional[int] = None
    tie_word_embeddings: bool = True
    num_labels: int = 2
    model_version: str = "V1"

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "GeneformerConfig":
        valid = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in config_dict.items() if k in valid}
        return cls(**filtered)

    @classmethod
    def from_preset(cls, preset_name: str, **overrides: Any) -> "GeneformerConfig":
        """Creates a GeneformerConfig from a named preset."""
        key = preset_name.lower().replace("-", "_")
        if key not in GENEFORMER_PRESETS:
            available = ", ".join(sorted(GENEFORMER_PRESETS.keys()))
            raise ValueError(
                f"Unknown Geneformer preset '{preset_name}'. Available presets: {available}"
            )
        preset = dict(GENEFORMER_PRESETS[key])
        preset.pop("hf_repo_id", None)
        preset.pop("hf_subfolder", None)
        preset.update(overrides)
        return cls.from_dict(preset)

    @classmethod
    def from_hf(cls, hf_config: Any, **overrides: Any) -> "GeneformerConfig":
        """Maps a Hugging Face BERT/Geneformer config dict or object to `GeneformerConfig`."""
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

        vocab_size = d.get("vocab_size", 25426)
        max_pos = d.get("max_position_embeddings", 2048)
        is_v2 = vocab_size == 20275 or max_pos >= 4096

        cfg = cls(
            vocab_size=vocab_size,
            hidden_size=d.get("hidden_size", 256),
            num_hidden_layers=d.get("num_hidden_layers", 6),
            num_attention_heads=d.get("num_attention_heads", 4),
            intermediate_size=d.get("intermediate_size", 512),
            max_position_embeddings=max_pos,
            type_vocab_size=d.get("type_vocab_size", 2),
            hidden_act=d.get("hidden_act", "relu"),
            layer_norm_eps=d.get("layer_norm_eps", 1e-12),
            hidden_dropout_prob=d.get("hidden_dropout_prob", 0.02),
            attention_probs_dropout_prob=d.get("attention_probs_dropout_prob", 0.02),
            classifier_dropout=d.get("classifier_dropout", None),
            initializer_range=d.get("initializer_range", 0.02),
            pad_token_id=d.get("pad_token_id", 0),
            mask_token_id=d.get("mask_token_id", 1),
            cls_token_id=2 if is_v2 else None,
            eos_token_id=3 if is_v2 else None,
            tie_word_embeddings=d.get("tie_word_embeddings", True),
            num_labels=num_labels,
            model_version="V2" if is_v2 else "V1",
        )
        for k, v in overrides.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
        return cfg
