"""Configuration for ChemBERTa molecular language models in Keras 3.

Supports both ChemBERTa-2 checkpoints (`DeepChem/ChemBERTa-5M-MLM`,
`DeepChem/ChemBERTa-10M-MLM`, `DeepChem/ChemBERTa-77M-MLM`, and their
Multi-Task Regression `MTR` counterparts) and ChemBERTa-1 checkpoints
(`seyonec/ChemBERTa-zinc-base-v1`).
"""

from dataclasses import asdict, dataclass, fields
from typing import Any, Dict, List, Optional


CHEMBERTA_PRESETS: Dict[str, Dict[str, Any]] = {
    "chemberta_5m_mlm": {
        "vocab_size": 600,
        "hidden_size": 384,
        "num_hidden_layers": 3,
        "num_attention_heads": 12,
        "intermediate_size": 464,
        "max_position_embeddings": 515,
        "type_vocab_size": 1,
        "hidden_act": "gelu",
        "layer_norm_eps": 1e-12,
        "hidden_dropout_prob": 0.144,
        "attention_probs_dropout_prob": 0.109,
        "pad_token_id": 1,
        "bos_token_id": 0,
        "eos_token_id": 2,
        "num_labels": 2,
        "hf_repo_id": "DeepChem/ChemBERTa-5M-MLM",
    },
    "chemberta_10m_mlm": {
        "vocab_size": 600,
        "hidden_size": 384,
        "num_hidden_layers": 3,
        "num_attention_heads": 12,
        "intermediate_size": 464,
        "max_position_embeddings": 515,
        "type_vocab_size": 1,
        "hidden_act": "gelu",
        "layer_norm_eps": 1e-12,
        "hidden_dropout_prob": 0.144,
        "attention_probs_dropout_prob": 0.109,
        "pad_token_id": 1,
        "bos_token_id": 0,
        "eos_token_id": 2,
        "num_labels": 2,
        "hf_repo_id": "DeepChem/ChemBERTa-10M-MLM",
    },
    "chemberta_77m_mlm": {
        "vocab_size": 600,
        "hidden_size": 384,
        "num_hidden_layers": 3,
        "num_attention_heads": 12,
        "intermediate_size": 464,
        "max_position_embeddings": 515,
        "type_vocab_size": 1,
        "hidden_act": "gelu",
        "layer_norm_eps": 1e-12,
        "hidden_dropout_prob": 0.144,
        "attention_probs_dropout_prob": 0.109,
        "pad_token_id": 1,
        "bos_token_id": 0,
        "eos_token_id": 2,
        "num_labels": 2,
        "hf_repo_id": "DeepChem/ChemBERTa-77M-MLM",
    },
    "chemberta_5m_mtr": {
        "vocab_size": 600,
        "hidden_size": 384,
        "num_hidden_layers": 3,
        "num_attention_heads": 12,
        "intermediate_size": 464,
        "max_position_embeddings": 515,
        "type_vocab_size": 1,
        "hidden_act": "gelu",
        "layer_norm_eps": 1e-12,
        "hidden_dropout_prob": 0.144,
        "attention_probs_dropout_prob": 0.109,
        "pad_token_id": 1,
        "bos_token_id": 0,
        "eos_token_id": 2,
        "num_labels": 199,
        "hf_repo_id": "DeepChem/ChemBERTa-5M-MTR",
    },
    "chemberta_10m_mtr": {
        "vocab_size": 600,
        "hidden_size": 384,
        "num_hidden_layers": 3,
        "num_attention_heads": 12,
        "intermediate_size": 464,
        "max_position_embeddings": 515,
        "type_vocab_size": 1,
        "hidden_act": "gelu",
        "layer_norm_eps": 1e-12,
        "hidden_dropout_prob": 0.144,
        "attention_probs_dropout_prob": 0.109,
        "pad_token_id": 1,
        "bos_token_id": 0,
        "eos_token_id": 2,
        "num_labels": 199,
        "hf_repo_id": "DeepChem/ChemBERTa-10M-MTR",
    },
    "chemberta_77m_mtr": {
        "vocab_size": 600,
        "hidden_size": 384,
        "num_hidden_layers": 3,
        "num_attention_heads": 12,
        "intermediate_size": 464,
        "max_position_embeddings": 515,
        "type_vocab_size": 1,
        "hidden_act": "gelu",
        "layer_norm_eps": 1e-12,
        "hidden_dropout_prob": 0.144,
        "attention_probs_dropout_prob": 0.109,
        "pad_token_id": 1,
        "bos_token_id": 0,
        "eos_token_id": 2,
        "num_labels": 199,
        "hf_repo_id": "DeepChem/ChemBERTa-77M-MTR",
    },
    "chemberta_zinc_base_v1": {
        "vocab_size": 767,
        "hidden_size": 768,
        "num_hidden_layers": 6,
        "num_attention_heads": 12,
        "intermediate_size": 3072,
        "max_position_embeddings": 514,
        "type_vocab_size": 1,
        "hidden_act": "gelu",
        "layer_norm_eps": 1e-5,
        "hidden_dropout_prob": 0.1,
        "attention_probs_dropout_prob": 0.1,
        "pad_token_id": 1,
        "bos_token_id": 0,
        "eos_token_id": 2,
        "num_labels": 2,
        "hf_repo_id": "seyonec/ChemBERTa-zinc-base-v1",
    },
}


@dataclass
class ChemBERTaConfig:
    """Architecture configuration for ChemBERTa RoBERTa-based molecular encoders.

    Args:
        vocab_size: Vocabulary size (600 for ChemBERTa-2, 767 for ChemBERTa-1 ZINC).
        hidden_size: Dimensionality of encoder hidden representations.
        num_hidden_layers: Number of Transformer encoder layers.
        num_attention_heads: Number of attention heads per layer.
        intermediate_size: Feed-forward intermediate projection size.
        max_position_embeddings: Maximum position embedding table size.
        type_vocab_size: Segment/token-type embedding vocabulary size (typically 1).
        hidden_act: Activation function in feed-forward and LM head ("gelu").
        layer_norm_eps: Layer normalization epsilon.
        hidden_dropout_prob: Dropout probability for hidden states.
        attention_probs_dropout_prob: Dropout probability for attention weights.
        classifier_dropout: Optional dropout override for classification/regression heads.
        initializer_range: TruncatedNormal initializer standard deviation.
        pad_token_id: Padding index used in RoBERTa position-ID offsets (typically 1).
        bos_token_id: Beginning-of-sequence token ID in config.
        eos_token_id: End-of-sequence token ID in config.
        tie_word_embeddings: Whether MLM decoder shares weights with word embeddings.
        num_labels: Number of output classes or multi-task regression targets.
        norm_mean: Optional list of per-target normalization means (used by MTR models).
        norm_std: Optional list of per-target normalization standard deviations (MTR).
    """

    vocab_size: int = 600
    hidden_size: int = 384
    num_hidden_layers: int = 3
    num_attention_heads: int = 12
    intermediate_size: int = 464
    max_position_embeddings: int = 515
    type_vocab_size: int = 1
    hidden_act: str = "gelu"
    layer_norm_eps: float = 1e-12
    hidden_dropout_prob: float = 0.144
    attention_probs_dropout_prob: float = 0.109
    classifier_dropout: Optional[float] = None
    initializer_range: float = 0.02
    pad_token_id: int = 1
    bos_token_id: int = 0
    eos_token_id: int = 2
    tie_word_embeddings: bool = True
    num_labels: int = 2
    norm_mean: Optional[List[float]] = None
    norm_std: Optional[List[float]] = None

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "ChemBERTaConfig":
        valid = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in config_dict.items() if k in valid}
        return cls(**filtered)

    @classmethod
    def from_preset(cls, preset_name: str, **overrides: Any) -> "ChemBERTaConfig":
        """Creates a ChemBERTaConfig from a named preset."""
        key = preset_name.lower().replace("-", "_")
        if key not in CHEMBERTA_PRESETS:
            available = ", ".join(sorted(CHEMBERTA_PRESETS.keys()))
            raise ValueError(
                f"Unknown ChemBERTa preset '{preset_name}'. Available presets: {available}"
            )
        preset = dict(CHEMBERTA_PRESETS[key])
        preset.pop("hf_repo_id", None)
        preset.update(overrides)
        return cls.from_dict(preset)

    @classmethod
    def from_hf(cls, hf_config: Any, **overrides: Any) -> "ChemBERTaConfig":
        """Maps a Hugging Face RoBERTa/ChemBERTa config dict or object to ChemBERTaConfig."""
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
            elif isinstance(d.get("norm_mean"), list) and len(d["norm_mean"]) > 0:
                num_labels = len(d["norm_mean"])
            else:
                num_labels = 2

        norm_mean = d.get("norm_mean")
        norm_std = d.get("norm_std")

        cfg = cls(
            vocab_size=d.get("vocab_size", 600),
            hidden_size=d.get("hidden_size", 384),
            num_hidden_layers=d.get("num_hidden_layers", 3),
            num_attention_heads=d.get("num_attention_heads", 12),
            intermediate_size=d.get("intermediate_size", 464),
            max_position_embeddings=d.get("max_position_embeddings", 515),
            type_vocab_size=d.get("type_vocab_size", 1),
            hidden_act=d.get("hidden_act", "gelu"),
            layer_norm_eps=d.get("layer_norm_eps", 1e-12),
            hidden_dropout_prob=d.get("hidden_dropout_prob", 0.144),
            attention_probs_dropout_prob=d.get("attention_probs_dropout_prob", 0.109),
            classifier_dropout=d.get("classifier_dropout", None),
            initializer_range=d.get("initializer_range", 0.02),
            pad_token_id=d.get("pad_token_id", 1),
            bos_token_id=d.get("bos_token_id", 0),
            eos_token_id=d.get("eos_token_id", 2),
            tie_word_embeddings=d.get("tie_word_embeddings", True),
            num_labels=num_labels,
            norm_mean=[float(x) for x in norm_mean] if norm_mean is not None else None,
            norm_std=[float(x) for x in norm_std] if norm_std is not None else None,
        )
        for k, v in overrides.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
        return cfg
