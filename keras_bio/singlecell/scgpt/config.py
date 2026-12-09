"""Configuration for scGPT single-cell foundation models in Keras 3.

Supports the official `scGPT_human` whole-human checkpoint (`tdc/scGPT` /
`bowang-lab/scGPT`: 12 layers, 512d, 8 heads, 60,697 human genes trained on
33 million single cells; Cui et al., *Nature Methods* 2024) as well as custom
single-cell and multi-omics scGPT architectures.
"""

from dataclasses import asdict, dataclass, fields
from typing import Any, Dict, Optional


SCGPT_PRESETS: Dict[str, Dict[str, Any]] = {
    "scgpt_human": {
        "vocab_size": 60697,
        "hidden_size": 512,
        "intermediate_size": 512,
        "num_hidden_layers": 12,
        "num_attention_heads": 8,
        "hidden_act": "relu",
        "dropout": 0.2,
        "layer_norm_eps": 1e-5,
        "pre_norm": False,
        "input_emb_style": "continuous",
        "n_input_bins": 51,
        "max_value": 512.0,
        "cell_emb_style": "cls",
        "explicit_zero_prob": False,
        "use_mvc_decoder": False,
        "use_batch_labels": False,
        "num_batch_labels": 0,
        "nlayers_cls": 3,
        "num_labels": 2,
        "pad_token_id": 60694,
        "cls_token_id": 60695,
        "eoc_token_id": 60696,
        "pad_value": -2.0,
        "mask_value": -1.0,
        "max_seq_len": 1200,
        "hf_repo_id": "tdc/scGPT",
    },
}


@dataclass
class ScGPTConfig:
    """Architecture configuration for scGPT single-cell Transformers.

    Args:
        vocab_size: Gene vocabulary size including special tokens (60,697 for `scGPT_human`).
        hidden_size: Embedding and Transformer hidden dimensionality (`embsize`, 512).
        intermediate_size: Feed-forward inner dimension (`d_hid`, 512 in `scGPT_human`).
        num_hidden_layers: Number of Transformer encoder layers (`nlayers`, 12).
        num_attention_heads: Number of attention heads per layer (`nhead`, 8).
        hidden_act: Transformer feed-forward activation (`"relu"` or `"gelu"`).
        dropout: Dropout rate across value encoder, attention, and MLP blocks.
        layer_norm_eps: Layer normalization epsilon (`1e-5` matching PyTorch `nn.LayerNorm`).
        pre_norm: Whether to use Pre-LN (`True`) or Post-LN (`False`, default in `scGPT_human`).
        input_emb_style: Expression value encoding (`"continuous"` MLP or `"category"` bin lookup).
        n_input_bins: Number of expression bins (51 for quantile binning: 0..50).
        max_value: Upper clamp on continuous expression inputs (`512.0`).
        cell_emb_style: Cell embedding pooling (`"cls"` or `"avg-pool"`).
        explicit_zero_prob: Whether `ExprDecoder` additionally predicts zero-inflation probabilities.
        use_mvc_decoder: Whether to attach the Masked Value Prediction for Cell (`MVCDecoder`) head.
        use_batch_labels: Whether to add batch-ID conditioning embeddings.
        num_batch_labels: Number of distinct batch IDs when `use_batch_labels=True`.
        nlayers_cls: Number of layers in `ScGPTClsDecoder` (default 3).
        num_labels: Output class count for `ScGPTForCellClassification`.
        pad_token_id: Vocabulary ID for `<pad>` (60694 in `scGPT_human`).
        cls_token_id: Vocabulary ID for `<cls>` (60695 in `scGPT_human`).
        eoc_token_id: Vocabulary ID for `<eoc>` (60696 in `scGPT_human`).
        pad_value: Sentinel expression value for padded positions (`-2.0`).
        mask_value: Sentinel expression value for masked genes (`-1.0`).
        max_seq_len: Default maximum gene sequence length per cell (`1200`).
    """

    vocab_size: int = 60697
    hidden_size: int = 512
    intermediate_size: int = 512
    num_hidden_layers: int = 12
    num_attention_heads: int = 8
    hidden_act: str = "relu"
    dropout: float = 0.2
    layer_norm_eps: float = 1e-5
    pre_norm: bool = False
    input_emb_style: str = "continuous"
    n_input_bins: int = 51
    max_value: float = 512.0
    cell_emb_style: str = "cls"
    explicit_zero_prob: bool = False
    use_mvc_decoder: bool = False
    use_batch_labels: bool = False
    num_batch_labels: int = 0
    nlayers_cls: int = 3
    num_labels: int = 2
    pad_token_id: int = 60694
    cls_token_id: int = 60695
    eoc_token_id: int = 60696
    pad_value: float = -2.0
    mask_value: float = -1.0
    max_seq_len: int = 1200

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "ScGPTConfig":
        valid = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in config_dict.items() if k in valid}
        return cls(**filtered)

    @classmethod
    def from_preset(cls, preset_name: str, **overrides: Any) -> "ScGPTConfig":
        key = preset_name.lower().replace("-", "_")
        if key not in SCGPT_PRESETS:
            available = ", ".join(sorted(SCGPT_PRESETS.keys()))
            raise ValueError(
                f"Unknown scGPT preset '{preset_name}'. Available presets: {available}"
            )
        preset = dict(SCGPT_PRESETS[key])
        preset.pop("hf_repo_id", None)
        preset.update(overrides)
        return cls.from_dict(preset)

    @classmethod
    def from_hf(cls, hf_config: Dict[str, Any], **overrides: Any) -> "ScGPTConfig":
        """Maps a `tdc/scGPT`, `bowang-lab/scGPT` (`args.json`), or HF `config.json` dict."""
        d = dict(hf_config)
        norm_scheme = str(d.get("norm_scheme", "post")).lower()
        pre_norm = bool(d.get("pre_norm", norm_scheme == "pre"))

        cfg = cls(
            vocab_size=int(d.get("vocab_size", 60697)),
            hidden_size=int(d.get("hidden_size", d.get("embsize", 512))),
            intermediate_size=int(d.get("intermediate_size", d.get("d_hid", 512))),
            num_hidden_layers=int(d.get("num_hidden_layers", d.get("nlayers", 12))),
            num_attention_heads=int(d.get("num_attention_heads", d.get("nhead", 8))),
            hidden_act=str(d.get("hidden_act", "relu")),
            dropout=float(d.get("dropout", 0.2)),
            layer_norm_eps=float(d.get("layer_norm_eps", 1e-5)),
            pre_norm=pre_norm,
            input_emb_style=str(d.get("input_emb_style", "continuous")),
            n_input_bins=int(d.get("n_input_bins", 51)),
            max_value=float(d.get("max_value", 512.0)),
            cell_emb_style=str(d.get("cell_emb_style", "cls")),
            explicit_zero_prob=bool(d.get("explicit_zero_prob", False)),
            use_mvc_decoder=bool(d.get("use_mvc_decoder", False)),
            use_batch_labels=bool(d.get("use_batch_labels", False)),
            num_batch_labels=int(d.get("num_batch_labels", 0) or 0),
            nlayers_cls=int(d.get("nlayers_cls", 3)),
            num_labels=int(d.get("num_labels", 2)),
            pad_token_id=int(d.get("pad_token_id", 60694)),
            cls_token_id=int(d.get("cls_token_id", 60695)),
            eoc_token_id=int(d.get("eoc_token_id", 60696)),
            pad_value=float(d.get("pad_value", -2.0)),
            mask_value=float(d.get("mask_value", -1.0)),
            max_seq_len=int(d.get("max_seq_len", d.get("max_position_embeddings", 1200))),
        )
        for k, v in overrides.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
        return cfg
