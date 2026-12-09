"""Utilities for converting official PyTorch/HuggingFace scGPT weights to Keras 3.

Supports:
- `tdc/scGPT` (`model.safetensors`, Harvard TDC whole-human scGPT mirror)
- Original `bowang-lab/scGPT` (`best_model.pt` / `scgpt_gh_repo_original_model.bin`,
  including FlashAttention `Wqkv.*` and standard `in_proj_*` conventions)
- `kaichenxu/cape_scgpt` (`model.safetensors`)
"""

import json
import re
from typing import Any, Dict, Optional, Type

import keras
import numpy as np

from keras_bio.singlecell.scgpt.config import ScGPTConfig


def _to_numpy(val: Any) -> np.ndarray:
    if hasattr(val, "detach"):
        return val.detach().cpu().numpy()
    return np.asarray(val)


def _normalize_scgpt_state_dict(raw_sd: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """Normalizes key prefixes across `tdc/scGPT` and `bowang-lab/scGPT` checkpoints."""
    sd: Dict[str, np.ndarray] = {}
    for k, v in raw_sd.items():
        arr = _to_numpy(v)
        nk = k
        if nk.startswith("model."):
            nk = nk[len("model.") :]
        # Canonicalize FlashAttention `Wqkv` -> `in_proj`
        nk = nk.replace(".self_attn.Wqkv.weight", ".self_attn.in_proj_weight")
        nk = nk.replace(".self_attn.Wqkv.bias", ".self_attn.in_proj_bias")
        nk = nk.replace(".self_attn.in_proj.weight", ".self_attn.in_proj_weight")
        nk = nk.replace(".self_attn.in_proj.bias", ".self_attn.in_proj_bias")
        # Canonicalize `encoder.` -> `gene_encoder.`, `transformer_encoder.` -> `transformer.`, `decoder.` -> `expr_decoder.`
        if nk.startswith("encoder."):
            sd["gene_" + nk] = arr
        if nk.startswith("transformer_encoder."):
            sd[nk.replace("transformer_encoder.", "transformer.", 1)] = arr
        if nk.startswith("decoder."):
            sd["expr_" + nk] = arr
        sd[nk] = arr
    return sd


def convert_scgpt_weights_from_pt(
    pt_state_dict: Dict[str, Any],
    keras_model: keras.Model,
) -> keras.Model:
    """Copies weights from an official PyTorch/safetensors scGPT state dict into Keras 3."""
    sd = _normalize_scgpt_state_dict(pt_state_dict)

    for kw in keras_model.weights:
        path = kw.path
        val = None

        # 1. Gene encoder
        if "gene_encoder/embedding/embeddings" in path:
            val = sd.get("gene_encoder.embedding.weight")
        elif "gene_encoder/enc_norm/gamma" in path:
            val = sd.get("gene_encoder.enc_norm.weight")
        elif "gene_encoder/enc_norm/beta" in path:
            val = sd.get("gene_encoder.enc_norm.bias")

        # 2. Value encoder (continuous or categorical)
        elif "value_encoder/linear1/kernel" in path:
            w = sd.get("value_encoder.linear1.weight")
            if w is not None:
                val = w.T
        elif "value_encoder/linear1/bias" in path:
            val = sd.get("value_encoder.linear1.bias")
        elif "value_encoder/linear2/kernel" in path:
            w = sd.get("value_encoder.linear2.weight")
            if w is not None:
                val = w.T
        elif "value_encoder/linear2/bias" in path:
            val = sd.get("value_encoder.linear2.bias")
        elif "value_encoder/norm/gamma" in path:
            val = sd.get("value_encoder.norm.weight")
        elif "value_encoder/norm/beta" in path:
            val = sd.get("value_encoder.norm.bias")
        elif "value_encoder/embedding/embeddings" in path:
            val = sd.get("value_encoder.embedding.weight")
        elif "value_encoder/enc_norm/gamma" in path:
            val = sd.get("value_encoder.enc_norm.weight")
        elif "value_encoder/enc_norm/beta" in path:
            val = sd.get("value_encoder.enc_norm.bias")

        # 3. Batch encoder
        elif "batch_encoder/embedding/embeddings" in path:
            val = sd.get("batch_encoder.embedding.weight")
        elif "batch_encoder/enc_norm/gamma" in path:
            val = sd.get("batch_encoder.enc_norm.weight")
        elif "batch_encoder/enc_norm/beta" in path:
            val = sd.get("batch_encoder.enc_norm.bias")

        # 4. Expression decoder (`expr_decoder.fc.{0,2,4}` & optional zero prob)
        elif "expr_decoder/fc0/kernel" in path:
            w = sd.get("expr_decoder.fc.0.weight")
            if w is not None:
                val = w.T
        elif "expr_decoder/fc0/bias" in path:
            val = sd.get("expr_decoder.fc.0.bias")
        elif "expr_decoder/fc2/kernel" in path:
            w = sd.get("expr_decoder.fc.2.weight")
            if w is not None:
                val = w.T
        elif "expr_decoder/fc2/bias" in path:
            val = sd.get("expr_decoder.fc.2.bias")
        elif "expr_decoder/fc4/kernel" in path:
            w = sd.get("expr_decoder.fc.4.weight")
            if w is not None:
                val = w.T
        elif "expr_decoder/fc4/bias" in path:
            val = sd.get("expr_decoder.fc.4.bias")
        elif "expr_decoder/zero_fc0/kernel" in path:
            w = sd.get("expr_decoder.zero_logit.0.weight")
            if w is not None:
                val = w.T
        elif "expr_decoder/zero_fc0/bias" in path:
            val = sd.get("expr_decoder.zero_logit.0.bias")
        elif "expr_decoder/zero_fc2/kernel" in path:
            w = sd.get("expr_decoder.zero_logit.2.weight")
            if w is not None:
                val = w.T
        elif "expr_decoder/zero_fc2/bias" in path:
            val = sd.get("expr_decoder.zero_logit.2.bias")
        elif "expr_decoder/zero_fc4/kernel" in path:
            w = sd.get("expr_decoder.zero_logit.4.weight")
            if w is not None:
                val = w.T
        elif "expr_decoder/zero_fc4/bias" in path:
            val = sd.get("expr_decoder.zero_logit.4.bias")

        # 5. MVC decoder
        elif "mvc_decoder/gene2query/kernel" in path:
            w = sd.get("mvc_decoder.gene2query.weight")
            if w is not None:
                val = w.T
        elif "mvc_decoder/gene2query/bias" in path:
            val = sd.get("mvc_decoder.gene2query.bias")
        elif "mvc_decoder/W/kernel" in path:
            w = sd.get("mvc_decoder.W.weight")
            if w is not None:
                val = w.T

        # 6. Classification decoder
        elif "cls_decoder/out_layer/kernel" in path:
            w = sd.get("cls_decoder.out_layer.weight")
            if w is not None:
                val = w.T
        elif "cls_decoder/out_layer/bias" in path:
            val = sd.get("cls_decoder.out_layer.bias")
        elif "cls_decoder/" in path:
            m_fc = re.search(r"cls_decoder/fc_(\d+)/(kernel|bias)", path)
            m_nm = re.search(r"cls_decoder/norm_(\d+)/(gamma|beta)", path)
            if m_fc:
                idx, kind = m_fc.groups()
                w = sd.get(f"cls_decoder._decoder.{idx}.0.{'weight' if kind == 'kernel' else 'bias'}")
                if w is not None:
                    val = w.T if kind == "kernel" else w
            elif m_nm:
                idx, kind = m_nm.groups()
                val = sd.get(f"cls_decoder._decoder.{idx}.2.{'weight' if kind == 'gamma' else 'bias'}")

        # 7. Transformer encoder layers
        else:
            match = re.search(r"layer_(\d+)/", path)
            if match:
                idx = match.group(1)
                prefix = f"transformer.layers.{idx}"
                if "self_attn/in_proj/kernel" in path:
                    w = sd.get(f"{prefix}.self_attn.in_proj_weight")
                    if w is not None:
                        val = w.T
                elif "self_attn/in_proj/bias" in path:
                    val = sd.get(f"{prefix}.self_attn.in_proj_bias")
                elif "self_attn/out_proj/kernel" in path:
                    w = sd.get(f"{prefix}.self_attn.out_proj.weight")
                    if w is not None:
                        val = w.T
                elif "self_attn/out_proj/bias" in path:
                    val = sd.get(f"{prefix}.self_attn.out_proj.bias")
                elif "linear1/kernel" in path:
                    w = sd.get(f"{prefix}.linear1.weight")
                    if w is not None:
                        val = w.T
                elif "linear1/bias" in path:
                    val = sd.get(f"{prefix}.linear1.bias")
                elif "linear2/kernel" in path:
                    w = sd.get(f"{prefix}.linear2.weight")
                    if w is not None:
                        val = w.T
                elif "linear2/bias" in path:
                    val = sd.get(f"{prefix}.linear2.bias")
                elif "norm1/gamma" in path:
                    val = sd.get(f"{prefix}.norm1.weight")
                elif "norm1/beta" in path:
                    val = sd.get(f"{prefix}.norm1.bias")
                elif "norm2/gamma" in path:
                    val = sd.get(f"{prefix}.norm2.weight")
                elif "norm2/beta" in path:
                    val = sd.get(f"{prefix}.norm2.bias")

        if val is not None:
            if tuple(val.shape) != tuple(kw.shape):
                raise ValueError(
                    f"Shape mismatch for weight '{path}': "
                    f"expected {tuple(kw.shape)}, got {tuple(val.shape)}."
                )
            kw.assign(val.astype(np.float32))

    return keras_model


def load_scgpt_from_hf(
    model_cls: Type[keras.Model],
    hf_id: str = "tdc/scGPT",
    weights_filename: Optional[str] = None,
    **kwargs: Any,
) -> keras.Model:
    """Downloads a pretrained scGPT checkpoint (`tdc/scGPT`) and loads it into Keras 3.

    Uses `model.safetensors` directly when available (zero PyTorch required at load time).
    """
    from huggingface_hub import hf_hub_download

    cfg_path = hf_hub_download(hf_id, "config.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        hf_cfg_dict = json.load(f)

    cfg_fields = set(ScGPTConfig.__dataclass_fields__.keys())
    cfg_overrides = {k: kwargs.pop(k) for k in list(kwargs.keys()) if k in cfg_fields}
    k_cfg = ScGPTConfig.from_hf(hf_cfg_dict, **cfg_overrides)

    keras_model = model_cls(config=k_cfg, **kwargs)
    dummy = {
        "gene_ids": np.zeros((1, 4), dtype=np.int32),
        "values": np.zeros((1, 4), dtype=np.float32),
        "attention_mask": np.ones((1, 4), dtype=np.int32),
    }
    keras_model(dummy, training=False)

    fname = weights_filename or "model.safetensors"
    w_path = hf_hub_download(hf_id, fname)
    if fname.endswith(".safetensors"):
        from safetensors.numpy import load_file

        sd = load_file(w_path)
    else:
        import torch

        sd = torch.load(w_path, map_location="cpu", weights_only=True)

    convert_scgpt_weights_from_pt(sd, keras_model)
    return keras_model
