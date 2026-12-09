"""Weight conversion utilities for porting Hugging Face ProGen2 checkpoints to Keras 3."""

from typing import Any, Dict, Type

import keras
import numpy as np

from keras_bio.protein.progen2.config import ProGen2Config
from keras_bio.protein.progen2.modeling import ProGen2ForCausalLM, ProGen2Model


def _to_numpy(val: Any) -> np.ndarray:
    if hasattr(val, "detach"):
        return val.detach().cpu().numpy()
    return np.asarray(val)


def convert_progen2_weights_from_hf(
    hf_state_dict: Dict[str, Any],
    keras_model: keras.Model,
) -> keras.Model:
    """Copies weights from a Hugging Face ProGen2 state dict into a Keras ProGen2 model."""
    sd = {k: _to_numpy(v).astype(np.float32) for k, v in hf_state_dict.items()}

    if not keras_model.built:
        keras_model.build((None, 8))

    if isinstance(keras_model, ProGen2ForCausalLM):
        backbone = keras_model.transformer
        prefix = "transformer." if "transformer.wte.weight" in sd else ""
        if "lm_head.weight" in sd:
            keras_model.lm_head.kernel.assign(sd["lm_head.weight"].T)
        if "lm_head.bias" in sd:
            keras_model.lm_head.bias.assign(sd["lm_head.bias"])
    else:
        backbone = keras_model
        prefix = "transformer." if "transformer.wte.weight" in sd else ""

    backbone.wte.embeddings.assign(sd[f"{prefix}wte.weight"])
    backbone.ln_f.gamma.assign(sd[f"{prefix}ln_f.weight"])
    backbone.ln_f.beta.assign(sd[f"{prefix}ln_f.bias"])

    for i, block in enumerate(backbone.blocks):
        p = f"{prefix}h.{i}."
        block.ln_1.gamma.assign(sd[f"{p}ln_1.weight"])
        block.ln_1.beta.assign(sd[f"{p}ln_1.bias"])

        block.attn.qkv_proj.kernel.assign(sd[f"{p}attn.qkv_proj.weight"].T)
        block.attn.out_proj.kernel.assign(sd[f"{p}attn.out_proj.weight"].T)

        block.mlp.fc_in.kernel.assign(sd[f"{p}mlp.fc_in.weight"].T)
        block.mlp.fc_in.bias.assign(sd[f"{p}mlp.fc_in.bias"])
        block.mlp.fc_out.kernel.assign(sd[f"{p}mlp.fc_out.weight"].T)
        block.mlp.fc_out.bias.assign(sd[f"{p}mlp.fc_out.bias"])

    return keras_model


def load_progen2_from_hf(
    model_cls: Type[keras.Model] = ProGen2ForCausalLM,
    hf_id: str = "hugohrban/progen2-small",
) -> keras.Model:
    """Loads a pretrained ProGen2 model directly from Hugging Face Hub.

    Supports official `hugohrban/progen2-small`, `hugohrban/progen2-medium`,
    `hugohrban/progen2-base`, `hugohrban/progen2-large`, etc. without requiring
    `trust_remote_code=True` (loads `config.json` and `pytorch_model.bin` /
    `model.safetensors` directly via `huggingface_hub`).
    """
    import json
    from huggingface_hub import hf_hub_download

    cfg_path = hf_hub_download(hf_id, "config.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg_dict = json.load(f)

    cfg = ProGen2Config.from_hf(cfg_dict)
    model = model_cls(config=cfg)
    model.build((None, 8))

    state_dict = None
    try:
        weights_path = hf_hub_download(hf_id, "model.safetensors")
        from safetensors.torch import load_file

        state_dict = load_file(weights_path)
    except Exception:
        import torch

        weights_path = hf_hub_download(hf_id, "pytorch_model.bin")
        state_dict = torch.load(weights_path, map_location="cpu", weights_only=False)

    return convert_progen2_weights_from_hf(state_dict, model)


__all__ = [
    "convert_progen2_weights_from_hf",
    "load_progen2_from_hf",
]
