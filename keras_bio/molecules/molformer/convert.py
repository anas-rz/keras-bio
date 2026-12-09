"""Utilities for converting Hugging Face IBM MoLFormer weights to Keras 3.

Loads `ibm/MoLFormer-XL-both-10pct` directly from `model.safetensors` (without
requiring `trust_remote_code=True` or PyTorch at load time), or transfers any
PyTorch state dict into a built Keras MolFormer model.
"""

import json
import re
from typing import Any, Dict, Type

import keras
import numpy as np

from keras_bio.molecules.molformer.config import MolFormerConfig


def _to_numpy(val: Any) -> np.ndarray:
    if hasattr(val, "detach"):
        return val.detach().cpu().numpy()
    return np.asarray(val)


def convert_molformer_weights_from_hf(
    hf_state_dict: Dict[str, Any],
    keras_model: keras.Model,
) -> keras.Model:
    """Copies weights from a Hugging Face MoLFormer state dict into a Keras model.

    Handles both `molformer.`-prefixed and unprefixed backbone keys, transposes
    2D Linear weights `(out_features, in_features)` to `(in_features, out_features)`,
    preserves orthogonal random feature matrices `(head_dim, num_random_features)`
    without transposition, and maps final LayerNorm, LM head, and residual
    classification head weights.

    Args:
        hf_state_dict: Mapping of HF/safetensors parameter names to arrays/tensors.
        keras_model: Instantiated and built Keras MolFormer model.

    Returns:
        The Keras model populated with transferred weights.
    """
    state_dict: Dict[str, np.ndarray] = {}
    for k, v in hf_state_dict.items():
        arr = _to_numpy(v)
        state_dict[k] = arr
        if k.startswith("molformer."):
            state_dict[k[len("molformer.") :]] = arr
        else:
            state_dict[f"molformer.{k}"] = arr

    for kw in keras_model.weights:
        path = kw.path
        val = None

        # 1. Word embeddings
        if "word_embeddings/embeddings" in path:
            val = state_dict.get("embeddings.word_embeddings.weight")

        # 2. Masked LM head
        elif "lm_head/transform_dense/kernel" in path:
            w = state_dict.get("lm_head.transform.dense.weight")
            if w is not None:
                val = w.T
        elif "lm_head/transform_dense/bias" in path:
            val = state_dict.get("lm_head.transform.dense.bias")
        elif "lm_head/transform_LayerNorm/gamma" in path:
            val = state_dict.get("lm_head.transform.LayerNorm.weight")
        elif "lm_head/transform_LayerNorm/beta" in path:
            val = state_dict.get("lm_head.transform.LayerNorm.bias")
        elif "lm_head/decoder/kernel" in path:
            w = state_dict.get("lm_head.decoder.weight")
            if w is not None:
                val = w.T

        # 3. Sequence Classification head
        elif "classifier/dense/kernel" in path:
            w = state_dict.get("classifier.dense.weight")
            if w is not None:
                val = w.T
        elif "classifier/dense/bias" in path:
            val = state_dict.get("classifier.dense.bias")
        elif "classifier/dense2/kernel" in path:
            w = state_dict.get("classifier.dense2.weight")
            if w is not None:
                val = w.T
        elif "classifier/dense2/bias" in path:
            val = state_dict.get("classifier.dense2.bias")
        elif "classifier/out_proj/kernel" in path:
            w = state_dict.get("classifier.out_proj.weight")
            if w is not None:
                val = w.T
        elif "classifier/out_proj/bias" in path:
            val = state_dict.get("classifier.out_proj.bias")

        # 4. Encoder layers
        elif re.search(r"layer_(\d+)/", path):
            idx = re.search(r"layer_(\d+)/", path).group(1)
            prefix = f"encoder.layer.{idx}"
            if "attention/self/query/kernel" in path:
                w = state_dict.get(f"{prefix}.attention.self.query.weight")
                if w is not None:
                    val = w.T
            elif "attention/self/query/bias" in path:
                val = state_dict.get(f"{prefix}.attention.self.query.bias")
            elif "attention/self/key/kernel" in path:
                w = state_dict.get(f"{prefix}.attention.self.key.weight")
                if w is not None:
                    val = w.T
            elif "attention/self/key/bias" in path:
                val = state_dict.get(f"{prefix}.attention.self.key.bias")
            elif "attention/self/value/kernel" in path:
                w = state_dict.get(f"{prefix}.attention.self.value.weight")
                if w is not None:
                    val = w.T
            elif "attention/self/value/bias" in path:
                val = state_dict.get(f"{prefix}.attention.self.value.bias")
            elif "attention/self/feature_map/weight" in path:
                # Stored as (head_dim, num_random_features) in both PyTorch and Keras
                val = state_dict.get(f"{prefix}.attention.self.feature_map.weight")
            elif "attention/dense/kernel" in path:
                w = state_dict.get(f"{prefix}.attention.output.dense.weight")
                if w is not None:
                    val = w.T
            elif "attention/dense/bias" in path:
                val = state_dict.get(f"{prefix}.attention.output.dense.bias")
            elif "attention/LayerNorm/gamma" in path:
                val = state_dict.get(f"{prefix}.attention.output.LayerNorm.weight")
            elif "attention/LayerNorm/beta" in path:
                val = state_dict.get(f"{prefix}.attention.output.LayerNorm.bias")
            elif "intermediate/dense/kernel" in path:
                w = state_dict.get(f"{prefix}.intermediate.dense.weight")
                if w is not None:
                    val = w.T
            elif "intermediate/dense/bias" in path:
                val = state_dict.get(f"{prefix}.intermediate.dense.bias")
            elif "output/dense/kernel" in path:
                w = state_dict.get(f"{prefix}.output.dense.weight")
                if w is not None:
                    val = w.T
            elif "output/dense/bias" in path:
                val = state_dict.get(f"{prefix}.output.dense.bias")
            elif "output/LayerNorm/gamma" in path:
                val = state_dict.get(f"{prefix}.output.LayerNorm.weight")
            elif "output/LayerNorm/beta" in path:
                val = state_dict.get(f"{prefix}.output.LayerNorm.bias")

        # 5. Final encoder LayerNorm (`molformer.LayerNorm`)
        elif path.endswith("LayerNorm/gamma"):
            val = state_dict.get("LayerNorm.weight")
        elif path.endswith("LayerNorm/beta"):
            val = state_dict.get("LayerNorm.bias")

        if val is not None:
            if tuple(val.shape) != tuple(kw.shape):
                raise ValueError(
                    f"Shape mismatch for weight '{path}': "
                    f"expected {tuple(kw.shape)}, got {tuple(val.shape)}."
                )
            kw.assign(val.astype(np.float32))

    return keras_model


def _download_hf_state_dict(hf_id: str) -> Dict[str, np.ndarray]:
    """Downloads MolFormer weights directly without `trust_remote_code`."""
    from huggingface_hub import hf_hub_download

    try:
        st_path = hf_hub_download(hf_id, "model.safetensors")
        from safetensors.numpy import load_file

        return load_file(st_path)
    except Exception:
        pass

    import torch

    bin_path = hf_hub_download(hf_id, "pytorch_model.bin")
    sd = torch.load(bin_path, map_location="cpu", weights_only=True)
    return {k: _to_numpy(v) for k, v in sd.items()}


def load_molformer_from_hf(
    model_cls: Type[keras.Model],
    hf_id: str = "ibm/MoLFormer-XL-both-10pct",
    deterministic_eval: bool = True,
    **kwargs: Any,
) -> keras.Model:
    """Downloads a Hugging Face MoLFormer checkpoint and loads it into Keras 3.

    Args:
        model_cls: Keras model class (`MolFormerModel`, `MolFormerForMaskedLM`,
            or `MolFormerForSequenceClassification`).
        hf_id: Hugging Face repository ID (default `"ibm/MoLFormer-XL-both-10pct"`).
        deterministic_eval: Whether to use stored orthogonal feature maps during
            inference (`training=False`). Defaults to True for deterministic parity.
        **kwargs: Optional `MolFormerConfig` overrides or model kwargs.

    Returns:
        Built Keras MolFormer model populated with pretrained weights.
    """
    from huggingface_hub import hf_hub_download

    cfg_path = hf_hub_download(hf_id, "config.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        hf_cfg_dict = json.load(f)

    cfg_fields = set(MolFormerConfig.__dataclass_fields__.keys())
    cfg_overrides = {k: kwargs.pop(k) for k in list(kwargs.keys()) if k in cfg_fields}
    cfg_overrides["deterministic_eval"] = deterministic_eval
    k_cfg = MolFormerConfig.from_hf(hf_cfg_dict, **cfg_overrides)

    keras_model = model_cls(config=k_cfg, **kwargs)
    dummy = {
        "input_ids": np.zeros((1, 4), dtype=np.int32),
        "attention_mask": np.ones((1, 4), dtype=np.int32),
    }
    keras_model(dummy, training=False)

    state_dict = _download_hf_state_dict(hf_id)
    convert_molformer_weights_from_hf(state_dict, keras_model)
    return keras_model
