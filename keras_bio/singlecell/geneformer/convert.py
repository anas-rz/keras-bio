"""Utilities for converting official Hugging Face Geneformer weights to Keras 3.

Supports loading `ctheodoris/Geneformer` checkpoints (`Geneformer-V1-10M`,
`Geneformer-V2-104M`, `Geneformer-V2-104M_CLcancer`, `Geneformer-V2-316M`)
directly from `model.safetensors` without requiring PyTorch at load time.
"""

import json
import re
from typing import Any, Dict, Optional, Type

import keras
import numpy as np

from keras_bio.singlecell.geneformer.config import GeneformerConfig


def _to_numpy(val: Any) -> np.ndarray:
    if hasattr(val, "detach"):
        return val.detach().cpu().numpy()
    return np.asarray(val)


def convert_geneformer_weights_from_hf(
    hf_state_dict: Dict[str, Any],
    keras_model: keras.Model,
) -> keras.Model:
    """Copies weights from a Hugging Face BERT/Geneformer state dict into a Keras model."""
    state_dict: Dict[str, np.ndarray] = {}
    for k, v in hf_state_dict.items():
        arr = _to_numpy(v)
        state_dict[k] = arr
        if k.startswith("bert."):
            state_dict[k[len("bert.") :]] = arr
        else:
            state_dict[f"bert.{k}"] = arr

    for kw in keras_model.weights:
        path = kw.path
        val = None

        # 1. Embeddings
        if "word_embeddings/embeddings" in path:
            val = state_dict.get("embeddings.word_embeddings.weight")
        elif "position_embeddings/embeddings" in path:
            val = state_dict.get("embeddings.position_embeddings.weight")
        elif "token_type_embeddings/embeddings" in path:
            val = state_dict.get("embeddings.token_type_embeddings.weight")
        elif "embeddings/LayerNorm/gamma" in path:
            val = state_dict.get("embeddings.LayerNorm.weight")
        elif "embeddings/LayerNorm/beta" in path:
            val = state_dict.get("embeddings.LayerNorm.bias")

        # 2. Pooler
        elif "pooler/dense/kernel" in path:
            w = state_dict.get("pooler.dense.weight")
            if w is not None:
                val = w.T
        elif "pooler/dense/bias" in path:
            val = state_dict.get("pooler.dense.bias")

        # 3. Masked LM Head (`cls.predictions.*`)
        elif "lm_head/transform_dense/kernel" in path:
            w = state_dict.get("cls.predictions.transform.dense.weight")
            if w is not None:
                val = w.T
        elif "lm_head/transform_dense/bias" in path:
            val = state_dict.get("cls.predictions.transform.dense.bias")
        elif "lm_head/transform_LayerNorm/gamma" in path:
            val = state_dict.get("cls.predictions.transform.LayerNorm.weight")
        elif "lm_head/transform_LayerNorm/beta" in path:
            val = state_dict.get("cls.predictions.transform.LayerNorm.bias")
        elif "lm_head/decoder/kernel" in path:
            w = state_dict.get("cls.predictions.decoder.weight")
            if w is not None:
                val = w.T
        elif "lm_head/bias" in path:
            val = state_dict.get("cls.predictions.bias")
            if val is None:
                val = state_dict.get("cls.predictions.decoder.bias")

        # 4. Sequence / Token Classification Heads
        elif "classifier/kernel" in path:
            w = state_dict.get("classifier.weight")
            if w is not None:
                val = w.T
        elif "classifier/bias" in path:
            val = state_dict.get("classifier.bias")

        # 5. Encoder Layers
        else:
            match = re.search(r"layer_(\d+)/", path)
            if match:
                idx = match.group(1)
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

        if val is not None:
            if tuple(val.shape) != tuple(kw.shape):
                raise ValueError(
                    f"Shape mismatch for weight '{path}': "
                    f"expected {tuple(kw.shape)}, got {tuple(val.shape)}."
                )
            kw.assign(val.astype(np.float32))

    return keras_model


def _download_hf_state_dict(
    hf_id: str, subfolder: Optional[str] = None
) -> Dict[str, np.ndarray]:
    from huggingface_hub import hf_hub_download

    prefix = f"{subfolder}/" if subfolder else ""
    try:
        st_path = hf_hub_download(hf_id, f"{prefix}model.safetensors")
        from safetensors.numpy import load_file

        return load_file(st_path)
    except Exception:
        pass

    import torch

    bin_path = hf_hub_download(hf_id, f"{prefix}pytorch_model.bin")
    sd = torch.load(bin_path, map_location="cpu", weights_only=True)
    return {k: _to_numpy(v) for k, v in sd.items()}


def load_geneformer_from_hf(
    model_cls: Type[keras.Model],
    hf_id: str = "ctheodoris/Geneformer",
    subfolder: Optional[str] = "Geneformer-V1-10M",
    **kwargs: Any,
) -> keras.Model:
    """Downloads an official Geneformer checkpoint from HF Hub into a Keras 3 model.

    Args:
        model_cls: Keras model class (`GeneformerModel`, `GeneformerForMaskedLM`,
            `GeneformerForSequenceClassification`, or `GeneformerForTokenClassification`).
        hf_id: Hugging Face repository ID (default `"ctheodoris/Geneformer"`).
        subfolder: Checkpoint subfolder (e.g. `"Geneformer-V1-10M"`, `"Geneformer-V2-104M"`,
            `"Geneformer-V2-316M"`, or `None` for top-level repository).
        **kwargs: Optional `GeneformerConfig` overrides or model kwargs.

    Returns:
        Built Keras Geneformer model populated with pretrained weights.
    """
    from huggingface_hub import hf_hub_download

    prefix = f"{subfolder}/" if subfolder else ""
    cfg_path = hf_hub_download(hf_id, f"{prefix}config.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        hf_cfg_dict = json.load(f)

    cfg_fields = set(GeneformerConfig.__dataclass_fields__.keys())
    cfg_overrides = {k: kwargs.pop(k) for k in list(kwargs.keys()) if k in cfg_fields}
    k_cfg = GeneformerConfig.from_hf(hf_cfg_dict, **cfg_overrides)

    keras_model = model_cls(config=k_cfg, **kwargs)
    dummy = {
        "input_ids": np.zeros((1, 4), dtype=np.int32),
        "attention_mask": np.ones((1, 4), dtype=np.int32),
    }
    keras_model(dummy, training=False)

    state_dict = _download_hf_state_dict(hf_id, subfolder=subfolder)
    convert_geneformer_weights_from_hf(state_dict, keras_model)
    return keras_model
