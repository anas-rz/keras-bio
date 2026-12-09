"""Utilities for converting Hugging Face PyTorch ChemBERTa weights to Keras 3.

Supports official ChemBERTa-2 checkpoints (`DeepChem/ChemBERTa-5M-MLM`,
`DeepChem/ChemBERTa-10M-MLM`, `DeepChem/ChemBERTa-77M-MLM`, and their `MTR`
multi-task regression counterparts) as well as ChemBERTa-1 checkpoints
(`seyonec/ChemBERTa-zinc-base-v1`).
"""

import json
import re
from typing import Any, Dict, Type

import keras
import numpy as np

from keras_bio.molecules.chemberta.config import ChemBERTaConfig


def _to_numpy(val: Any) -> np.ndarray:
    if hasattr(val, "detach"):
        return val.detach().cpu().numpy()
    return np.asarray(val)


def convert_chemberta_weights_from_hf(
    hf_state_dict: Dict[str, Any],
    keras_model: keras.Model,
) -> keras.Model:
    """Copies weights from a Hugging Face ChemBERTa state dict into a Keras model.

    Handles both `roberta.`-prefixed and unprefixed backbone keys, transposes
    PyTorch 2D Linear weights `(out_features, in_features)` to Keras
    `(in_features, out_features)`, and maps MLM (`lm_head.*`), sequence
    classification (`classifier.*`), and DeepChem MTR (`regression.*`,
    `norm_mean`, `norm_std`) heads.

    Args:
        hf_state_dict: Mapping of PyTorch/safetensors weight names to arrays/tensors.
        keras_model: Instantiated and built Keras ChemBERTa model.

    Returns:
        The Keras model with transferred weights.
    """
    state_dict: Dict[str, np.ndarray] = {}
    for k, v in hf_state_dict.items():
        arr = _to_numpy(v)
        state_dict[k] = arr
        if k.startswith("roberta."):
            state_dict[k[len("roberta.") :]] = arr
        else:
            state_dict[f"roberta.{k}"] = arr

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

        # 3. Masked LM Head (RobertaLMHead)
        elif "lm_head/dense/kernel" in path:
            w = state_dict.get("lm_head.dense.weight")
            if w is not None:
                val = w.T
        elif "lm_head/dense/bias" in path:
            val = state_dict.get("lm_head.dense.bias")
        elif "lm_head/layer_norm/gamma" in path:
            val = state_dict.get("lm_head.layer_norm.weight")
        elif "lm_head/layer_norm/beta" in path:
            val = state_dict.get("lm_head.layer_norm.bias")
        elif "lm_head/decoder/kernel" in path:
            w = state_dict.get("lm_head.decoder.weight")
            if w is not None:
                val = w.T
        elif "lm_head/bias" in path:
            val = state_dict.get("lm_head.bias")
            if val is None:
                val = state_dict.get("lm_head.decoder.bias")

        # 4. Sequence Classification Head (RobertaClassificationHead)
        elif "classifier/dense/kernel" in path:
            w = state_dict.get("classifier.dense.weight")
            if w is not None:
                val = w.T
        elif "classifier/dense/bias" in path:
            val = state_dict.get("classifier.dense.bias")
        elif "classifier/out_proj/kernel" in path:
            w = state_dict.get("classifier.out_proj.weight")
            if w is not None:
                val = w.T
        elif "classifier/out_proj/bias" in path:
            val = state_dict.get("classifier.out_proj.bias")

        # 5. DeepChem Multi-Task Regression Head (RobertaForRegression)
        elif "regression/dense/kernel" in path:
            w = state_dict.get("regression.dense.weight")
            if w is not None:
                val = w.T
        elif "regression/dense/bias" in path:
            val = state_dict.get("regression.dense.bias")
        elif "regression/out_proj/kernel" in path:
            w = state_dict.get("regression.out_proj.weight")
            if w is not None:
                val = w.T
        elif "regression/out_proj/bias" in path:
            val = state_dict.get("regression.out_proj.bias")
        elif "regression/norm_mean" in path:
            val = state_dict.get("norm_mean")
        elif "regression/norm_std" in path:
            val = state_dict.get("norm_std")

        # 6. Transformer Encoder Layers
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


def _download_hf_state_dict(hf_id: str) -> Dict[str, np.ndarray]:
    """Downloads a ChemBERTa checkpoint from HF Hub without needing `transformers`."""
    from huggingface_hub import hf_hub_download

    # Prefer safetensors (pure numpy, no torch needed)
    try:
        st_path = hf_hub_download(hf_id, "model.safetensors")
        from safetensors.numpy import load_file

        return load_file(st_path)
    except Exception:
        pass

    # Fallback to PyTorch .bin checkpoint
    import torch

    bin_path = hf_hub_download(hf_id, "pytorch_model.bin")
    sd = torch.load(bin_path, map_location="cpu", weights_only=True)
    return {k: _to_numpy(v) for k, v in sd.items()}


def load_chemberta_from_hf(
    model_cls: Type[keras.Model],
    hf_id: str = "DeepChem/ChemBERTa-77M-MLM",
    **kwargs: Any,
) -> keras.Model:
    """Downloads a Hugging Face ChemBERTa checkpoint and loads it into a Keras 3 model.

    Args:
        model_cls: Keras model class (`ChemBERTaModel`, `ChemBERTaForMaskedLM`,
            `ChemBERTaForSequenceClassification`, or `ChemBERTaForMultiTaskRegression`).
        hf_id: Hugging Face repository ID (e.g. `"DeepChem/ChemBERTa-77M-MLM"`,
            `"DeepChem/ChemBERTa-77M-MTR"`, `"seyonec/ChemBERTa-zinc-base-v1"`).
        **kwargs: Optional config overrides (`num_labels`, `classifier_dropout`, ...)
            or model kwargs (`add_pooling_layer`, `name`, ...).

    Returns:
        Built Keras ChemBERTa model populated with pretrained weights.
    """
    from huggingface_hub import hf_hub_download

    cfg_path = hf_hub_download(hf_id, "config.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        hf_cfg_dict = json.load(f)

    cfg_fields = set(ChemBERTaConfig.__dataclass_fields__.keys())
    cfg_overrides = {k: kwargs.pop(k) for k in list(kwargs.keys()) if k in cfg_fields}
    k_cfg = ChemBERTaConfig.from_hf(hf_cfg_dict, **cfg_overrides)

    keras_model = model_cls(config=k_cfg, **kwargs)
    # Materialize weights with a minimal dummy pass
    dummy = {
        "input_ids": np.zeros((1, 4), dtype=np.int32),
        "attention_mask": np.ones((1, 4), dtype=np.int32),
    }
    keras_model(dummy, training=False)

    state_dict = _download_hf_state_dict(hf_id)
    convert_chemberta_weights_from_hf(state_dict, keras_model)
    return keras_model
