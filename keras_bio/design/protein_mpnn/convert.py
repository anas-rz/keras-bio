"""Weight conversion utilities for porting official PyTorch ProteinMPNN checkpoints to Keras 3."""

import os
from typing import Any, Dict, Optional
import urllib.request

from keras import ops
import numpy as np

from keras_bio.design.protein_mpnn.config import PROTEIN_MPNN_PRESETS, ProteinMPNNConfig
from keras_bio.design.protein_mpnn.modeling import ProteinMPNNModel

_OFFICIAL_WEIGHT_URLS: Dict[str, str] = {
    "v_48_002": "https://github.com/dauparas/ProteinMPNN/raw/main/vanilla_model_weights/v_48_002.pt",
    "v_48_010": "https://github.com/dauparas/ProteinMPNN/raw/main/vanilla_model_weights/v_48_010.pt",
    "v_48_020": "https://github.com/dauparas/ProteinMPNN/raw/main/vanilla_model_weights/v_48_020.pt",
    "v_48_030": "https://github.com/dauparas/ProteinMPNN/raw/main/vanilla_model_weights/v_48_030.pt",
    "s_48_002": "https://github.com/dauparas/ProteinMPNN/raw/main/soluble_model_weights/s_48_002.pt",
    "s_48_010": "https://github.com/dauparas/ProteinMPNN/raw/main/soluble_model_weights/s_48_010.pt",
    "s_48_020": "https://github.com/dauparas/ProteinMPNN/raw/main/soluble_model_weights/s_48_020.pt",
    "s_48_030": "https://github.com/dauparas/ProteinMPNN/raw/main/soluble_model_weights/s_48_030.pt",
}


def _to_numpy(val: Any) -> np.ndarray:
    if hasattr(val, "detach"):
        return val.detach().cpu().numpy()
    return np.asarray(val)


def _assign_dense(dense_layer, state_dict: Dict[str, np.ndarray], prefix: str) -> None:
    dense_layer.kernel.assign(state_dict[f"{prefix}.weight"].T)
    if dense_layer.use_bias and f"{prefix}.bias" in state_dict:
        dense_layer.bias.assign(state_dict[f"{prefix}.bias"])


def _assign_layernorm(ln_layer, state_dict: Dict[str, np.ndarray], prefix: str) -> None:
    ln_layer.gamma.assign(state_dict[f"{prefix}.weight"])
    ln_layer.beta.assign(state_dict[f"{prefix}.bias"])


def convert_protein_mpnn_weights_from_pt(
    pt_state_dict: Dict[str, Any],
    keras_model: ProteinMPNNModel,
) -> ProteinMPNNModel:
    """Copies weights from an official PyTorch ProteinMPNN state dict into a Keras `ProteinMPNNModel`.

    Args:
        pt_state_dict: PyTorch `model_state_dict` (or full checkpoint dict containing
            `"model_state_dict"`).
        keras_model: Instantiated `ProteinMPNNModel`. Built automatically if needed.

    Returns:
        The Keras model with loaded weights.
    """
    if "model_state_dict" in pt_state_dict:
        pt_state_dict = pt_state_dict["model_state_dict"]

    sd = {k: _to_numpy(v).astype(np.float32) for k, v in pt_state_dict.items()}

    # Ensure model weights are built
    if not keras_model.built or not keras_model.weights:
        dummy_len = max(4, min(keras_model.config.k_neighbors, 8))
        _ = keras_model(
            ops.zeros((1, dummy_len, 4, 3), dtype="float32"),
            S=ops.zeros((1, dummy_len), dtype="int32"),
            training=False,
        )

    # 1. Features
    _assign_dense(keras_model.features.embeddings.linear, sd, "features.embeddings.linear")
    _assign_dense(keras_model.features.edge_embedding, sd, "features.edge_embedding")
    _assign_layernorm(keras_model.features.norm_edges, sd, "features.norm_edges")

    # 2. Input / Output projections & sequence embedding
    _assign_dense(keras_model.W_e, sd, "W_e")
    keras_model.W_s.embeddings.assign(sd["W_s.weight"])
    _assign_dense(keras_model.W_out, sd, "W_out")

    # 3. Encoder layers
    for i, layer in enumerate(keras_model.encoder_layers):
        p = f"encoder_layers.{i}"
        _assign_layernorm(layer.norm1, sd, f"{p}.norm1")
        _assign_layernorm(layer.norm2, sd, f"{p}.norm2")
        _assign_layernorm(layer.norm3, sd, f"{p}.norm3")
        for w_name in ("W1", "W2", "W3", "W11", "W12", "W13"):
            _assign_dense(getattr(layer, w_name), sd, f"{p}.{w_name}")
        _assign_dense(layer.dense.W_in, sd, f"{p}.dense.W_in")
        _assign_dense(layer.dense.W_out, sd, f"{p}.dense.W_out")

    # 4. Decoder layers
    for i, layer in enumerate(keras_model.decoder_layers):
        p = f"decoder_layers.{i}"
        _assign_layernorm(layer.norm1, sd, f"{p}.norm1")
        _assign_layernorm(layer.norm2, sd, f"{p}.norm2")
        for w_name in ("W1", "W2", "W3"):
            _assign_dense(getattr(layer, w_name), sd, f"{p}.{w_name}")
        _assign_dense(layer.dense.W_in, sd, f"{p}.dense.W_in")
        _assign_dense(layer.dense.W_out, sd, f"{p}.dense.W_out")

    return keras_model


def load_protein_mpnn_from_pt(
    checkpoint_path_or_preset: str = "v_48_020",
    cache_dir: Optional[str] = None,
) -> ProteinMPNNModel:
    """Loads a pretrained ProteinMPNN model from a local `.pt` file or official preset name.

    Requires `torch` only to deserialize the `.pt` checkpoint file; the returned
    model runs purely on the active Keras 3 backend (`tensorflow`, `torch`, or `jax`).

    Args:
        checkpoint_path_or_preset: Path to a local `.pt` checkpoint, or an official
            preset name such as `"v_48_020"`, `"v_48_002"`, `"s_48_020"`.
        cache_dir: Optional directory for caching downloaded weights (defaults to
            `~/.keras/keras_bio/protein_mpnn`).

    Returns:
        `ProteinMPNNModel` with pretrained weights loaded.
    """
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "Loading PyTorch `.pt` ProteinMPNN checkpoints requires `torch`. "
            "Install it with `pip install torch`."
        ) from exc

    if os.path.isfile(checkpoint_path_or_preset):
        ckpt_path = checkpoint_path_or_preset
        preset_cfg = None
    elif checkpoint_path_or_preset in _OFFICIAL_WEIGHT_URLS:
        if cache_dir is None:
            cache_dir = os.path.expanduser("~/.keras/keras_bio/protein_mpnn")
        os.makedirs(cache_dir, exist_ok=True)
        ckpt_path = os.path.join(cache_dir, f"{checkpoint_path_or_preset}.pt")
        if not os.path.isfile(ckpt_path):
            urllib.request.urlretrieve(
                _OFFICIAL_WEIGHT_URLS[checkpoint_path_or_preset], ckpt_path
            )
        preset_cfg = ProteinMPNNConfig.from_preset(checkpoint_path_or_preset)
    else:
        raise ValueError(
            f"'{checkpoint_path_or_preset}' is neither an existing file nor a known "
            f"official preset ({list(_OFFICIAL_WEIGHT_URLS.keys())})."
        )

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt

    if preset_cfg is None:
        num_edges = int(ckpt.get("num_edges", 48))
        hidden_dim = int(sd["W_e.weight"].shape[0])
        edge_features = int(sd["W_e.weight"].shape[1])
        num_pos_emb = int(sd["features.embeddings.linear.weight"].shape[0])
        edge_in = int(sd["features.edge_embedding.weight"].shape[1])
        num_rbf = (edge_in - num_pos_emb) // 25
        num_enc = sum(1 for k in sd if k.startswith("encoder_layers.") and k.endswith(".norm1.weight"))
        num_dec = sum(1 for k in sd if k.startswith("decoder_layers.") and k.endswith(".norm1.weight"))
        preset_cfg = ProteinMPNNConfig(
            hidden_dim=hidden_dim,
            node_features=hidden_dim,
            edge_features=edge_features,
            k_neighbors=num_edges,
            num_positional_embeddings=num_pos_emb,
            num_rbf=num_rbf,
            num_encoder_layers=num_enc,
            num_decoder_layers=num_dec,
            augment_eps=0.0,
        )

    model = ProteinMPNNModel(preset_cfg)
    return convert_protein_mpnn_weights_from_pt(sd, model)


__all__ = [
    "convert_protein_mpnn_weights_from_pt",
    "load_protein_mpnn_from_pt",
]
