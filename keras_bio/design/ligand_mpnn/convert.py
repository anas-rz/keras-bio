"""PyTorch checkpoint converter for official `dauparas/LigandMPNN` models.

Supports transferring any `ligandmpnn_v_32_*_25.pt` PyTorch state dict into
`LigandMPNNModel` with exact float32 numerical parity across TensorFlow,
PyTorch, and JAX.
"""

import os
from pathlib import Path
import re
from typing import Any, Dict
import urllib.request

import numpy as np

from keras_bio.design.ligand_mpnn.config import (
    LIGAND_MPNN_PRESETS,
    LigandMPNNConfig,
)
from keras_bio.design.ligand_mpnn.modeling import LigandMPNNModel


def _to_numpy(val: Any) -> np.ndarray:
    if hasattr(val, "detach"):
        return val.detach().cpu().numpy()
    return np.asarray(val)


def convert_ligand_mpnn_weights_from_pt(
    pt_state_dict: Dict[str, Any],
    keras_model: LigandMPNNModel,
) -> LigandMPNNModel:
    """Transfers weights from an official `dauparas/LigandMPNN` PyTorch state dict into Keras 3."""
    sd = {k: _to_numpy(v) for k, v in pt_state_dict.items()}

    for kw in keras_model.weights:
        path = kw.path
        val = None

        # 1. ProteinFeaturesLigand weights
        if "features/embeddings/linear/kernel" in path:
            val = sd["features.embeddings.linear.weight"].T
        elif "features/embeddings/linear/bias" in path:
            val = sd["features.embeddings.linear.bias"]
        elif "features/edge_embedding/kernel" in path:
            val = sd["features.edge_embedding.weight"].T
        elif "features/norm_edges/gamma" in path:
            val = sd["features.norm_edges.weight"]
        elif "features/norm_edges/beta" in path:
            val = sd["features.norm_edges.bias"]
        elif "features/node_project_down/kernel" in path:
            val = sd["features.node_project_down.weight"].T
        elif "features/node_project_down/bias" in path:
            val = sd["features.node_project_down.bias"]
        elif "features/norm_nodes/gamma" in path:
            val = sd["features.norm_nodes.weight"]
        elif "features/norm_nodes/beta" in path:
            val = sd["features.norm_nodes.bias"]
        elif "features/type_linear/kernel" in path:
            val = sd["features.type_linear.weight"].T
        elif "features/type_linear/bias" in path:
            val = sd["features.type_linear.bias"]
        elif "features/y_nodes/kernel" in path:
            val = sd["features.y_nodes.weight"].T
        elif "features/y_edges/kernel" in path:
            val = sd["features.y_edges.weight"].T
        elif "features/norm_y_edges/gamma" in path:
            val = sd["features.norm_y_edges.weight"]
        elif "features/norm_y_edges/beta" in path:
            val = sd["features.norm_y_edges.bias"]
        elif "features/norm_y_nodes/gamma" in path:
            val = sd["features.norm_y_nodes.weight"]
        elif "features/norm_y_nodes/beta" in path:
            val = sd["features.norm_y_nodes.bias"]

        # 2. Stacked layers: y_context_encoder_layer_*, context_encoder_layer_*, encoder_layer_*, decoder_layer_*
        elif re.search(
            r"(y_context_encoder_layer|context_encoder_layer|encoder_layer|decoder_layer)_(\d+)/(.+)",
            path,
        ):
            m = re.search(
                r"(y_context_encoder_layer|context_encoder_layer|encoder_layer|decoder_layer)_(\d+)/(.+)",
                path,
            )
            group_name, idx, sub = m.groups()
            pt_prefix = f"{group_name}s.{idx}"
            if sub == "dense/W_in/kernel":
                val = sd[f"{pt_prefix}.dense.W_in.weight"].T
            elif sub == "dense/W_in/bias":
                val = sd[f"{pt_prefix}.dense.W_in.bias"]
            elif sub == "dense/W_out/kernel":
                val = sd[f"{pt_prefix}.dense.W_out.weight"].T
            elif sub == "dense/W_out/bias":
                val = sd[f"{pt_prefix}.dense.W_out.bias"]
            elif sub.endswith("/kernel"):
                wname = sub.split("/")[0]
                val = sd[f"{pt_prefix}.{wname}.weight"].T
            elif sub.endswith("/bias"):
                wname = sub.split("/")[0]
                val = sd[f"{pt_prefix}.{wname}.bias"]
            elif sub.endswith("/gamma"):
                wname = sub.split("/")[0]
                val = sd[f"{pt_prefix}.{wname}.weight"]
            elif sub.endswith("/beta"):
                wname = sub.split("/")[0]
                val = sd[f"{pt_prefix}.{wname}.bias"]

        # 3. Top-level projections
        elif "/W_e/kernel" in path:
            val = sd["W_e.weight"].T
        elif "/W_e/bias" in path:
            val = sd["W_e.bias"]
        elif "/W_s/embeddings" in path:
            val = sd["W_s.weight"]
        elif "/W_v/kernel" in path:
            val = sd["W_v.weight"].T
        elif "/W_v/bias" in path:
            val = sd["W_v.bias"]
        elif "/W_c/kernel" in path:
            val = sd["W_c.weight"].T
        elif "/W_c/bias" in path:
            val = sd["W_c.bias"]
        elif "/W_nodes_y/kernel" in path:
            val = sd["W_nodes_y.weight"].T
        elif "/W_nodes_y/bias" in path:
            val = sd["W_nodes_y.bias"]
        elif "/W_edges_y/kernel" in path:
            val = sd["W_edges_y.weight"].T
        elif "/W_edges_y/bias" in path:
            val = sd["W_edges_y.bias"]
        elif "/V_C/kernel" in path:
            val = sd["V_C.weight"].T
        elif "/V_C_norm/gamma" in path:
            val = sd["V_C_norm.weight"]
        elif "/V_C_norm/beta" in path:
            val = sd["V_C_norm.bias"]
        elif "/W_out/kernel" in path:
            val = sd["W_out.weight"].T
        elif "/W_out/bias" in path:
            val = sd["W_out.bias"]

        if val is None:
            raise KeyError(f"Unmapped LigandMPNN Keras weight: '{path}'")
        if tuple(val.shape) != tuple(kw.shape):
            raise ValueError(
                f"Shape mismatch for weight '{path}': "
                f"expected {tuple(kw.shape)}, got {tuple(val.shape)}."
            )
        kw.assign(val.astype(np.float32))

    return keras_model


def load_ligand_mpnn_from_pt(
    path_or_preset: str = "ligandmpnn_v_32_010_25",
    **kwargs: Any,
) -> LigandMPNNModel:
    """Loads an official `dauparas/LigandMPNN` `.pt` checkpoint into `LigandMPNNModel`.

    Accepts either a local `.pt` file path or a preset name (e.g.
    `"ligandmpnn_v_32_010_25"`), caching downloaded checkpoints in
    `~/.keras/keras_bio/ligandmpnn_cache/`.
    """
    import torch

    key = path_or_preset.lower().replace("-", "_")
    if os.path.isfile(path_or_preset):
        pt_path = path_or_preset
    elif key in LIGAND_MPNN_PRESETS:
        cache_dir = Path.home() / ".keras" / "keras_bio" / "ligandmpnn_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        pt_path = str(cache_dir / f"{key}.pt")
        if not os.path.isfile(pt_path):
            urllib.request.urlretrieve(LIGAND_MPNN_PRESETS[key]["url"], pt_path)
    else:
        raise FileNotFoundError(
            f"Checkpoint not found and unknown preset: {path_or_preset!r}"
        )

    ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
    sd = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt

    k_neighbors = int(ckpt.get("num_edges", 32))
    atom_context_num = int(ckpt.get("atom_context_num", 25))
    cfg = LigandMPNNConfig(
        k_neighbors=k_neighbors,
        atom_context_num=atom_context_num,
        **kwargs,
    )
    model = LigandMPNNModel(cfg)

    # Materialize weights with a minimal dummy forward pass
    L_dummy = max(4, min(8, k_neighbors))
    M = cfg.atom_context_num
    dummy = {
        "X": np.zeros((1, L_dummy, 4, 3), dtype=np.float32),
        "S": np.zeros((1, L_dummy), dtype=np.int32),
        "mask": np.ones((1, L_dummy), dtype=np.float32),
        "chain_M": np.ones((1, L_dummy), dtype=np.float32),
        "residue_idx": np.arange(L_dummy, dtype=np.int32)[None, :],
        "chain_encoding_all": np.ones((1, L_dummy), dtype=np.int32),
        "Y": np.zeros((1, L_dummy, M, 3), dtype=np.float32),
        "Y_t": np.zeros((1, L_dummy, M), dtype=np.int32),
        "Y_m": np.zeros((1, L_dummy, M), dtype=np.float32),
    }
    model(dummy, training=False)
    convert_ligand_mpnn_weights_from_pt(sd, model)
    return model
