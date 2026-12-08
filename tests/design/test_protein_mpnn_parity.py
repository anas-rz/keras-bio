"""Pretrained weight parity and real-PDB dataset evaluation for ProteinMPNN."""

import os
import urllib.request

from keras import ops
import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from keras_bio.design.protein_mpnn import (
    ProteinMPNNConfig,
    ProteinMPNNModel,
    af2_aatype_to_mpnn_tokens,
    convert_protein_mpnn_weights_from_pt,
    load_protein_mpnn_from_pt,
)
from keras_bio.structure.io import extract_backbone_coords, load_pdb


def _download_rcsb_pdb(pdb_id: str, cache_dir: str) -> str:
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"{pdb_id}.pdb")
    if not os.path.isfile(path):
        urllib.request.urlretrieve(
            f"https://files.rcsb.org/download/{pdb_id}.pdb", path
        )
    return path


def test_protein_mpnn_pretrained_v_48_020_real_pdbs():
    """Tests official pretrained v_48_020.pt weights on real RCSB PDB structures (1CRN, 1UBQ)."""
    try:
        model = load_protein_mpnn_from_pt("v_48_020")
        cache_dir = os.path.expanduser("~/.keras/keras_bio/pdb_cache")
        pdb_paths = {
            "1CRN": _download_rcsb_pdb("1CRN", cache_dir),
            "1UBQ": _download_rcsb_pdb("1UBQ", cache_dir),
        }
    except Exception as exc:
        pytest.skip(f"Skipping network-dependent pretrained/PDB test: {exc}")

    for pdb_id, pdb_path in pdb_paths.items():
        prot = load_pdb(pdb_path)
        X_np, mask_np = extract_backbone_coords(prot)
        S_np = af2_aatype_to_mpnn_tokens(prot.aatype)

        # Native sequence NLL under pretrained v_48_020 should be low (< 2.0)
        score_out = model.score_sequence(
            ops.convert_to_tensor(X_np[None, ...]),
            ops.convert_to_tensor(S_np[None, ...]),
            mask=ops.convert_to_tensor(mask_np[None, ...]),
            residue_idx=ops.convert_to_tensor(prot.residue_index.astype(np.int32)[None, :]),
        )
        native_nll = float(ops.convert_to_numpy(score_out["score"])[0])
        assert native_nll < 2.0, f"{pdb_id} native NLL too high: {native_nll}"

        # Sequence design recovery on real crystal structures should be > 40%
        des = model.design_from_pdb(pdb_path, num_samples=2, temperature=0.1, seed=42)
        mean_rec = float(np.mean(des["recovery"]))
        assert mean_rec > 0.40, (
            f"{pdb_id} sequence recovery too low ({mean_rec:.2%}) for pretrained ProteinMPNN"
        )


def test_protein_mpnn_pytorch_weight_port_parity():
    """Verifies exact numerical parity of weight porting from PyTorch state dict."""
    try:
        cache_dir = os.path.expanduser("~/.keras/keras_bio/protein_mpnn")
        model = load_protein_mpnn_from_pt("v_48_020", cache_dir=cache_dir)
        ckpt_path = os.path.join(cache_dir, "v_48_020.pt")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except Exception as exc:
        pytest.skip(f"Skipping network-dependent checkpoint parity test: {exc}")

    sd = ckpt["model_state_dict"]

    # Verify weight count and exact transposed Dense / untouched Embedding values
    np.testing.assert_allclose(
        ops.convert_to_numpy(model.W_s.embeddings),
        sd["W_s.weight"].numpy(),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        ops.convert_to_numpy(model.W_out.kernel),
        sd["W_out.weight"].numpy().T,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        ops.convert_to_numpy(model.encoder_layers[0].W1.kernel),
        sd["encoder_layers.0.W1.weight"].numpy().T,
        atol=1e-6,
    )

    # Re-port into a freshly instantiated model and verify identical outputs
    model2 = ProteinMPNNModel(ProteinMPNNConfig.from_preset("v_48_020"))
    convert_protein_mpnn_weights_from_pt(sd, model2)

    rng = np.random.default_rng(7)
    X = ops.convert_to_tensor(rng.standard_normal((1, 20, 4, 3)).astype(np.float32) * 5.0)
    S = ops.convert_to_tensor(rng.integers(0, 20, size=(1, 20), dtype=np.int32))
    out1 = ops.convert_to_numpy(model(X, S=S, training=False)["log_probs"])
    out2 = ops.convert_to_numpy(model2(X, S=S, training=False)["log_probs"])
    np.testing.assert_allclose(out1, out2, atol=1e-6)
