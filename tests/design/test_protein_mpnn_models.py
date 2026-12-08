"""Unit tests for ProteinMPNN model, sampling, scoring, and serialization."""

import os
import tempfile

import keras
from keras import ops
import numpy as np
import pytest

from keras_bio.design.protein_mpnn import (
    ALPHABET,
    ProteinMPNNConfig,
    ProteinMPNNModel,
    decode_sequence,
    encode_sequence,
)
from keras_bio.structure.io import ProteinStructure, protein_to_pdb


@pytest.fixture
def tiny_config():
    return ProteinMPNNConfig.from_preset("protein_mpnn_tiny")


def _make_dummy_backbone(b: int = 2, n: int = 12, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_normal((b, n, 4, 3)).astype(np.float32) * 5.0


def test_alphabet_and_config():
    assert len(ALPHABET) == 21
    seq = "ACDEFGHIKLMNPQRSTVWYX"
    toks = encode_sequence(seq)
    assert decode_sequence(toks) == seq

    cfg = ProteinMPNNConfig.from_preset("v_48_020")
    assert cfg.k_neighbors == 48
    assert cfg.hidden_dim == 128
    assert ProteinMPNNConfig.from_dict(cfg.to_dict()) == cfg


def test_forward_and_unconditional_probs(tiny_config):
    model = ProteinMPNNModel(tiny_config)
    X = ops.convert_to_tensor(_make_dummy_backbone(2, 12))
    S = ops.convert_to_tensor(np.zeros((2, 12), dtype=np.int32))

    out = model(X, S=S, training=False)
    logits = ops.convert_to_numpy(out["logits"])
    log_probs = ops.convert_to_numpy(out["log_probs"])

    assert logits.shape == (2, 12, 21)
    assert log_probs.shape == (2, 12, 21)
    assert not np.isnan(log_probs).any()
    # Probabilities sum to 1
    np.testing.assert_allclose(np.sum(np.exp(log_probs), axis=-1), 1.0, atol=1e-5)

    uncond = ops.convert_to_numpy(model.unconditional_probs(X))
    assert uncond.shape == (2, 12, 21)
    np.testing.assert_allclose(np.sum(np.exp(uncond), axis=-1), 1.0, atol=1e-5)


def test_sampling_fixed_positions_and_omit_aas(tiny_config):
    model = ProteinMPNNModel(tiny_config)
    X = ops.convert_to_tensor(_make_dummy_backbone(2, 10, seed=3))
    S_true_np = np.array(
        [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]],
        dtype=np.int32,
    )
    # Fix positions 0, 1, 2
    chain_mask_np = np.ones((2, 10), dtype=np.float32)
    chain_mask_np[:, :3] = 0.0

    res = model.sample(
        X,
        S_true=ops.convert_to_tensor(S_true_np),
        chain_mask=ops.convert_to_tensor(chain_mask_np),
        temperature=0.1,
        omit_aas="XC",
        seed=7,
    )

    S_out = ops.convert_to_numpy(res["S"])
    assert S_out.shape == (2, 10)
    assert len(res["sequences"]) == 2
    # Fixed positions must match S_true exactly
    np.testing.assert_array_equal(S_out[:, :3], S_true_np[:, :3])
    # Omitted amino acids (X, C) must not appear in designed positions
    for seq in res["sequences"]:
        assert "X" not in seq[3:]
        assert "C" not in seq[3:]


def test_design_from_pdb_helper(tiny_config):
    n = 10
    rng = np.random.default_rng(11)
    atom_pos = np.zeros((n, 37, 3), dtype=np.float32)
    atom_mask = np.zeros((n, 37), dtype=np.float32)
    for idx in (0, 1, 2, 4):
        atom_pos[:, idx, :] = rng.uniform(-8.0, 8.0, size=(n, 3)).astype(np.float32)
        atom_mask[:, idx] = 1.0

    prot = ProteinStructure(
        aatype=np.arange(n, dtype=np.int32),
        atom_positions=atom_pos,
        atom_mask=atom_mask,
        residue_index=np.arange(1, n + 1, dtype=np.int32),
        b_factors=np.full((n, 37), 90.0, dtype=np.float32),
        chain_tag="A",
    )
    pdb_str = protein_to_pdb(prot)

    model = ProteinMPNNModel(tiny_config)
    res = model.design_from_pdb(
        pdb_str,
        num_samples=2,
        temperature=0.1,
        fixed_positions=[0, 1],
        seed=42,
    )
    assert len(res["sequences"]) == 2
    assert len(res["recovery"]) == 2
    for seq in res["sequences"]:
        assert len(seq) == n
        assert seq[:2] == res["native_sequence"][:2]


def test_save_load_roundtrip(tiny_config):
    model = ProteinMPNNModel(tiny_config)
    X = ops.convert_to_tensor(_make_dummy_backbone(1, 8, seed=5))
    S = ops.convert_to_tensor(np.arange(8, dtype=np.int32)[None, :])

    lp_before = ops.convert_to_numpy(model(X, S=S, training=False)["log_probs"])

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "protein_mpnn_tiny.keras")
        model.save(path)
        loaded = keras.models.load_model(path)
        lp_after = ops.convert_to_numpy(loaded(X, S=S, training=False)["log_probs"])
        np.testing.assert_allclose(lp_before, lp_after, atol=1e-5)
