"""Unit, serialization, PyTorch parity, and real-mmCIF tests for LigandMPNN."""

import os
import urllib.request

import keras
from keras import ops
import numpy as np
import pytest

from keras_bio.design.ligand_mpnn import (
    LIGAND_MPNN_PRESETS,
    DecLayerJ,
    LigandMPNNConfig,
    LigandMPNNModel,
    ProteinFeaturesLigand,
    convert_ligand_mpnn_weights_from_pt,
    load_ligand_mpnn_from_pt,
    select_ligand_context_for_backbone,
)
from keras_bio.design.protein_mpnn import encode_sequence
from keras_bio.structure.io import (
    LigandContext,
    ProteinStructure,
    extract_backbone_coords,
    parse_structure_with_ligands,
    protein_to_mmcif,
    protein_to_pdb,
    protein_to_sequence,
    save_mmcif,
)


def _make_tiny_config() -> LigandMPNNConfig:
    return LigandMPNNConfig(
        hidden_dim=32,
        node_features=32,
        edge_features=32,
        num_encoder_layers=2,
        num_decoder_layers=2,
        num_context_layers=2,
        k_neighbors=6,
        atom_context_num=5,
        dropout=0.0,
    )


def _make_synthetic_batch(B: int = 2, L: int = 12, M: int = 5, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((B, L, 4, 3)).astype(np.float32) * 4.0
    S = rng.integers(0, 20, size=(B, L), dtype=np.int32)
    mask = np.ones((B, L), dtype=np.float32)
    mask[0, -2:] = 0.0
    chain_M = np.ones((B, L), dtype=np.float32)
    chain_M[:, :2] = 0.0
    residue_idx = np.tile(np.arange(L, dtype=np.int32)[None, :], (B, 1))
    chain_encoding = np.ones((B, L), dtype=np.int32)
    Y = rng.standard_normal((B, L, M, 3)).astype(np.float32) * 3.0
    Y_t = rng.choice([6, 7, 8, 15, 30], size=(B, L, M)).astype(np.int32)
    Y_m = np.ones((B, L, M), dtype=np.float32)
    Y_m[:, :, -1] = 0.0
    randn = rng.standard_normal((B, L)).astype(np.float32)
    return {
        "X": X,
        "S": S,
        "mask": mask,
        "chain_M": chain_M,
        "residue_idx": residue_idx,
        "chain_encoding_all": chain_encoding,
        "Y": Y,
        "Y_t": Y_t,
        "Y_m": Y_m,
        "randn": randn,
    }


def _make_synthetic_enzyme_cif(tmp_path) -> str:
    length = 14
    aatype = np.arange(length, dtype=np.int32) % 20
    pos = np.zeros((length, 37, 3), dtype=np.float32)
    mask = np.zeros((length, 37), dtype=np.float32)
    for i in range(length):
        angle = i * 0.6
        ca = np.array([np.cos(angle) * 5.0, np.sin(angle) * 5.0, i * 1.5], dtype=np.float32)
        pos[i, 0] = ca + np.array([-1.2, 0.3, -0.2], dtype=np.float32)
        pos[i, 1] = ca
        pos[i, 2] = ca + np.array([1.2, 0.2, 0.3], dtype=np.float32)
        pos[i, 4] = ca + np.array([1.5, 1.3, 0.4], dtype=np.float32)
        mask[i, [0, 1, 2, 4]] = 1.0
    prot = ProteinStructure(
        atom_positions=pos,
        aatype=aatype,
        atom_mask=mask,
        residue_index=np.arange(1, length + 1, dtype=np.int32),
        b_factors=np.full((length, 37), 85.0, dtype=np.float32),
        chain_tag="A",
    )
    lig = LigandContext(
        coords=np.array(
            [
                [0.0, 0.0, 5.0],
                [1.2, 0.5, 5.5],
                [2.0, 1.1, 5.8],
                [-0.9, 0.8, 4.6],
            ],
            dtype=np.float32,
        ),
        atomic_numbers=np.array([30, 6, 8, 7], dtype=np.int32),
        elements=("ZN", "C", "O", "N"),
        atom_names=("ZN", "C1", "O1", "N1"),
        res_names=("ZN", "SUB", "SUB", "SUB"),
        chain_ids=("B", "C", "C", "C"),
    )
    cif_path = str(tmp_path / "synthetic_enzyme.cif")
    save_mmcif(prot, cif_path, entry_id="SYN_ENZ", ligands=lig)
    return cif_path


def test_ligand_mpnn_config_and_presets():
    assert "ligandmpnn_v_32_010_25" in LIGAND_MPNN_PRESETS
    cfg = LigandMPNNConfig.from_preset("ligandmpnn_v_32_010_25")
    assert cfg.k_neighbors == 32
    assert cfg.atom_context_num == 25
    assert cfg.hidden_dim == 128

    roundtrip = LigandMPNNConfig.from_dict(cfg.to_dict())
    assert roundtrip == cfg

    with pytest.raises(ValueError, match="Unknown LigandMPNN preset"):
        LigandMPNNConfig.from_preset("nonexistent_preset")


def test_select_ligand_context_for_backbone():
    backbone = np.zeros((4, 4, 3), dtype=np.float32)
    for i in range(4):
        backbone[i, 1] = [i * 5.0, 0.0, 0.0]  # CA

    lig_coords = np.array(
        [[0.5, 0.0, 0.0], [14.5, 0.0, 0.0], [5.2, 0.0, 0.0]], dtype=np.float32
    )
    lig_z = np.array([30, 8, 6], dtype=np.int32)

    Y, Y_t, Y_m = select_ligand_context_for_backbone(
        backbone, lig_coords, lig_z, atom_context_num=5
    )
    assert Y.shape == (4, 5, 3)
    assert Y_t.shape == (4, 5)
    assert Y_m.shape == (4, 5)
    # Closest ligand atom to residue 0 (CA=[0,0,0]) is ZN (Z=30)
    assert Y_t[0, 0] == 30
    # Closest ligand atom to residue 3 (CA=[15,0,0]) is O (Z=8)
    assert Y_t[3, 0] == 8
    # Only 3 real atoms, padded slots 3 and 4 must have mask=0
    np.testing.assert_array_equal(Y_m[0], [1.0, 1.0, 1.0, 0.0, 0.0])

    # Empty ligand case
    Y0, Yt0, Ym0 = select_ligand_context_for_backbone(
        backbone, np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.int32), 5
    )
    assert Y0.shape == (4, 5, 3)
    np.testing.assert_array_equal(Ym0, 0.0)


def test_protein_features_ligand_and_dec_layer_j():
    batch = _make_synthetic_batch(B=2, L=10, M=5, seed=1)
    feat = ProteinFeaturesLigand(
        edge_features=32,
        node_features=32,
        num_positional_embeddings=16,
        num_rbf=16,
        top_k=6,
        atom_context_num=5,
    )
    V, E, E_idx, Y_nodes, Y_edges, Y_m = feat(
        batch["X"],
        batch["mask"],
        batch["residue_idx"],
        batch["chain_encoding_all"],
        batch["Y"],
        batch["Y_t"],
        batch["Y_m"],
        training=False,
    )
    assert tuple(V.shape) == (2, 10, 5, 32)
    assert tuple(E.shape) == (2, 10, 6, 32)
    assert tuple(E_idx.shape) == (2, 10, 6)
    assert tuple(Y_nodes.shape) == (2, 10, 5, 32)
    assert tuple(Y_edges.shape) == (2, 10, 5, 5, 32)
    assert np.all(np.isfinite(ops.convert_to_numpy(V)))
    assert np.all(np.isfinite(ops.convert_to_numpy(Y_nodes)))

    dec_j = DecLayerJ(num_hidden=32, num_in=32, dropout=0.0)
    Y_m_edges = ops.expand_dims(Y_m, axis=3) * ops.expand_dims(Y_m, axis=2)
    out_y = dec_j(Y_nodes, Y_edges, mask_V=Y_m, mask_attend=Y_m_edges, training=False)
    assert tuple(out_y.shape) == (2, 10, 5, 32)
    out_np = ops.convert_to_numpy(out_y)
    assert np.all(np.isfinite(out_np))
    # Masked ligand atom slot (-1) should stay zeroed out
    np.testing.assert_allclose(out_np[:, :, -1, :], 0.0, atol=1e-6)


def test_ligand_mpnn_forward_sample_and_design_from_structure(tmp_path):
    cfg = _make_tiny_config()
    model = LigandMPNNModel(cfg)
    batch = _make_synthetic_batch(B=2, L=12, M=5, seed=2)

    out = model(batch, training=False)
    logits = ops.convert_to_numpy(out["logits"])
    log_probs = ops.convert_to_numpy(out["log_probs"])
    assert logits.shape == (2, 12, 21)
    assert log_probs.shape == (2, 12, 21)
    assert np.all(np.isfinite(logits))
    # Probabilities sum to 1
    np.testing.assert_allclose(np.sum(np.exp(log_probs), axis=-1), 1.0, atol=1e-5)

    # Ligand context changes logits
    batch_nolig = dict(
        batch,
        Y=np.zeros_like(batch["Y"]),
        Y_t=np.zeros_like(batch["Y_t"]),
        Y_m=np.zeros_like(batch["Y_m"]),
    )
    lp_nolig = ops.convert_to_numpy(model(batch_nolig, training=False)["log_probs"])
    assert np.max(np.abs(log_probs - lp_nolig)) > 1e-4

    # Autoregressive sampling respects fixed positions (chain_M == 0) and omit_AAs
    sampled = model.sample(batch, temperature=0.2, omit_AAs=("C", "X"), seed=7)
    assert sampled["S"].shape == (2, 12)
    # First 2 positions have chain_M == 0 -> must match native S
    np.testing.assert_array_equal(sampled["S"][:, :2], batch["S"][:, :2])

    # End-to-end design_from_structure directly on mmCIF file with ZN + SUB
    cif_path = _make_synthetic_enzyme_cif(tmp_path)
    res = model.design_from_structure(
        cif_path,
        fixed_positions=[0, 1],
        num_samples=2,
        temperature=0.2,
        omit_AAs=("X",),
        seed=11,
    )
    assert len(res["sequences"]) == 2
    assert len(res["sequences"][0]) == 14
    assert res["num_ligand_atoms"] == 4
    assert res["ligand_res_names"] == ["SUB", "ZN"]
    for seq in res["sequences"]:
        assert seq[:2] == res["native_sequence"][:2]


def test_ligand_mpnn_serialization_roundtrip(tmp_path):
    cfg = _make_tiny_config()
    model = LigandMPNNModel(cfg)
    batch = _make_synthetic_batch(B=1, L=10, M=5, seed=3)
    ref_out = ops.convert_to_numpy(model(batch, training=False)["log_probs"])

    save_path = str(tmp_path / "ligand_mpnn.keras")
    model.save(save_path)
    reloaded = keras.saving.load_model(save_path)
    new_out = ops.convert_to_numpy(reloaded(batch, training=False)["log_probs"])
    np.testing.assert_allclose(ref_out, new_out, atol=1e-5)


def test_ligand_mpnn_pretrained_parity_and_real_mmcif():
    """Tests official dauparas/LigandMPNN `ligandmpnn_v_32_010_25.pt` on real 3HTB.cif & 1CA2.cif."""
    torch = pytest.importorskip("torch")
    cache_dir = os.path.expanduser("~/.keras/keras_bio/pdb_cache")
    os.makedirs(cache_dir, exist_ok=True)
    try:
        model = load_ligand_mpnn_from_pt("ligandmpnn_v_32_010_25")
        cif_paths = {}
        for pdb_id in ("3HTB", "1CA2"):
            p = os.path.join(cache_dir, f"{pdb_id}.cif")
            if not os.path.isfile(p):
                urllib.request.urlretrieve(
                    f"https://files.rcsb.org/download/{pdb_id}.cif", p
                )
            cif_paths[pdb_id] = p
        ckpt_path = os.path.expanduser(
            "~/.keras/keras_bio/ligandmpnn_cache/ligandmpnn_v_32_010_25.pt"
        )
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except Exception as exc:
        pytest.skip(f"Skipping network-dependent LigandMPNN pretrained test: {exc}")

    # 1. Exact parameter count & PyTorch weight-porting parity
    sd = ckpt["model_state_dict"]
    pt_param_count = sum(v.numel() for v in sd.values())
    assert model.count_params() == pt_param_count == 2_618_693
    np.testing.assert_allclose(
        ops.convert_to_numpy(model.W_s.embeddings),
        sd["W_s.weight"].numpy(),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        ops.convert_to_numpy(model.features.type_linear.kernel),
        sd["features.type_linear.weight"].numpy().T,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        ops.convert_to_numpy(model.y_context_encoder_layers[0].W1.kernel),
        sd["y_context_encoder_layers.0.W1.weight"].numpy().T,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        ops.convert_to_numpy(model.context_encoder_layers[0].W1.kernel),
        sd["context_encoder_layers.0.W1.weight"].numpy().T,
        atol=1e-6,
    )

    # 2. Real enzyme-ligand mmCIF (3HTB: T4 Lysozyme + JZ4/PO4/BME)
    chains_3htb, lig_3htb = parse_structure_with_ligands(cif_paths["3HTB"])
    prot = chains_3htb["A"]
    seq = protein_to_sequence(prot)
    X_bb, m_bb = extract_backbone_coords(prot)
    Y, Y_t, Y_m = select_ligand_context_for_backbone(
        X_bb, lig_3htb.coords, lig_3htb.atomic_numbers, atom_context_num=25
    )
    rng = np.random.default_rng(123)
    L = X_bb.shape[0]
    inputs_with_lig = {
        "X": X_bb[None].astype(np.float32),
        "S": encode_sequence(seq)[None].astype(np.int32),
        "mask": m_bb[None].astype(np.float32),
        "chain_M": np.ones((1, L), dtype=np.float32),
        "residue_idx": prot.residue_index[None].astype(np.int32),
        "chain_encoding_all": np.zeros((1, L), dtype=np.int32),
        "Y": Y[None],
        "Y_t": Y_t[None],
        "Y_m": Y_m[None],
        "randn": rng.standard_normal((1, L)).astype(np.float32),
    }
    out_lig = model(inputs_with_lig, training=False)
    lp_lig = ops.convert_to_numpy(out_lig["log_probs"])
    logits_lig = ops.convert_to_numpy(out_lig["logits"])

    # Teacher-forced sequence recovery on 3HTB.cif should be > 50%
    tf_recovery = float(np.mean(np.argmax(logits_lig[0], axis=-1) == inputs_with_lig["S"][0]))
    assert tf_recovery > 0.50, f"3HTB teacher-forced recovery too low: {tf_recovery:.2%}"

    # Ligand atoms must strongly shift active-site log-probabilities (> 2.0 nats)
    inputs_no_lig = dict(
        inputs_with_lig,
        Y=np.zeros_like(Y[None]),
        Y_t=np.zeros_like(Y_t[None]),
        Y_m=np.zeros_like(Y_m[None]),
    )
    lp_nolig = ops.convert_to_numpy(model(inputs_no_lig, training=False)["log_probs"])
    max_lig_shift = float(np.max(np.abs(lp_lig - lp_nolig)))
    assert max_lig_shift > 2.0, f"Ligand context shift unexpectedly small: {max_lig_shift}"

    # Re-port into fresh model and verify exact output match
    model2 = LigandMPNNModel(LigandMPNNConfig.from_preset("ligandmpnn_v_32_010_25"))
    model2(inputs_with_lig, training=False)
    convert_ligand_mpnn_weights_from_pt(sd, model2)
    lp_lig_2 = ops.convert_to_numpy(model2(inputs_with_lig, training=False)["log_probs"])
    np.testing.assert_allclose(lp_lig, lp_lig_2, atol=1e-6)

    # 3. End-to-end ligand-aware design on 3HTB.cif and metalloenzyme 1CA2.cif (ZN)
    des_3htb = model.design_from_structure(
        cif_paths["3HTB"], num_samples=1, temperature=0.1, seed=42
    )
    assert des_3htb["num_ligand_atoms"] == 24
    assert des_3htb["sequence_recovery"][0] > 0.45

    des_1ca2 = model.design_from_structure(
        cif_paths["1CA2"], num_samples=1, temperature=0.1, seed=42
    )
    assert des_1ca2["num_ligand_atoms"] >= 1
    assert "ZN" in des_1ca2["ligand_res_names"]
    assert des_1ca2["sequence_recovery"][0] > 0.40
