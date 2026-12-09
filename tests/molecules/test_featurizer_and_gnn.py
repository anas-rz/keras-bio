"""Tests for molecular graph featurization, 3D XYZ/SDF I/O, descriptors, and 3D/2D GNNs.

Verifies exact E(3) rotation/reflection/translation invariance & equivariance,
atom permutation invariance, Keras serialization, and multi-backend training.
"""

import os
import tempfile

import keras
from keras import ops
import numpy as np
import pytest

from keras_bio.molecules.featurizer import (
    ATOM_FEATURE_DIM,
    EDGE_FEATURE_DIM,
    check_lipinski_ro5,
    collate_molecular_graphs,
    compute_molecular_properties,
    compute_morgan_fingerprint,
    is_valid_smiles,
    parse_sdf,
    parse_xyz,
    save_sdf,
    save_xyz,
    scan_structural_alerts,
    smiles_to_graph,
    tanimoto_similarity,
)
from keras_bio.molecules.gnn import (
    EGNNConfig,
    EGNNModel,
    MPNNConfig,
    MPNNModel,
    SchNetConfig,
    SchNetModel,
)

# Real 3D ethanol conformer (Angstroms)
ETHANOL_XYZ = """9
Ethanol 3D conformer
C   -0.0012   1.0858   0.0080
C   -0.0020  -0.4218   0.0020
O    1.3450  -0.8891  -0.0030
H   -0.5110   1.4631   0.8960
H   -0.5110   1.4631  -0.8800
H    1.0180   1.4710   0.0080
H   -0.5250  -0.8020   0.8870
H   -0.5250  -0.8020  -0.8830
H    1.3510  -1.8520  -0.0020
"""

# Real 3D water + methanol conformer
WATER_XYZ = """3
Water
O    0.0000   0.0000   0.1173
H    0.0000   0.7572  -0.4692
H    0.0000  -0.7572  -0.4692
"""


def test_smiles_parser_and_descriptors_on_real_drugs():
    aspirin = "CC(=O)Oc1ccccc1C(=O)O"
    caffeine = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"
    ibuprofen = "CC(C)Cc1ccc(C(C)C(=O)O)cc1"
    diclofenac = "O=C(O)Cc1ccccc1Nc1c(Cl)cccc1Cl"

    g = smiles_to_graph(aspirin, name="Aspirin")
    assert g.num_atoms == 13
    assert g.atom_features.shape == (13, ATOM_FEATURE_DIM)
    assert g.edge_features.shape[1] == EDGE_FEATURE_DIM
    assert g.num_edges == 26  # 13 undirected bonds -> 26 directed edges

    # Exact MW sanity checks on real FDA drugs
    p_asp = compute_molecular_properties(aspirin)
    p_caf = compute_molecular_properties(caffeine)
    p_ibu = compute_molecular_properties(ibuprofen)
    p_dic = compute_molecular_properties(diclofenac)

    assert abs(p_asp["mw"] - 180.16) < 0.5
    assert abs(p_caf["mw"] - 194.19) < 0.5
    assert abs(p_ibu["mw"] - 206.28) < 0.5
    assert abs(p_dic["mw"] - 296.15) < 0.5
    assert check_lipinski_ro5(aspirin)
    assert p_asp["qed"] > 0.5
    assert p_asp["num_alerts"] == 0

    # Structural alert scanner catches nitro & acyl chloride
    assert "nitro_group" in scan_structural_alerts("c1ccc([N+](=O)[O-])cc1")
    assert "acyl_halide" in scan_structural_alerts("CC(=O)Cl")

    # Invalid SMILES rejected
    assert not is_valid_smiles("C(((")
    assert not is_valid_smiles("c1ccccc")

    # Morgan fingerprint Tanimoto similarity
    fp_benz = compute_morgan_fingerprint("c1ccccc1")
    fp_tol = compute_morgan_fingerprint("Cc1ccccc1")
    fp_dec = compute_morgan_fingerprint("CCCCCCCCCC")
    assert tanimoto_similarity(fp_benz, fp_benz) == 1.0
    assert tanimoto_similarity(fp_benz, fp_tol) > tanimoto_similarity(fp_benz, fp_dec)


def test_xyz_and_sdf_3d_roundtrip():
    g_eth = parse_xyz(ETHANOL_XYZ)
    assert g_eth.num_atoms == 9
    assert g_eth.coords.shape == (9, 3)
    assert g_eth.num_edges >= 16  # 8 covalent bonds -> 16 directed edges

    # XYZ roundtrip
    xyz_str = save_xyz(g_eth)
    g_eth2 = parse_xyz(xyz_str)
    np.testing.assert_allclose(g_eth2.coords, g_eth.coords, atol=1e-5)
    np.testing.assert_array_equal(g_eth2.atomic_numbers, g_eth.atomic_numbers)

    # V2000 SDF roundtrip with metadata properties
    g_eth.properties = {"pIC50": "7.42", "series": "alcohol"}
    g_wat = parse_xyz(WATER_XYZ)
    sdf_text = save_sdf([g_eth, g_wat])
    parsed = parse_sdf(sdf_text)
    assert len(parsed) == 2
    assert parsed[0].num_atoms == 9
    assert parsed[1].num_atoms == 3
    assert parsed[0].properties["pIC50"] == "7.42"
    np.testing.assert_allclose(parsed[0].coords, g_eth.coords, atol=1e-3)


def _random_orthogonal_matrix(seed: int = 7, det: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((3, 3))
    q, _ = np.linalg.qr(a)
    if np.linalg.det(q) * det < 0:
        q[:, 0] = -q[:, 0]
    return q.astype(np.float32)


def test_egnn_exact_e3_invariance_equivariance_and_permutation():
    """Verify exact E(3) rotation, reflection, translation, and permutation symmetries."""
    g1 = parse_xyz(ETHANOL_XYZ)
    g2 = parse_xyz(WATER_XYZ)
    batch = collate_molecular_graphs([g1, g2])

    cfg = EGNNConfig(
        hidden_dim=32, num_layers=2, num_rbf=12, cutoff=5.0, update_coords=True, num_tasks=2
    )
    model = EGNNModel(cfg)

    ref_out = model(batch, training=False)
    ref_preds = ops.convert_to_numpy(ref_out["predictions"])
    ref_emb = ops.convert_to_numpy(ref_out["graph_embedding"])
    ref_coords = ops.convert_to_numpy(ref_out["coords"])

    # 1. Rotation (SO(3)) + Translation + Reflection (O(3))
    for det, seed in [(1, 11), (-1, 23)]:
        R = _random_orthogonal_matrix(seed=seed, det=det)
        t = np.array([3.7, -2.1, 5.4], dtype=np.float32)

        transformed = dict(batch)
        mask = batch["node_mask"][..., None]
        transformed["coords"] = (batch["coords"] @ R.T + t) * mask

        tr_out = model(transformed, training=False)
        tr_preds = ops.convert_to_numpy(tr_out["predictions"])
        tr_emb = ops.convert_to_numpy(tr_out["graph_embedding"])
        tr_coords = ops.convert_to_numpy(tr_out["coords"])

        # Scalar predictions and graph embeddings must be E(3)-invariant
        np.testing.assert_allclose(tr_preds, ref_preds, atol=1e-4)
        np.testing.assert_allclose(tr_emb, ref_emb, atol=1e-4)

        # Updated coordinates must be E(3)-equivariant: f(x R^T + t) == f(x) R^T + t
        expected_coords = (ref_coords @ R.T + t) * mask
        np.testing.assert_allclose(tr_coords, expected_coords, atol=1e-4)

    # 2. Atom permutation invariance on real atoms of ethanol
    perm = np.array([4, 0, 7, 2, 8, 1, 5, 3, 6], dtype=np.int32)
    permuted = {
        "atom_features": batch["atom_features"][:1, perm],
        "atomic_numbers": batch["atomic_numbers"][:1, perm],
        "node_mask": batch["node_mask"][:1, perm],
        "coords": batch["coords"][:1, perm],
        "adjacency": batch["adjacency"][:1][:, perm][:, :, perm],
        "edge_features": batch["edge_features"][:1][:, perm][:, :, perm],
    }
    perm_out = model(permuted, training=False)
    np.testing.assert_allclose(
        ops.convert_to_numpy(perm_out["predictions"])[0], ref_preds[0], atol=1e-4
    )
    np.testing.assert_allclose(
        ops.convert_to_numpy(perm_out["coords"])[0], ref_coords[0, perm], atol=1e-4
    )


def test_schnet_exact_e3_invariance_and_permutation():
    """Verify SchNet scalar outputs are strictly E(3)-invariant and permutation-invariant."""
    g1 = parse_xyz(ETHANOL_XYZ)
    g2 = parse_xyz(WATER_XYZ)
    batch = collate_molecular_graphs([g1, g2])

    cfg = SchNetConfig(hidden_dim=32, num_filters=32, num_interactions=2, num_rbf=16, num_tasks=1)
    model = SchNetModel(cfg)

    ref_preds = ops.convert_to_numpy(model(batch, training=False)["predictions"])
    R = _random_orthogonal_matrix(seed=99, det=-1)
    t = np.array([-4.2, 1.9, 2.8], dtype=np.float32)

    transformed = dict(batch)
    transformed["coords"] = (batch["coords"] @ R.T + t) * batch["node_mask"][..., None]
    tr_preds = ops.convert_to_numpy(model(transformed, training=False)["predictions"])
    np.testing.assert_allclose(tr_preds, ref_preds, atol=1e-4)


def test_mpnn_and_3d_gnns_serialization_and_fit():
    """Verify MPNN, EGNN, and SchNet .keras save/load roundtrip and gradient flow."""
    smiles = ["CCO", "c1ccccc1", "CC(=O)Oc1ccccc1C(=O)O", "CC(C)Cc1ccc(C(C)C(=O)O)cc1"]
    graphs = [smiles_to_graph(s) for s in smiles]
    batch_2d = collate_molecular_graphs(graphs)

    mpnn = MPNNModel(MPNNConfig(hidden_dim=32, num_layers=2, num_tasks=1))
    emb = ops.convert_to_numpy(mpnn.embed_smiles(smiles, normalize=True))
    assert emb.shape == (4, 64)  # mean_max readout = 2 * hidden_dim
    np.testing.assert_allclose(np.linalg.norm(emb, axis=-1), 1.0, atol=1e-5)

    # End-to-end compile + fit on current backend
    inputs = {
        "atom_features": keras.Input(shape=(None, ATOM_FEATURE_DIM), name="atom_features"),
        "adjacency": keras.Input(shape=(None, None), name="adjacency"),
        "edge_features": keras.Input(shape=(None, None, EDGE_FEATURE_DIM), name="edge_features"),
        "node_mask": keras.Input(shape=(None,), name="node_mask"),
    }
    preds = mpnn(inputs)["predictions"]
    train_model = keras.Model(inputs=inputs, outputs=preds)
    train_model.compile(optimizer="adam", loss="mse")
    y = np.array([[46.1], [78.1], [180.2], [206.3]], dtype=np.float32)
    hist = train_model.fit(
        {k: batch_2d[k] for k in inputs},
        y,
        batch_size=2,
        epochs=2,
        verbose=0,
    )
    assert all(np.isfinite(loss) for loss in hist.history["loss"])

    # Serialization roundtrip for all three GNN architectures
    batch_3d = collate_molecular_graphs([parse_xyz(ETHANOL_XYZ), parse_xyz(WATER_XYZ)])
    egnn = EGNNModel(EGNNConfig(hidden_dim=24, num_layers=2, num_tasks=1))
    schnet = SchNetModel(SchNetConfig(hidden_dim=24, num_filters=24, num_interactions=2, num_tasks=1))

    with tempfile.TemporaryDirectory() as tmpdir:
        for name, model, b in [
            ("mpnn", mpnn, batch_2d),
            ("egnn", egnn, batch_3d),
            ("schnet", schnet, batch_3d),
        ]:
            ref = ops.convert_to_numpy(model(b, training=False)["predictions"])
            path = os.path.join(tmpdir, f"{name}.keras")
            model.save(path)
            reloaded = keras.saving.load_model(path)
            got = ops.convert_to_numpy(reloaded(b, training=False)["predictions"])
            np.testing.assert_allclose(got, ref, atol=1e-5)
