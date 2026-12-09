"""Unit tests for PDB structure I/O and 3D geometry metrics."""

import os
import tempfile

from keras import ops
import numpy as np
import pytest

from keras_bio.structure.io import (
    ProteinStructure,
    extract_backbone_coords,
    load_pdb,
    parse_pdb_chains,
    pdb_to_protein,
    protein_to_pdb,
    protein_to_sequence,
    save_pdb,
)
from keras_bio.structure.metrics import (
    compute_clash_score,
    compute_interface_metrics,
    compute_rmsd,
    compute_secondary_structure,
    compute_sequence_recovery,
    compute_tm_score,
    kabsch_align,
)


def _make_helix_coords(length: int = 30) -> np.ndarray:
    """Generates a realistic synthetic alpha-helix C-alpha trace."""
    t = np.arange(length, dtype=np.float32)
    angle = t * np.deg2rad(100.0)
    x = 2.3 * np.cos(angle)
    y = 2.3 * np.sin(angle)
    z = 1.5 * t
    return np.stack([x, y, z], axis=-1)


def _random_rotation_matrix(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((3, 3))
    Q, _ = np.linalg.qr(A)
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    return Q.astype(np.float32)


def test_pdb_roundtrip_and_backbone_extraction():
    n = 6
    rng = np.random.default_rng(42)
    atom_pos = np.zeros((n, 37, 3), dtype=np.float32)
    atom_mask = np.zeros((n, 37), dtype=np.float32)
    # Populate N(0), CA(1), C(2), O(4)
    for idx in (0, 1, 2, 4):
        atom_pos[:, idx, :] = rng.uniform(-10.0, 10.0, size=(n, 3)).astype(np.float32)
        atom_mask[:, idx] = 1.0

    prot = ProteinStructure(
        aatype=np.array([0, 1, 2, 3, 4, 5], dtype=np.int32),  # A R N D C Q
        atom_positions=atom_pos,
        atom_mask=atom_mask,
        residue_index=np.arange(1, n + 1, dtype=np.int32),
        b_factors=np.full((n, 37), 85.0, dtype=np.float32),
        chain_tag="A",
    )

    pdb_text = protein_to_pdb(prot)
    parsed = pdb_to_protein(pdb_text)

    assert protein_to_sequence(parsed) == "ARNDCQ"
    assert parsed.chain_tag == "A"
    np.testing.assert_array_equal(parsed.aatype, prot.aatype)
    np.testing.assert_array_equal(parsed.residue_index, prot.residue_index)
    np.testing.assert_allclose(parsed.atom_positions, prot.atom_positions, atol=1e-3)
    np.testing.assert_array_equal(parsed.atom_mask, prot.atom_mask)

    bb_coords, bb_mask = extract_backbone_coords(parsed)
    assert bb_coords.shape == (n, 4, 3)
    assert bb_mask.shape == (n,)
    np.testing.assert_array_equal(bb_mask, np.ones((n,), dtype=np.float32))

    # File save / load roundtrip
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "test.pdb")
        save_pdb(prot, path)
        reloaded = load_pdb(path, chain_id="A")
        assert protein_to_sequence(reloaded) == "ARNDCQ"


def test_parse_multichain_pdb():
    pdb_text = (
        "ATOM      1  N   ALA A   1       1.000   2.000   3.000  1.00 50.00           N  \n"
        "ATOM      2  CA  ALA A   1       2.000   2.000   3.000  1.00 50.00           C  \n"
        "ATOM      3  C   ALA A   1       3.000   2.000   3.000  1.00 50.00           C  \n"
        "ATOM      4  O   ALA A   1       3.000   3.000   3.000  1.00 50.00           O  \n"
        "TER\n"
        "ATOM      5  N   GLY B   1      10.000   2.000   3.000  1.00 60.00           N  \n"
        "ATOM      6  CA  GLY B   1      11.000   2.000   3.000  1.00 60.00           C  \n"
        "ATOM      7  C   GLY B   1      12.000   2.000   3.000  1.00 60.00           C  \n"
        "ATOM      8  O   GLY B   1      12.000   3.000   3.000  1.00 60.00           O  \n"
        "END\n"
    )
    chains = parse_pdb_chains(pdb_text)
    assert list(chains.keys()) == ["A", "B"]
    assert protein_to_sequence(chains["A"]) == "A"
    assert protein_to_sequence(chains["B"]) == "G"


def test_kabsch_and_rmsd_rigid_invariance():
    target = _make_helix_coords(40)
    R = _random_rotation_matrix(7)
    t = np.array([15.2, -8.4, 22.1], dtype=np.float32)
    mobile = target @ R.T + t[None, :]

    aligned, R_est, t_est = kabsch_align(mobile, target)
    assert aligned.shape == target.shape
    assert np.isclose(np.linalg.det(R_est), 1.0, atol=1e-4)
    np.testing.assert_allclose(aligned, target, atol=1e-4)

    rmsd_aligned = compute_rmsd(mobile, target, align=True)
    rmsd_unaligned = compute_rmsd(mobile, target, align=False)
    assert rmsd_aligned < 1e-4
    assert rmsd_unaligned > 10.0

    # Batched & Keras tensor support
    mobile_b = ops.convert_to_tensor(np.stack([mobile, mobile + 0.5], axis=0))
    target_b = ops.convert_to_tensor(np.stack([target, target], axis=0))
    rmsd_b = compute_rmsd(mobile_b, target_b, align=True)
    assert rmsd_b.shape == (2,)
    assert np.all(rmsd_b < 1e-4)


def test_tm_score_properties():
    target = _make_helix_coords(50)
    R = _random_rotation_matrix(12)
    mobile_exact = target @ R.T + np.array([5.0, -3.0, 2.0], dtype=np.float32)

    tm_exact = compute_tm_score(mobile_exact, target)
    assert tm_exact > 0.999

    rng = np.random.default_rng(123)
    mobile_noisy = target + rng.normal(0.0, 1.0, size=target.shape).astype(np.float32)
    tm_noisy = compute_tm_score(mobile_noisy, target)
    assert 0.5 < tm_noisy < 0.99

    mobile_random = rng.normal(0.0, 20.0, size=target.shape).astype(np.float32)
    tm_random = compute_tm_score(mobile_random, target)
    assert tm_random < 0.4


def test_clash_score_detection():
    # Well-separated C-alpha atoms -> 0 clashes
    n = 10
    pos = np.zeros((n, 37, 3), dtype=np.float32)
    mask = np.zeros((n, 37), dtype=np.float32)
    pos[:, 1, 0] = np.arange(n, dtype=np.float32) * 5.0
    mask[:, 1] = 1.0

    res_clean = compute_clash_score(pos, mask)
    assert res_clean["num_clashes"] == 0
    assert res_clean["clash_score"] == 0.0

    # Force residue 0 and residue 5 on top of each other -> 1 clash
    pos[5, 1] = pos[0, 1] + np.array([0.5, 0.0, 0.0], dtype=np.float32)
    res_clash = compute_clash_score(pos, mask)
    assert res_clash["num_clashes"] == 1
    assert res_clash["clash_score"] > 0.0


def test_sequence_recovery():
    assert compute_sequence_recovery("ACDEF", "ACDEF") == 1.0
    assert compute_sequence_recovery("ACDEF", "ACGGG") == pytest.approx(0.4)
    mask = np.array([1.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    assert compute_sequence_recovery("ACDEF", "ACGGG", mask=mask) == 1.0


def test_secondary_structure_on_real_1crn_or_helix():
    cache_path = os.path.expanduser("~/.keras/keras_bio/pdb_cache/1CRN.pdb")
    if os.path.isfile(cache_path):
        prot = load_pdb(cache_path)
        bb, mask = extract_backbone_coords(prot)
        ss = compute_secondary_structure(bb, mask=mask)
        assert len(ss["ss_string"]) == bb.shape[0]
        # Crambin (1CRN) has ~40% alpha-helix and ~10-20% beta-strand
        assert ss["helix_fraction"] > 0.25
        assert ss["strand_fraction"] > 0.05
        assert ss["helix_fraction"] + ss["strand_fraction"] + ss["coil_fraction"] == pytest.approx(1.0)
    else:
        # Fallback synthetic backbone shape test
        ca = _make_helix_coords(12)
        bb = np.stack([ca - 0.5, ca, ca + 0.5, ca + 1.0], axis=1)
        ss = compute_secondary_structure(bb)
        assert len(ss["ss_string"]) == 12


def test_interface_metrics():
    chain_a = np.array([[0.0, 0.0, 0.0], [3.8, 0.0, 0.0], [7.6, 0.0, 0.0]], dtype=np.float32)
    chain_b = np.array([[0.0, 5.0, 0.0], [3.8, 5.0, 0.0], [20.0, 20.0, 20.0]], dtype=np.float32)
    ca = np.concatenate([chain_a, chain_b], axis=0)
    chain_ids = np.array([0, 0, 0, 1, 1, 1], dtype=np.int32)
    pae = np.full((6, 6), 4.5, dtype=np.float32)

    iface = compute_interface_metrics(ca, chain_ids, pae=pae, contact_cutoff=8.0)
    assert iface["num_interface_contacts"] >= 2
    assert iface["min_interchain_distance"] == pytest.approx(5.0, abs=1e-4)
    assert iface["mean_ipae"] == pytest.approx(4.5, abs=1e-4)
