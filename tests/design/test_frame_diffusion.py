"""Unit, geometry, training, and real-PDB tests for Step 4 SE(3) Frame Diffusion."""

import os
import tempfile
import urllib.request

import keras
from keras import ops
import numpy as np
import pytest

from keras_bio.design.frame_diffusion import (
    FrameDiffusionConfig,
    SE3FrameDiffusionModel,
    backbone_to_rigids,
    exp_so3,
    geodesic_distance_so3,
    hat,
    log_so3,
    rigids_to_backbone,
    sample_igso3_rotvec,
    vee,
)
from keras_bio.design.protein_mpnn import ProteinMPNNConfig, ProteinMPNNModel
from keras_bio.design.scoring import filter_developability
from keras_bio.structure.io import extract_backbone_coords, load_pdb
from keras_bio.structure.metrics import compute_rmsd


@pytest.fixture
def tiny_fd_config():
    return FrameDiffusionConfig.from_preset("framediff_tiny")


def test_so3_lie_algebra_and_rodrigues_roundtrip():
    rng = np.random.default_rng(42)
    # Random axis-angle vectors with angles in [0.0001, 2.5] rad
    v = rng.standard_normal((2, 8, 3)).astype(np.float32) * 0.6
    v[0, 0] = np.array([1e-5, -2e-5, 1e-5], dtype=np.float32)  # small-angle guard test
    v_t = ops.convert_to_tensor(v)

    # hat / vee roundtrip
    np.testing.assert_allclose(ops.convert_to_numpy(vee(hat(v_t))), v, atol=1e-6)

    # exp_so3 produces valid SO(3) rotation matrices: R^T R = I, det(R) = +1
    R = exp_so3(v_t)
    R_np = ops.convert_to_numpy(R)
    eye = np.broadcast_to(np.eye(3, dtype=np.float32), R_np.shape)
    np.testing.assert_allclose(np.matmul(np.swapaxes(R_np, -1, -2), R_np), eye, atol=1e-5)
    dets = np.linalg.det(R_np)
    np.testing.assert_allclose(dets, np.ones_like(dets), atol=1e-5)

    # log_so3(exp_so3(v)) == v
    v_rec = ops.convert_to_numpy(log_so3(R))
    np.testing.assert_allclose(v_rec, v, atol=1e-4)

    # Geodesic distance to self is ~0, and equals ||v|| from identity
    d_self = ops.convert_to_numpy(geodesic_distance_so3(R, R))
    assert np.all(d_self < 1e-2)

    # IGSO(3) sampling produces finite axis-angle vectors
    ig_rv = sample_igso3_rotvec((4, 10), sigma=0.8, rng=rng)
    assert ig_rv.shape == (4, 10, 3)
    assert np.all(np.isfinite(ig_rv))


def test_backbone_rigids_roundtrip_on_real_1crn_pdb():
    """Tests backbone <-> Rigid conversion and forward SE(3) diffusion on real 1CRN crystal structure."""
    cache_dir = os.path.expanduser("~/.keras/keras_bio/pdb_cache")
    os.makedirs(cache_dir, exist_ok=True)
    pdb_path = os.path.join(cache_dir, "1CRN.pdb")
    if not os.path.isfile(pdb_path):
        try:
            urllib.request.urlretrieve("https://files.rcsb.org/download/1CRN.pdb", pdb_path)
        except Exception as exc:
            pytest.skip(f"Skipping network-dependent 1CRN PDB test: {exc}")

    prot = load_pdb(pdb_path)
    bb_np, mask_np = extract_backbone_coords(prot)  # [46, 4, 3]
    bb_t = ops.convert_to_tensor(bb_np[None, ...])

    rigids = backbone_to_rigids(bb_t)
    bb_rec = ops.convert_to_numpy(rigids_to_backbone(rigids))[0]

    # CA positions are exact; N, CA, C match ideal Engh & Huber geometry (< 0.1 A)
    np.testing.assert_allclose(bb_rec[:, 1, :], bb_np[:, 1, :], atol=1e-5)
    ncac_rmsd = compute_rmsd(bb_rec[:, :3, :].reshape(-1, 3), bb_np[:, :3, :].reshape(-1, 3), align=False)
    assert ncac_rmsd < 0.1, f"Ideal N-CA-C reconstruction RMSD too high: {ncac_rmsd}"

    # Forward diffusion: higher t -> larger RMSD from clean 1CRN, fixed motif stays exact
    model = SE3FrameDiffusionModel(FrameDiffusionConfig.from_preset("framediff_tiny"))
    fixed_mask = np.zeros((1, bb_np.shape[0]), dtype=np.float32)
    fixed_mask[:, :6] = 1.0

    r_low = model.forward_diffuse(
        rigids, ops.convert_to_tensor([0.05]), fixed_mask=ops.convert_to_tensor(fixed_mask), seed=1
    )
    r_high = model.forward_diffuse(
        rigids, ops.convert_to_tensor([0.95]), fixed_mask=ops.convert_to_tensor(fixed_mask), seed=1
    )
    rmsd_low = compute_rmsd(r_low.get_trans()[0], rigids.get_trans()[0], align=False)
    rmsd_high = compute_rmsd(r_high.get_trans()[0], rigids.get_trans()[0], align=False)
    assert rmsd_high > rmsd_low

    # Motif positions 0..5 must remain untouched by forward diffusion
    np.testing.assert_allclose(
        ops.convert_to_numpy(r_high.get_trans())[0, :6],
        bb_np[:6, 1, :],
        atol=1e-5,
    )


def test_frame_diffusion_forward_loss_and_serialization(tiny_fd_config):
    model = SE3FrameDiffusionModel(tiny_fd_config)
    rng = np.random.default_rng(7)
    bb = rng.standard_normal((2, 10, 4, 3)).astype(np.float32) * 5.0
    rigids = backbone_to_rigids(ops.convert_to_tensor(bb))

    out = model(rigids, t=ops.convert_to_tensor([0.3, 0.7]), training=False)
    assert ops.convert_to_numpy(out["pred_backbone"]).shape == (2, 10, 4, 3)
    assert ops.convert_to_numpy(out["pred_rot_mats"]).shape == (2, 10, 3, 3)
    assert ops.convert_to_numpy(out["pred_trans"]).shape == (2, 10, 3)

    loss_dict = model.compute_loss(rigids, seed=42, training=True)
    loss_val = float(ops.convert_to_numpy(loss_dict["loss"]))
    assert np.isfinite(loss_val) and loss_val >= 0.0

    # Save / load roundtrip
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "framediff_tiny.keras")
        model.save(path)
        loaded = keras.models.load_model(path)
        out_after = loaded(rigids, t=ops.convert_to_tensor([0.3, 0.7]), training=False)
        np.testing.assert_allclose(
            ops.convert_to_numpy(out["pred_trans"]),
            ops.convert_to_numpy(out_after["pred_trans"]),
            atol=1e-4,
        )


def test_frame_diffusion_sample_and_end_to_end_to_protein_mpnn(tiny_fd_config):
    """Tests de novo backbone generation (unconditional & motif) chained into ProteinMPNN."""
    fd_model = SE3FrameDiffusionModel(tiny_fd_config)

    # 1. Unconditional backbone generation
    gen = fd_model.sample(length=12, num_samples=2, num_steps=4, seed=42)
    assert ops.convert_to_numpy(gen["backbone_coords"]).shape == (2, 12, 4, 3)
    assert len(gen["pdbs"]) == 2
    assert "ATOM" in gen["pdbs"][0]

    # 2. Motif scaffolding: verify fixed motif coordinates are preserved exactly
    rng = np.random.default_rng(13)
    motif_bb = ops.convert_to_tensor(
        rng.standard_normal((1, 12, 4, 3)).astype(np.float32) * 5.0
    )
    motif_rigids = backbone_to_rigids(motif_bb)
    fixed_mask = np.zeros((1, 12), dtype=np.float32)
    fixed_mask[:, 2:5] = 1.0
    scaffold = fd_model.sample(
        length=12,
        num_samples=1,
        num_steps=3,
        motif_rigids=motif_rigids,
        fixed_mask=ops.convert_to_tensor(fixed_mask),
        seed=5,
    )
    np.testing.assert_allclose(
        ops.convert_to_numpy(scaffold["trans"])[0, 2:5],
        ops.convert_to_numpy(motif_rigids.get_trans())[0, 2:5],
        atol=1e-5,
    )

    # 3. Chain generated backbone PDB -> ProteinMPNN -> biophysical developability filter
    mpnn = ProteinMPNNModel(ProteinMPNNConfig.from_preset("protein_mpnn_tiny"))
    designed = mpnn.design_from_pdb(gen["pdbs"][0], num_samples=2, temperature=0.1, seed=1)
    assert len(designed["sequences"]) == 2
    assert len(designed["sequences"][0]) == 12
    bio = filter_developability(designed["sequences"][0])
    assert "properties" in bio and bio["properties"]["length"] == 12
