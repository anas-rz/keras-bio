"""Tests for Step 5 forward-folding validation and unified ProteinDesignPipeline."""

import json
import os
import tempfile

import numpy as np
import pytest

from keras_bio.design import (
    FrameDiffusionConfig,
    PipelineConfig,
    ProteinDesignPipeline,
    ProteinMPNNConfig,
    ProteinMPNNModel,
    SE3FrameDiffusionModel,
    select_diverse_candidates,
    validate_complex_binders,
    validate_designed_sequences,
)
from keras_bio.protein.esm2 import ESM2Config, ESM2ForMaskedLM
from keras_bio.protein.progen2 import ProGen2Config, ProGen2ForCausalLM
from keras_bio.structure.esmfold import ESMFoldConfig, ESMFoldModel
from keras_bio.structure.io import ProteinStructure, protein_to_pdb


def _make_sample_pdb(n: int = 8) -> str:
    t = np.arange(n, dtype=np.float32)
    angle = t * np.deg2rad(100.0)
    ca = np.stack([2.3 * np.cos(angle), 2.3 * np.sin(angle), 1.5 * t], axis=-1)
    atom_pos = np.zeros((n, 37, 3), dtype=np.float32)
    atom_mask = np.zeros((n, 37), dtype=np.float32)
    atom_pos[:, 0, :] = ca + np.array([-1.2, -0.5, -0.4], dtype=np.float32)
    atom_pos[:, 1, :] = ca
    atom_pos[:, 2, :] = ca + np.array([1.2, 0.4, 0.5], dtype=np.float32)
    atom_pos[:, 4, :] = ca + np.array([1.6, 1.3, 0.2], dtype=np.float32)
    atom_mask[:, [0, 1, 2, 4]] = 1.0
    prot = ProteinStructure(
        aatype=np.arange(n, dtype=np.int32) % 20,
        atom_positions=atom_pos,
        atom_mask=atom_mask,
        residue_index=np.arange(1, n + 1, dtype=np.int32),
        b_factors=np.full((n, 37), 90.0, dtype=np.float32),
        chain_tag="A",
    )
    return protein_to_pdb(prot)


def test_validate_designed_sequences():
    esmfold = ESMFoldModel(ESMFoldConfig.from_preset("esmfold_tiny"))
    esm2_mlm = ESM2ForMaskedLM(
        ESM2Config(
            vocab_size=33,
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=64,
        )
    )
    pdb_str = _make_sample_pdb(6)
    res = validate_designed_sequences(
        ["MKTVRQ", "ACDEFG"],
        esmfold_model=esmfold,
        target_pdb=pdb_str,
        esm2_mlm_model=esm2_mlm,
        num_recycles=0,
    )
    assert res["summary"]["num_evaluated"] == 2
    assert res["summary"]["best_sc_rmsd"] is not None
    c0 = res["candidates"][0]
    assert c0["sc_rmsd"] >= 0.0
    assert 0.0 <= c0["sc_tm"] <= 1.0
    assert c0["esm2_pseudo_perplexity"] >= 1.0
    assert "ATOM" in c0["pdb"]


def test_protein_design_pipeline_all_three_modes_and_export():
    fd = SE3FrameDiffusionModel(FrameDiffusionConfig.from_preset("framediff_tiny"))
    mpnn = ProteinMPNNModel(ProteinMPNNConfig.from_preset("protein_mpnn_tiny"))
    progen = ProGen2ForCausalLM(ProGen2Config.from_preset("progen2_tiny"))
    esmfold = ESMFoldModel(ESMFoldConfig.from_preset("esmfold_tiny"))

    pipe = ProteinDesignPipeline(
        backbone_model=fd,
        inverse_folding_model=mpnn,
        sequence_lm=progen,
        folding_model=esmfold,
    )

    # 1. Fixed-backbone mode
    pdb_str = _make_sample_pdb(6)
    fb_res = pipe.design_fixed_backbone(pdb_str, num_sequences=2, num_recycles=0, seed=1)
    assert fb_res["mode"] == "fixed_backbone"
    assert len(fb_res["candidates"]) == 2
    assert "mpnn_score" in fb_res["candidates"][0]
    assert "sc_rmsd" in fb_res["candidates"][0]

    # 2. De novo mode
    dn_res = pipe.design_de_novo(
        length=6,
        num_backbones=1,
        sequences_per_backbone=1,
        num_diffusion_steps=2,
        num_recycles=0,
        seed=2,
    )
    assert dn_res["mode"] == "de_novo"
    assert len(dn_res["candidates"]) == 1
    assert dn_res["candidates"][0]["sc_rmsd"] is not None

    # 3. Sequence-only mode (ProGen2 -> ESMFold)
    seq_res = pipe.design_sequence_only(
        prompt="1MK",
        max_new_tokens=4,
        num_sequences=2,
        num_recycles=0,
        seed=3,
    )
    assert seq_res["mode"] == "sequence_only"
    assert len(seq_res["candidates"]) == 2
    assert "mean_plddt" in seq_res["candidates"][0]

    # 4. Export to FASTA, JSON, and PDB files
    with tempfile.TemporaryDirectory() as tmpdir:
        paths = pipe.export_results(fb_res, tmpdir)
        assert os.path.isfile(paths["fasta"])
        assert os.path.isfile(paths["metrics"])
        assert os.path.isfile(os.path.join(tmpdir, "design_0.pdb"))
        with open(paths["metrics"]) as f:
            data = json.load(f)
        assert data["mode"] == "fixed_backbone"
        assert len(data["candidates"]) == 2


def _make_multichain_complex_pdb(n_target: int = 5, n_binder: int = 4) -> str:
    def _chain_lines(n: int, chain_id: str, offset_x: float, atom_start: int):
        lines = []
        idx = atom_start
        for i in range(n):
            z = i * 3.8
            for aname, dx, dy in [("N", -0.5, 0.0), ("CA", 0.0, 0.0), ("C", 0.5, 0.0), ("O", 0.8, 0.8)]:
                lines.append(
                    f"ATOM  {idx:>5}  {aname:<3} ALA {chain_id}{i+1:>4}    "
                    f"{offset_x+dx:>8.3f}{dy:>8.3f}{z:>8.3f}  1.00 90.00           {aname[0]:>2}"
                )
                idx += 1
        lines.append("TER")
        return lines, idx

    lines_a, next_idx = _chain_lines(n_target, "A", 0.0, 1)
    lines_b, _ = _chain_lines(n_binder, "B", 6.0, next_idx)
    return "\n".join(lines_a + lines_b + ["END"]) + "\n"


def test_binder_design_complex_validation_and_pipeline_run():
    mpnn = ProteinMPNNModel(ProteinMPNNConfig.from_preset("protein_mpnn_tiny"))
    esmfold = ESMFoldModel(ESMFoldConfig.from_preset("esmfold_tiny"))
    complex_pdb = _make_multichain_complex_pdb(n_target=5, n_binder=4)

    pipe = ProteinDesignPipeline(inverse_folding_model=mpnn, folding_model=esmfold)

    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = PipelineConfig(
            mode="binder",
            target_pdb=complex_pdb,
            target_chain="A",
            binder_chain="B",
            num_sequences=2,
            temperature=0.2,
            num_recycles=0,
            identity_threshold=0.8,
            max_selected=2,
            output_dir=tmpdir,
            seed=42,
        )
        res = pipe.run(cfg)
        assert res["mode"] == "binder"
        assert res["target_sequence"] == "AAAAA"
        assert len(res["candidates"]) == 2
        assert len(res["candidates"][0]["sequence"]) == 4
        assert res["candidates"][0]["mean_ipae"] is not None
        assert res["candidates"][0]["binder_plddt"] is not None
        assert "selected_candidates" in res
        assert os.path.isfile(res["exported"]["fasta"])
        assert os.path.isfile(res["exported"]["metrics"])

    # Test select_diverse_candidates filtering directly
    dummy_cands = [
        {"sequence": "AAAA", "mean_plddt": 0.9, "sc_rmsd": 1.0, "developability": {"passed": True}},
        {"sequence": "AAAA", "mean_plddt": 0.85, "sc_rmsd": 1.2, "developability": {"passed": True}},
        {"sequence": "WWWW", "mean_plddt": 0.4, "sc_rmsd": 5.0, "developability": {"passed": False}},
        {"sequence": "GGGG", "mean_plddt": 0.8, "sc_rmsd": 1.5, "developability": {"passed": True}},
    ]
    sel = select_diverse_candidates(
        dummy_cands,
        identity_threshold=0.8,
        min_plddt=0.7,
        max_sc_rmsd=2.0,
        require_developability=True,
    )
    assert [c["sequence"] for c in sel] == ["AAAA", "GGGG"]
