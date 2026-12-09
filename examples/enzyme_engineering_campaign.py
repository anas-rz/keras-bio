"""Cradle-Style Multi-Round Enzyme & Protein Engineering Campaign Quickstart.

Demonstrates a complete Design-Build-Test-Learn (DBTL) workflow in Keras-Bio:
1. Define a protein-class profile (`EnzymeProfile`, `AntibodyProfile`, `BinderProfile`,
   or `GeneralProteinProfile`) with hard-locked active/catalytic residues
2. Round 0: Zero-shot multi-model diverse lead generation (ESM-2 + ProtT5 + ProGen2 + ProteinMPNN)
3. Record multi-objective wet-lab assay results (e.g. catalytic activity + thermostability)
4. Train multi-backend Keras 3 Deep Ensemble surrogate with k-fold CV diagnostics
5. Round 1: Active-learning Pareto + UCB evolutionary optimization -> 96-well plate CSV/FASTA/DNA export
"""

import os
import tempfile

import keras
import numpy as np

from keras_bio.design import (
    CampaignConfig,
    EnzymeProfile,
    ObjectiveSpec,
    ProteinEngineeringCampaign,
    ProteinMPNNConfig,
    ProteinMPNNModel,
)
from keras_bio.protein.esm2 import ESM2Config, ESM2ForMaskedLM
from keras_bio.protein.progen2 import ProGen2Config, ProGen2ForCausalLM
from keras_bio.protein.prot_t5 import ProtT5Config, ProtT5EncoderModel
from keras_bio.structure.io import ProteinStructure, protein_to_pdb

print(f"Running Keras with backend: {keras.backend.backend()}")

# 1. Construct a compact synthetic enzyme PDB (24 residues, catalytic triad at 5, 12, 18)
n_res = 24
t = np.arange(n_res, dtype=np.float32)
angle = t * np.deg2rad(100.0)
ca = np.stack([3.0 * np.cos(angle), 3.0 * np.sin(angle), 1.5 * t], axis=-1)
atom_pos = np.zeros((n_res, 37, 3), dtype=np.float32)
atom_mask = np.zeros((n_res, 37), dtype=np.float32)
atom_pos[:, 0, :] = ca + np.array([-1.2, -0.5, -0.4], dtype=np.float32)
atom_pos[:, 1, :] = ca
atom_pos[:, 2, :] = ca + np.array([1.2, 0.4, 0.5], dtype=np.float32)
atom_pos[:, 4, :] = ca + np.array([1.6, 1.3, 0.2], dtype=np.float32)
atom_mask[:, [0, 1, 2, 4]] = 1.0

enzyme_prot = ProteinStructure(
    aatype=np.array([12, 11, 16, 19, 6, 15, 0, 9, 11, 8, 17, 3, 10, 19, 1, 6, 16, 15, 4, 0, 11, 10, 6, 19], dtype=np.int32),
    atom_positions=atom_pos,
    atom_mask=atom_mask,
    residue_index=np.arange(1, n_res + 1, dtype=np.int32),
    b_factors=np.full((n_res, 37), 90.0, dtype=np.float32),
    chain_tag="A",
)
enzyme_pdb = protein_to_pdb(enzyme_prot)

# 2. Build EnzymeProfile locking catalytic residues (5, 12, 18) and targeting active-site shell
profile = EnzymeProfile.from_pdb(
    enzyme_pdb,
    catalytic_residues_1based=[5, 12, 18],
    name="DemoEnzyme",
    engineering_goal="activity",
    inner_radius=8.0,
    outer_radius=14.0,
    min_mutations=1,
    max_mutations=4,
    omit_aas="XC",
)
print(f"Enzyme WT ({len(profile.wildtype_sequence)} aa): {profile.wildtype_sequence}")
print(f"Locked catalytic indices (0-based): {profile.fixed_positions}")
print(f"Mutable active-site shell count: {len(profile.mutable_positions)}")

# 3. Initialize diverse model ensemble (lightweight presets for fast demo)
esm2 = ESM2ForMaskedLM(
    ESM2Config(vocab_size=33, hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64)
)
prott5 = ProtT5EncoderModel(
    ProtT5Config(vocab_size=128, d_model=32, d_kv=16, d_ff=64, num_layers=1, num_heads=2, relative_attention_num_buckets=8, relative_attention_max_distance=32)
)
progen2 = ProGen2ForCausalLM(ProGen2Config.from_preset("progen2_tiny"))
mpnn = ProteinMPNNModel(ProteinMPNNConfig.from_preset("protein_mpnn_tiny"))

# 4. Configure multi-objective Cradle-style DBTL campaign
config = CampaignConfig(
    objectives=[
        ObjectiveSpec("catalytic_activity", "maximize", weight=1.0),
        ObjectiveSpec("thermostability", "maximize", weight=1.0, threshold=58.0),
    ],
    library_size=8,
    proposal_pool_size=24,
    min_hamming_distance=1,
    exploration_fraction=0.25,
    acquisition_strategy="ucb",
    evo_generations=3,
    surrogate_members=3,
    surrogate_hidden_dim=32,
    surrogate_epochs=20,
    dna_host="ecoli",
    seed=42,
)

campaign = ProteinEngineeringCampaign(
    profile=profile,
    config=config,
    esm2_model=esm2,
    prott5_model=prott5,
    progen2_model=progen2,
    mpnn_model=mpnn,
)

# 5. Round 0: Zero-shot multi-model diverse lead generation
print("\n--- Round 0: Zero-Shot Multi-Model Lead Generation ---")
r0 = campaign.design_round(round_id=0)
print(f"Mode: {r0['mode']} | Selected: {r0['summary']['num_selected']} | Sources: {r0['summary']['sources']}")
for lead in r0["selected_leads"][:3]:
    print(f"  {lead['well_id']} {lead['variant_id']}: muts={':'.join(lead['mutations'])} pareto={lead['pareto_rank']} bucket={lead['selection_bucket']}")

# 6. Simulate wet-lab assay results for Round 0 & train Keras 3 Deep Ensemble surrogate
r0_seqs = [l["sequence"] for l in r0["selected_leads"]]
rng = np.random.default_rng(7)
r0_act = [1.0 + sum(0.8 for ch in s if ch in "RKFYW") + float(rng.normal(0, 0.1)) for s in r0_seqs]
r0_tm = [55.0 + sum(1.2 for ch in s if ch in "LVIA") + float(rng.normal(0, 0.2)) for s in r0_seqs]
campaign.record_assay_results(
    r0_seqs,
    {"catalytic_activity": r0_act, "thermostability": r0_tm},
    round_id=0,
)

# 7. Round 1: Active-learning Pareto + evolutionary lead generation
print("\n--- Round 1: Active-Learning Multi-Objective Lead Generation ---")
r1 = campaign.design_round(round_id=1)
print(f"Mode: {r1['mode']} | Surrogate CV: {r1['surrogate_report']['cv']}")
for lead in r1["selected_leads"][:3]:
    pm = lead["pred_mean"]
    ps = lead["pred_std"]
    print(
        f"  {lead['well_id']} {lead['variant_id']}: muts={':'.join(lead['mutations'])} "
        f"act={pm['catalytic_activity']:.2f}+/-{ps['catalytic_activity']:.2f} "
        f"tm={pm['thermostability']:.1f}+/-{ps['thermostability']:.1f}"
    )

with tempfile.TemporaryDirectory() as tmpdir:
    paths = campaign.export_round(r1, tmpdir)
    print(f"\nExported synthesis-ready plate library: {os.listdir(paths['output_dir'])}")

print("Cradle-style DBTL enzyme engineering campaign completed successfully!")
