"""ProteinMPNN + Structure Metrics Quickstart in Keras-Bio.

Demonstrates:
1. Constructing / parsing a 3D protein backbone from PDB format
2. Designing sequences conditioned on 3D backbone geometry with ProteinMPNN
3. Fixing specific active-site residues and omitting unwanted amino acids
4. Scoring sequences and computing self-consistency geometry metrics (Kabsch, RMSD, TM-score)
"""

import keras
from keras import ops
import numpy as np

from keras_bio.design.protein_mpnn import ProteinMPNNConfig, ProteinMPNNModel
from keras_bio.structure.io import (
    ProteinStructure,
    extract_backbone_coords,
    pdb_to_protein,
    protein_to_pdb,
)
from keras_bio.structure.metrics import compute_rmsd, compute_tm_score

print(f"Running Keras with backend: {keras.backend.backend()}")

# 1. Build a small synthetic helical backbone PDB for offline quickstart
seq_len = 16
t = np.arange(seq_len, dtype=np.float32)
angle = t * np.deg2rad(100.0)
ca = np.stack([2.3 * np.cos(angle), 2.3 * np.sin(angle), 1.5 * t], axis=-1)

atom_pos = np.zeros((seq_len, 37, 3), dtype=np.float32)
atom_mask = np.zeros((seq_len, 37), dtype=np.float32)
atom_pos[:, 0, :] = ca + np.array([-1.2, -0.5, -0.4], dtype=np.float32)  # N
atom_pos[:, 1, :] = ca  # CA
atom_pos[:, 2, :] = ca + np.array([1.2, 0.4, 0.5], dtype=np.float32)  # C
atom_pos[:, 4, :] = ca + np.array([1.6, 1.3, 0.2], dtype=np.float32)  # O
atom_mask[:, [0, 1, 2, 4]] = 1.0

prot = ProteinStructure(
    aatype=np.arange(seq_len, dtype=np.int32) % 20,
    atom_positions=atom_pos,
    atom_mask=atom_mask,
    residue_index=np.arange(1, seq_len + 1, dtype=np.int32),
    b_factors=np.full((seq_len, 37), 90.0, dtype=np.float32),
    chain_tag="A",
)
pdb_str = protein_to_pdb(prot)

# 2. Parse PDB and run ProteinMPNN inverse folding
print("\n--- 1. PDB Parsing & Inverse Folding (ProteinMPNN) ---")
parsed = pdb_to_protein(pdb_str)
bb_coords, bb_mask = extract_backbone_coords(parsed)
print(f"Parsed backbone shape: {bb_coords.shape}, valid residues: {int(bb_mask.sum())}")

config = ProteinMPNNConfig.from_preset("protein_mpnn_tiny")
model = ProteinMPNNModel(config)

design = model.design_from_pdb(
    pdb_str,
    num_samples=3,
    temperature=0.1,
    fixed_positions=[0, 1],
    omit_aas="XC",
    seed=42,
)

print(f"Native sequence:   {design['native_sequence']}")
for i, (seq, score, rec) in enumerate(
    zip(design["sequences"], design["scores"], design["recovery"])
):
    print(f"Designed seq {i}:    {seq}  (NLL={score:.3f}, recovery={rec:.1%})")

# 3. Evaluate 3D alignment & structure metrics
print("\n--- 2. 3D Structure Alignment & Metrics ---")
noisy_ca = bb_coords[:, 1, :] + np.random.default_rng(0).normal(
    0.0, 0.3, size=(seq_len, 3)
).astype(np.float32)
rmsd = compute_rmsd(noisy_ca, bb_coords[:, 1, :], mask=bb_mask, align=True)
tm = compute_tm_score(noisy_ca, bb_coords[:, 1, :], mask=bb_mask)
print(f"C-alpha RMSD (scRMSD): {rmsd:.3f} A, TM-score: {tm:.3f}")
print("\nProteinMPNN quickstart completed successfully!")
