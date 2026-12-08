"""End-to-End De Novo Protein Design Quickstart in Keras-Bio.

Demonstrates the full pipeline using lightweight presets for fast offline execution:
1. De novo 3D backbone generation via SE(3) Frame Diffusion (`SE3FrameDiffusionModel`)
2. Inverse folding sequence design via `ProteinMPNNModel`
3. Forward structure validation via `ESMFoldModel` + `scRMSD` / `TM-score`
4. Sequence likelihood scoring (`compute_esm2_pll`) & biophysical developability filtering
"""

import keras
from keras import ops
import numpy as np

from keras_bio.design import (
    FrameDiffusionConfig,
    ProteinMPNNConfig,
    ProteinMPNNModel,
    SE3FrameDiffusionModel,
    compute_esm2_pll,
    filter_developability,
)
from keras_bio.protein.esm2 import ESM2Config, ESM2ForMaskedLM
from keras_bio.structure import (
    ESMFoldConfig,
    ESMFoldModel,
    compute_rmsd,
    compute_tm_score,
)

print(f"Running Keras with backend: {keras.backend.backend()}")

# 1. Generate a de novo 3D protein backbone (SE(3) Frame Diffusion)
print("\n--- 1. De Novo Backbone Generation (SE3FrameDiffusionModel) ---")
fd_model = SE3FrameDiffusionModel(FrameDiffusionConfig.from_preset("framediff_tiny"))
gen = fd_model.sample(length=12, num_samples=1, num_steps=4, seed=42)
target_bb = ops.convert_to_numpy(gen["backbone_coords"])[0]  # [12, 4, 3]
target_pdb = gen["pdbs"][0]
print(f"Generated de novo backbone shape: {target_bb.shape}")

# 2. Inverse fold the generated backbone into candidate amino acid sequences (ProteinMPNN)
print("\n--- 2. Inverse Folding (ProteinMPNNModel) ---")
mpnn = ProteinMPNNModel(ProteinMPNNConfig.from_preset("protein_mpnn_tiny"))
designs = mpnn.design_from_pdb(target_pdb, num_samples=2, temperature=0.1, seed=7)
for i, (seq, score) in enumerate(zip(designs["sequences"], designs["scores"])):
    print(f"Candidate {i}: {seq} (MPNN NLL={score:.3f})")

# 3. Re-fold top candidate with ESMFold & compute self-consistency scRMSD / TM-score
print("\n--- 3. Forward Folding Validation (ESMFoldModel + scRMSD / TM-score) ---")
esmfold = ESMFoldModel(ESMFoldConfig.from_preset("esmfold_tiny"))
top_seq = designs["sequences"][0]
fold_out = esmfold.infer(top_seq, num_recycles=0)
pred_ca = ops.convert_to_numpy(fold_out["atom37_positions"])[0, : len(top_seq), 1, :]
pred_plddt = float(np.mean(ops.convert_to_numpy(fold_out["plddt"])[0, : len(top_seq), 1]))
sc_rmsd = compute_rmsd(pred_ca, target_bb[:, 1, :], align=True)
sc_tm = compute_tm_score(pred_ca, target_bb[:, 1, :])
print(f"Top candidate scRMSD={sc_rmsd:.2f} A, scTM={sc_tm:.3f}, mean CA pLDDT={pred_plddt:.3f}")

# 4. Score with ESM-2 PLL and biophysical developability filters
print("\n--- 4. ESM-2 PLL & Biophysical Developability Filters ---")
esm2_mlm = ESM2ForMaskedLM(
    ESM2Config(vocab_size=33, hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64)
)
pll_res = compute_esm2_pll(top_seq, esm2_mlm, batch_size=6)
bio_res = filter_developability(top_seq)
print(f"ESM-2 pseudo-perplexity: {pll_res['pseudo_perplexity']:.2f}")
print(f"Developability passed: {bio_res['passed']} (pI={bio_res['properties']['isoelectric_point']:.2f}, GRAVY={bio_res['properties']['gravy']:.2f})")
print("\nEnd-to-end protein design pipeline completed successfully!")
