"""Quickstart: LigandMPNN atomic-context inverse folding with mmCIF & HETATM ligands.

Demonstrates:
1. Writing & parsing an enzyme + catalytic metal (Zn2+) + substrate mmCIF complex.
2. Extracting nearest non-protein ligand/cofactor/metal atoms per residue (`select_ligand_context_for_backbone`).
3. Running multi-backend `LigandMPNNModel` sequence scoring & design directly on `.cif`.

Note: Runs offline with a compact `LigandMPNNConfig` for fast CI verification.
To use official pretrained `dauparas/LigandMPNN` weights on real RCSB mmCIF files
(e.g., `3HTB.cif` or `1CA2.cif`), replace the model line with:

    model = LigandMPNNModel.from_pt("ligandmpnn_v_32_010_25")
"""

import os
import tempfile

import keras
from keras import ops
import numpy as np

from keras_bio.design.ligand_mpnn import (
    LigandMPNNConfig,
    LigandMPNNModel,
    select_ligand_context_for_backbone,
)
from keras_bio.structure.io import (
    LigandContext,
    ProteinStructure,
    extract_backbone_coords,
    parse_structure_with_ligands,
    protein_to_sequence,
    save_mmcif,
)


def main():
    print(f"Running LigandMPNN + mmCIF quickstart on backend: {keras.backend.backend()}")

    # 1. Build a synthetic zinc-metalloprotease active site + substrate and write to mmCIF
    length = 16
    aatype = np.array([7, 0, 11, 8, 2, 8, 17, 10, 6, 8, 0, 15, 1, 9, 4, 19], dtype=np.int32)
    pos = np.zeros((length, 37, 3), dtype=np.float32)
    mask = np.zeros((length, 37), dtype=np.float32)
    for i in range(length):
        theta = i * 0.55
        ca = np.array([np.cos(theta) * 5.2, np.sin(theta) * 5.2, i * 1.4], dtype=np.float32)
        pos[i, 0] = ca + np.array([-1.2, 0.3, -0.2], dtype=np.float32)
        pos[i, 1] = ca
        pos[i, 2] = ca + np.array([1.2, 0.2, 0.3], dtype=np.float32)
        pos[i, 4] = ca + np.array([1.5, 1.3, 0.4], dtype=np.float32)
        mask[i, [0, 1, 2, 4]] = 1.0

    prot = ProteinStructure(
        aatype=aatype,
        atom_positions=pos,
        atom_mask=mask,
        residue_index=np.arange(1, length + 1, dtype=np.int32),
        b_factors=np.full((length, 37), 90.0, dtype=np.float32),
        chain_tag="A",
    )
    ligands = LigandContext(
        coords=np.array(
            [
                [0.0, 0.0, 7.0],   # Catalytic Zn2+
                [1.4, 0.6, 7.5],   # Substrate C1
                [2.2, 1.3, 7.9],   # Substrate O1
                [-1.1, 0.9, 6.7],  # Substrate N1
            ],
            dtype=np.float32,
        ),
        atomic_numbers=np.array([30, 6, 8, 7], dtype=np.int32),
        elements=("ZN", "C", "O", "N"),
        atom_names=("ZN", "C1", "O1", "N1"),
        res_names=("ZN", "SUB", "SUB", "SUB"),
        chain_ids=("B", "C", "C", "C"),
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        cif_path = os.path.join(tmpdir, "metalloenzyme.cif")
        save_mmcif(prot, cif_path, entry_id="METALLO_ENZ", ligands=ligands)

        # 2. Parse mmCIF back with automatic HETATM ligand/metal extraction
        chains, parsed_ligands = parse_structure_with_ligands(cif_path)
        chain_a = chains["A"]
        print(f"Parsed mmCIF chain A ({len(protein_to_sequence(chain_a))} aa): {protein_to_sequence(chain_a)}")
        print(
            f"Extracted {parsed_ligands.num_atoms} non-polymer atoms: "
            f"elements={parsed_ligands.elements}, res_names={sorted(set(parsed_ligands.res_names))}"
        )

        # 3. Select nearest ligand context atoms per residue
        X_bb, m_bb = extract_backbone_coords(chain_a)
        Y, Y_t, Y_m = select_ligand_context_for_backbone(
            X_bb, parsed_ligands.coords, parsed_ligands.atomic_numbers, atom_context_num=8
        )
        print(f"Per-residue ligand context tensors: Y={Y.shape}, Y_t={Y_t.shape}, Y_m={Y_m.shape}")

        # 4. Run LigandMPNN sequence design directly on the mmCIF complex
        cfg = LigandMPNNConfig(
            hidden_dim=32,
            node_features=32,
            edge_features=32,
            num_encoder_layers=2,
            num_decoder_layers=2,
            num_context_layers=2,
            k_neighbors=8,
            atom_context_num=8,
            dropout=0.0,
        )
        model = LigandMPNNModel(cfg)
        result = model.design_from_structure(
            cif_path,
            fixed_positions=[3, 5, 9],  # Lock catalytic Zn-coordinating His triad
            num_samples=2,
            temperature=0.2,
            seed=42,
        )
        for idx, (seq, score, rec) in enumerate(
            zip(result["sequences"], result["scores"], result["sequence_recovery"])
        ):
            print(f"Design {idx}: {seq} | NLL={score:.3f} | recovery={rec:.2%}")

        # Verify pure Keras ops conversion across backends
        out = model(
            {
                "X": X_bb[None],
                "S": np.zeros((1, length), dtype=np.int32),
                "mask": m_bb[None],
                "chain_M": np.ones((1, length), dtype=np.float32),
                "residue_idx": chain_a.residue_index[None].astype(np.int32),
                "chain_encoding_all": np.ones((1, length), dtype=np.int32),
                "Y": Y[None],
                "Y_t": Y_t[None],
                "Y_m": Y_m[None],
            },
            training=False,
        )
        lp = ops.convert_to_numpy(out["log_probs"])
        print("Log-probs shape:", lp.shape)


if __name__ == "__main__":
    main()
