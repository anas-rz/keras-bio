# 3D Structure, PDB & mmCIF I/O

`keras-bio` provides a zero-dependency protein & ligand structure pipeline to parse and serialize 3D atomic structures in both **PDB** (`.pdb`) and **mmCIF** (`.cif` / `.mmcif`) formats — including automatic extraction of non-polymer ligands, substrates, cofactors, and metal ions (`HETATM`).

## Coordinates & Atom Representations

Protein structures are represented using two complementary coordinate systems:

- **Atom14**: A compact representation where each residue contains up to 14 heavy atoms. Ideal for memory-efficient tensor transformations during the Structure Module iterations.
- **Atom37**: The full standard chemical representation containing all 37 distinct heavy atom types across natural amino acids.

---

## The ProteinStructure Object

```python
import numpy as np
from keras_bio.structure.esmfold import ProteinStructure, protein_to_pdb

# Construct a ProteinStructure data container
prot = ProteinStructure(
    aatype=np.array([0, 1, 2]),                  # Amino acid types (0=Ala, 1=Arg, 2=Asn)
    atom_positions=np.zeros((3, 37, 3)),         # 3D Cartesian coordinates in Angstroms
    atom_mask=np.ones((3, 37)),                  # Binary atom existence mask
    residue_index=np.array([1, 2, 3]),           # 1-based residue numbers
    b_factors=np.array([92.5, 88.0, 75.3]),      # pLDDT confidence scores (0..100)
    chain_tag="A",
)

# Convert to standard PDB text
pdb_string = protein_to_pdb(prot)
print(pdb_string)
```

---

## mmCIF I/O & Non-Polymer Ligand / Metal Extraction

Modern RCSB structures (and AlphaFold 3 / Boltz outputs) use **mmCIF** (`.cif`). Use `load_structure`, `save_mmcif`, and `parse_structure_with_ligands` to work seamlessly across `.cif` and `.pdb` files with zero external dependencies:

```python
from keras_bio.structure.io import (
    load_structure,
    parse_structure_with_ligands,
    save_mmcif,
)

# Auto-detects .cif/.mmcif or .pdb
prot = load_structure("3HTB.cif", chain_id="A")

# Extract all protein chains AND non-polymer ligands, cofactors & metal ions
chains, ligands = parse_structure_with_ligands("1CA2.cif")
print("Chains:", list(chains.keys()))
print("Ligands/metals:", ligands.elements, "Z =", ligands.atomic_numbers)

# Write protein + ligand complex back to valid mmCIF
save_mmcif(chains["A"], "output_complex.cif", entry_id="1CA2", ligands=ligands)
```

---

## Visualizing Predicted Structures

You can open the generated `.pdb` files in any molecular viewer:

- **PyMOL**: `pymol predicted_structure.pdb`
- **ChimeraX**: `chimerax predicted_structure.pdb`
- **Mol\*** / **NGL Viewer**: In Jupyter notebooks or web browsers

