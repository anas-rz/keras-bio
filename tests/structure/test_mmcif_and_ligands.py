"""Tests for zero-dependency mmCIF parser/writer and HETATM ligand extraction."""

import os
import urllib.request

import numpy as np
import pytest

from keras_bio.structure.io import (
    ELEMENT_SYMBOL_TO_Z,
    LigandContext,
    ProteinStructure,
    extract_backbone_coords,
    extract_ligands_from_mmcif,
    extract_ligands_from_pdb,
    load_mmcif,
    load_structure,
    mmcif_to_protein,
    parse_mmcif_chains,
    parse_structure_with_ligands,
    protein_to_mmcif,
    protein_to_pdb,
    protein_to_sequence,
    save_mmcif,
    save_pdb,
)


def _make_synthetic_protein(length: int = 8, seed: int = 0) -> ProteinStructure:
    rng = np.random.default_rng(seed)
    aatype = np.arange(length, dtype=np.int32) % 20
    atom_positions = np.zeros((length, 37, 3), dtype=np.float32)
    atom_mask = np.zeros((length, 37), dtype=np.float32)
    # Populate N (0), CA (1), C (2), O (4), CB (3 for non-Gly)
    for i in range(length):
        base = np.array([i * 3.8, np.sin(i) * 1.5, np.cos(i) * 1.5], dtype=np.float32)
        atom_positions[i, 0] = base + np.array([-1.2, 0.4, 0.0], dtype=np.float32)
        atom_positions[i, 1] = base
        atom_positions[i, 2] = base + np.array([1.2, 0.3, 0.2], dtype=np.float32)
        atom_positions[i, 4] = base + np.array([1.6, 1.4, 0.2], dtype=np.float32)
        atom_mask[i, [0, 1, 2, 4]] = 1.0
        if aatype[i] != 7:  # GLY
            atom_positions[i, 3] = base + np.array([0.0, -1.2, 0.8], dtype=np.float32)
            atom_mask[i, 3] = 1.0
    residue_index = np.arange(10, 10 + length, dtype=np.int32)
    b_factors = np.zeros((length, 37), dtype=np.float32)
    b_factors[:, :5] = rng.uniform(50.0, 95.0, size=(length, 5)).astype(np.float32)
    return ProteinStructure(
        atom_positions=atom_positions,
        aatype=aatype,
        atom_mask=atom_mask,
        residue_index=residue_index,
        b_factors=b_factors,
        chain_tag="A",
    )


def test_mmcif_roundtrip_and_load_structure(tmp_path):
    """protein_to_mmcif -> save_mmcif -> load_mmcif/load_structure preserves geometry and metadata."""
    prot = _make_synthetic_protein(length=10, seed=42)
    prot.chain_tag = "B"
    lig = LigandContext(
        coords=np.array([[1.0, 2.0, 3.0], [2.5, 2.2, 3.1]], dtype=np.float32),
        atomic_numbers=np.array([30, 8], dtype=np.int32),
        elements=("ZN", "O"),
        atom_names=("ZN", "O1"),
        res_names=("ZN", "LIG"),
        chain_ids=("Z", "Z"),
    )
    cif_text = protein_to_mmcif(prot, entry_id="TEST_PROT", ligands=lig)
    assert "data_TEST_PROT" in cif_text
    assert "_atom_site.Cartn_x" in cif_text

    cif_path = str(tmp_path / "test_prot.cif")
    save_mmcif(prot, cif_path, entry_id="TEST_PROT", ligands=lig)

    loaded_cif = load_mmcif(cif_path, chain_id="B")
    loaded_auto = load_structure(cif_path, chain_id="B")
    _, loaded_lig = parse_structure_with_ligands(cif_path)
    assert protein_to_sequence(loaded_cif) == protein_to_sequence(prot)
    assert protein_to_sequence(loaded_auto) == protein_to_sequence(prot)
    np.testing.assert_array_equal(loaded_cif.aatype, prot.aatype)
    np.testing.assert_array_equal(loaded_cif.residue_index, prot.residue_index)
    np.testing.assert_array_equal(loaded_cif.atom_mask, prot.atom_mask)
    np.testing.assert_allclose(loaded_cif.atom_positions, prot.atom_positions, atol=1e-3)
    np.testing.assert_allclose(
        loaded_cif.b_factors * loaded_cif.atom_mask,
        prot.b_factors * prot.atom_mask,
        atol=1e-2,
    )
    assert loaded_lig.num_atoms == 2
    assert loaded_lig.elements == ("ZN", "O")
    np.testing.assert_allclose(loaded_lig.coords, lig.coords, atol=1e-3)

    # Also test load_structure auto-detection on PDB
    pdb_path = str(tmp_path / "test_prot.pdb")
    save_pdb(prot, pdb_path)
    loaded_pdb = load_structure(pdb_path)
    assert protein_to_sequence(loaded_pdb) == protein_to_sequence(prot)
    np.testing.assert_allclose(loaded_pdb.atom_positions, prot.atom_positions, atol=1e-3)


def test_mmcif_complex_parsing_altloc_quotes_models_and_ligands():
    """Parses multi-chain mmCIF with altlocs, quoted atom names, models, metals, ligands, and waters."""
    cif_str = """data_SYNTH
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . ALA A 1 0.000 0.000 0.000 20.0 1 A 1
ATOM 2 C CA A ALA A 1 1.458 0.000 0.000 20.0 1 A 1
ATOM 3 C CA B ALA A 1 9.999 9.999 9.999 20.0 1 A 1
ATOM 4 C C . ALA A 1 2.009 1.420 0.000 20.0 1 A 1
ATOM 5 O O . ALA A 1 1.251 2.390 0.000 20.0 1 A 1
ATOM 6 N N . HIS B 1 5.000 0.000 0.000 25.0 5 B 1
ATOM 7 C CA . HIS B 1 6.458 0.000 0.000 25.0 5 B 1
ATOM 8 C C . HIS B 1 7.009 1.420 0.000 25.0 5 B 1
ATOM 9 O O . HIS B 1 6.251 2.390 0.000 25.0 5 B 1
HETATM 10 ZN ZN . ZN C . 3.500 1.000 0.500 15.0 101 C 1
HETATM 11 P PG . ATP D . 4.000 2.000 1.000 18.0 201 D 1
HETATM 12 O "O4'" . ATP D . 4.500 2.500 1.500 18.0 201 D 1
HETATM 13 H H1 . ATP D . 4.600 2.600 1.600 18.0 201 D 1
HETATM 14 O O . HOH E . 8.000 8.000 8.000 30.0 301 E 1
ATOM 15 N N . ALA A 1 99.000 99.000 99.000 20.0 1 A 2
#
"""
    chains, ligands = parse_structure_with_ligands(cif_str)
    assert set(chains.keys()) == {"A", "B"}
    assert protein_to_sequence(chains["A"]) == "A"
    assert protein_to_sequence(chains["B"]) == "H"
    # Verify altloc A was kept (not B = 9.999) and model 2 (99.0) was ignored
    np.testing.assert_allclose(chains["A"].atom_positions[0, 1], [1.458, 0.0, 0.0], atol=1e-4)
    np.testing.assert_allclose(chains["A"].atom_positions[0, 0], [0.0, 0.0, 0.0], atol=1e-4)

    # Waters (HOH) and hydrogens (H1) excluded by default
    assert ligands.num_atoms == 3
    assert ligands.elements == ("ZN", "P", "O")
    assert ligands.atom_names == ("ZN", "PG", "O4'")
    assert ligands.res_names == ("ZN", "ATP", "ATP")
    np.testing.assert_array_equal(
        ligands.atomic_numbers,
        [ELEMENT_SYMBOL_TO_Z["ZN"], ELEMENT_SYMBOL_TO_Z["P"], ELEMENT_SYMBOL_TO_Z["O"]],
    )

    # Including waters and hydrogens keeps all 5 HETATM entries
    all_ligs = extract_ligands_from_mmcif(
        cif_str, exclude_waters=False, exclude_hydrogens=False
    )
    assert all_ligs.num_atoms == 5


def test_pdb_ligand_extraction_and_empty_context():
    """extract_ligands_from_pdb extracts metals/small molecules and filters water/H."""
    prot = _make_synthetic_protein(length=4, seed=1)
    pdb_text = protein_to_pdb(prot).replace("END\n", "")
    pdb_with_lig = (
        pdb_text
        + "HETATM  100 ZN    ZN A 201       3.100   1.200  -0.500  1.00 12.00          ZN  \n"
        + "HETATM  101  C1  LIG A 202       4.200   1.500   0.300  1.00 14.00           C  \n"
        + "HETATM  102  O1  LIG A 202       5.000   2.000   0.600  1.00 14.00           O  \n"
        + "HETATM  103  H1  LIG A 202       4.100   1.400   1.300  1.00 14.00           H  \n"
        + "HETATM  104  O   HOH A 301       9.000   9.000   9.000  1.00 30.00           O  \n"
        + "END\n"
    )
    chains, ligands = parse_structure_with_ligands(pdb_with_lig)
    assert "A" in chains
    assert len(protein_to_sequence(chains["A"])) == 4
    assert ligands.num_atoms == 3
    assert ligands.elements == ("ZN", "C", "O")
    assert set(ligands.res_names) == {"ZN", "LIG"}
    np.testing.assert_array_equal(ligands.atomic_numbers, [30, 6, 8])

    # Empty ligand context when no HETATM records exist
    empty_lig = extract_ligands_from_pdb(protein_to_pdb(prot))
    assert empty_lig.num_atoms == 0
    assert empty_lig.coords.shape == (0, 3)
    assert LigandContext.empty().num_atoms == 0


def test_real_rcsb_mmcif_vs_pdb_equivalence():
    """Verifies exact backbone & ligand coordinate equivalence on real RCSB 3HTB & 1CA2."""
    cache_dir = os.path.expanduser("~/.keras/keras_bio/pdb_cache")
    os.makedirs(cache_dir, exist_ok=True)
    paths = {}
    try:
        for pdb_id, exts in [("3HTB", ("cif", "pdb")), ("1CA2", ("cif",))]:
            for ext in exts:
                p = os.path.join(cache_dir, f"{pdb_id}.{ext}")
                if not os.path.isfile(p):
                    urllib.request.urlretrieve(
                        f"https://files.rcsb.org/download/{pdb_id}.{ext}", p
                    )
                paths[f"{pdb_id}.{ext}"] = p
    except Exception as exc:
        pytest.skip(f"Skipping network-dependent RCSB mmCIF test: {exc}")

    chains_cif, lig_cif = parse_structure_with_ligands(paths["3HTB.cif"])
    chains_pdb, lig_pdb = parse_structure_with_ligands(paths["3HTB.pdb"])
    prot_cif, prot_pdb = chains_cif["A"], chains_pdb["A"]

    assert protein_to_sequence(prot_cif) == protein_to_sequence(prot_pdb)
    bb_cif, m_cif = extract_backbone_coords(prot_cif)
    bb_pdb, m_pdb = extract_backbone_coords(prot_pdb)
    np.testing.assert_array_equal(m_cif, m_pdb)
    np.testing.assert_allclose(bb_cif, bb_pdb, atol=1e-4)

    assert lig_cif.num_atoms == lig_pdb.num_atoms == 24
    assert set(lig_cif.res_names) == {"JZ4", "PO4", "BME"}
    np.testing.assert_allclose(lig_cif.coords, lig_pdb.coords, atol=1e-4)

    # Human Carbonic Anhydrase II (1CA2.cif): catalytic Zinc ion
    chains_ca2, lig_ca2 = parse_structure_with_ligands(paths["1CA2.cif"])
    assert len(protein_to_sequence(chains_ca2["A"])) == 256
    assert lig_ca2.num_atoms >= 1
    assert "ZN" in lig_ca2.elements
    assert 30 in lig_ca2.atomic_numbers
