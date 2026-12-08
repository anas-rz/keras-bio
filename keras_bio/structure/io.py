"""PDB structure parsing, serialization, and backbone extraction utilities.

Provides zero-dependency PDB reading/writing for single-chain and multi-chain
protein structures, bridging external PDB files with keras-bio structure and
protein design models (ESMFold, ProteinMPNN, etc.).
"""

import os
from typing import Dict, Optional, Tuple, Union

import numpy as np

from keras_bio.structure.esmfold import residue_constants as rc
from keras_bio.structure.esmfold.pdb_utils import ProteinStructure, protein_to_pdb

# Atom37 indices for the 4 main-chain backbone atoms: N, CA, C, O
BACKBONE_ATOM_INDICES = (
    rc.atom_order["N"],
    rc.atom_order["CA"],
    rc.atom_order["C"],
    rc.atom_order["O"],
)


def _read_pdb_text(pdb_str_or_path: str) -> str:
    """Returns raw PDB text from either a file path or an inline PDB string."""
    if "\n" not in pdb_str_or_path and os.path.isfile(pdb_str_or_path):
        with open(pdb_str_or_path, "r", encoding="utf-8") as f:
            return f.read()
    return pdb_str_or_path


def parse_pdb_chains(pdb_str_or_path: str) -> Dict[str, ProteinStructure]:
    """Parses all protein chains from a PDB string or file path.

    Handles standard ATOM records, alternate conformations (keeps blank or 'A'),
    insertion codes, and multi-model PDBs (reads the first MODEL).

    Args:
        pdb_str_or_path: Raw PDB file content or path to a `.pdb` file.

    Returns:
        Dictionary mapping chain ID (e.g. `"A"`) to `ProteinStructure`.
    """
    pdb_text = _read_pdb_text(pdb_str_or_path)

    # chain_id -> ordered dict of (res_seq, icode) -> residue record
    chains_raw: Dict[str, Dict[Tuple[int, str], dict]] = {}
    in_model = False

    for line in pdb_text.splitlines():
        if line.startswith("MODEL"):
            if in_model:
                break
            in_model = True
            continue
        if line.startswith("ENDMDL"):
            break
        if not line.startswith("ATOM  "):
            continue
        if len(line) < 54:
            continue

        alt_loc = line[16].strip()
        if alt_loc not in ("", "A", "1"):
            continue

        atom_name = line[12:16].strip()
        if atom_name not in rc.atom_order:
            continue

        res_name = line[17:20].strip()
        chain_id = line[21].strip() or "A"
        try:
            res_seq = int(line[22:26].strip())
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
        except ValueError:
            continue

        icode = line[26].strip()
        b_factor = 0.0
        if len(line) >= 66:
            try:
                b_factor = float(line[60:66])
            except ValueError:
                b_factor = 0.0

        if chain_id not in chains_raw:
            chains_raw[chain_id] = {}

        res_key = (res_seq, icode)
        if res_key not in chains_raw[chain_id]:
            res_1 = rc.restype_3to1.get(res_name, "X")
            aa_idx = rc.restype_order_with_x.get(res_1, rc.restype_num)
            chains_raw[chain_id][res_key] = {
                "aatype": aa_idx,
                "res_seq": res_seq,
                "positions": np.zeros((rc.atom_type_num, 3), dtype=np.float32),
                "mask": np.zeros((rc.atom_type_num,), dtype=np.float32),
                "b_factors": np.zeros((rc.atom_type_num,), dtype=np.float32),
            }

        atom_idx = rc.atom_order[atom_name]
        rec = chains_raw[chain_id][res_key]
        # Only populate if not already set (respects first altLoc)
        if rec["mask"][atom_idx] == 0.0:
            rec["positions"][atom_idx] = [x, y, z]
            rec["mask"][atom_idx] = 1.0
            rec["b_factors"][atom_idx] = b_factor

    if not chains_raw:
        raise ValueError("No valid protein ATOM records found in PDB input.")

    result: Dict[str, ProteinStructure] = {}
    for cid, residues in chains_raw.items():
        records = list(residues.values())
        aatype = np.array([r["aatype"] for r in records], dtype=np.int32)
        atom_positions = np.stack([r["positions"] for r in records], axis=0)
        atom_mask = np.stack([r["mask"] for r in records], axis=0)
        residue_index = np.array([r["res_seq"] for r in records], dtype=np.int32)
        b_factors = np.stack([r["b_factors"] for r in records], axis=0)
        result[cid] = ProteinStructure(
            aatype=aatype,
            atom_positions=atom_positions,
            atom_mask=atom_mask,
            residue_index=residue_index,
            b_factors=b_factors,
            chain_tag=cid,
        )

    return result


def pdb_to_protein(
    pdb_str_or_path: str,
    chain_id: Optional[str] = None,
) -> ProteinStructure:
    """Parses a single chain from a PDB string or file path into `ProteinStructure`.

    Args:
        pdb_str_or_path: Raw PDB text or path to a `.pdb` file.
        chain_id: Specific chain identifier to extract. If `None`, returns the
            first chain encountered in the file.

    Returns:
        Parsed `ProteinStructure` instance.
    """
    chains = parse_pdb_chains(pdb_str_or_path)
    if chain_id is None:
        first_chain = next(iter(chains.keys()))
        return chains[first_chain]
    if chain_id not in chains:
        raise KeyError(
            f"Chain '{chain_id}' not found in PDB. Available chains: {list(chains.keys())}"
        )
    return chains[chain_id]


def load_pdb(path: str, chain_id: Optional[str] = None) -> ProteinStructure:
    """Loads a `ProteinStructure` from a `.pdb` file path."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"PDB file not found: {path}")
    return pdb_to_protein(path, chain_id=chain_id)


def save_pdb(prot: ProteinStructure, path: str) -> None:
    """Writes a `ProteinStructure` to a `.pdb` file."""
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(protein_to_pdb(prot))


def extract_backbone_coords(
    prot: ProteinStructure,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extracts `[N, CA, C, O]` backbone coordinates and residue validity mask.

    Args:
        prot: `ProteinStructure` instance.

    Returns:
        Tuple `(coords, mask)` where:
            - `coords`: float32 array of shape `[L, 4, 3]` for `(N, CA, C, O)`.
            - `mask`: float32 array of shape `[L]` with `1.0` where all 4 backbone
              atoms are present and finite, `0.0` otherwise.
    """
    idx = list(BACKBONE_ATOM_INDICES)
    coords = prot.atom_positions[:, idx, :].astype(np.float32)
    atom_present = prot.atom_mask[:, idx] > 0.5
    finite = np.all(np.isfinite(coords), axis=-1)
    mask = np.all(atom_present & finite, axis=-1).astype(np.float32)
    coords = np.where(mask[:, None, None] > 0.5, coords, 0.0).astype(np.float32)
    return coords, mask


def protein_to_sequence(prot: ProteinStructure) -> str:
    """Converts a `ProteinStructure`'s `aatype` indices to a 1-letter sequence string."""
    restypes = rc.restypes_with_x
    return "".join(
        restypes[int(i)] if 0 <= int(i) < len(restypes) else "X"
        for i in prot.aatype
    )


__all__ = [
    "BACKBONE_ATOM_INDICES",
    "ProteinStructure",
    "protein_to_pdb",
    "parse_pdb_chains",
    "pdb_to_protein",
    "load_pdb",
    "save_pdb",
    "extract_backbone_coords",
    "protein_to_sequence",
]
