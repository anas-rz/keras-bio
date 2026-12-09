"""PDB and mmCIF structure parsing, serialization, and ligand/backbone extraction utilities.

Provides zero-dependency PDB and mmCIF (`.cif` / `.mmcif`) reading/writing for
single-chain and multi-chain protein structures plus non-polymer ligand,
cofactor, and metal-ion (`HETATM`) extraction for LigandMPNN, ProteinMPNN, and
ESMFold.
"""

from dataclasses import dataclass
import os
import shlex
from typing import Dict, List, Optional, Tuple, Union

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


# Complete 118-element periodic table symbol -> atomic number mapping (uppercase)
PERIODIC_SYMBOLS: Tuple[str, ...] = (
    "", "H", "HE", "LI", "BE", "B", "C", "N", "O", "F", "NE",
    "NA", "MG", "AL", "SI", "P", "S", "CL", "AR", "K", "CA",
    "SC", "TI", "V", "CR", "MN", "FE", "CO", "NI", "CU", "ZN",
    "GA", "GE", "AS", "SE", "BR", "KR", "RB", "SR", "Y", "ZR",
    "NB", "MO", "TC", "RU", "RH", "PD", "AG", "CD", "IN", "SN",
    "SB", "TE", "I", "XE", "CS", "BA", "LA", "CE", "PR", "ND",
    "PM", "SM", "EU", "GD", "TB", "DY", "HO", "ER", "TM", "YB",
    "LU", "HF", "TA", "W", "RE", "OS", "IR", "PT", "AU", "HG",
    "TL", "PB", "BI", "PO", "AT", "RN", "FR", "RA", "AC", "TH",
    "PA", "U", "NP", "PU", "AM", "CM", "BK", "CF", "ES", "FM",
    "MD", "NO", "LR", "RF", "DB", "SG", "BH", "HS", "MT", "DS",
    "RG", "CN", "NH", "FL", "MC", "LV", "TS", "OG",
)
ELEMENT_SYMBOL_TO_Z: Dict[str, int] = {
    sym: z for z, sym in enumerate(PERIODIC_SYMBOLS) if sym
}
WATER_RESNAMES = frozenset({"HOH", "WAT", "DOD", "H2O", "SOL"})


@dataclass
class LigandContext:
    """Non-polymer atomic context (ligands, substrates, cofactors, metal ions).

    Attributes:
        coords: `(M, 3)` float32 Cartesian coordinates in Angstroms.
        atomic_numbers: `(M,)` int32 periodic-table atomic numbers (`1..118`).
        elements: Tuple of element symbols (e.g. `"C"`, `"O"`, `"ZN"`, `"MG"`).
        atom_names: Tuple of PDB/mmCIF atom names (e.g. `"C1"`, `"ZN"`).
        res_names: Tuple of ligand residue names (e.g. `"ATP"`, `"HEM"`, `"ZN"`).
        chain_ids: Tuple of chain identifiers for each ligand atom.
    """

    coords: np.ndarray
    atomic_numbers: np.ndarray
    elements: Tuple[str, ...]
    atom_names: Tuple[str, ...]
    res_names: Tuple[str, ...]
    chain_ids: Tuple[str, ...]

    @property
    def num_atoms(self) -> int:
        return int(self.coords.shape[0])

    @classmethod
    def empty(cls) -> "LigandContext":
        return cls(
            coords=np.zeros((0, 3), dtype=np.float32),
            atomic_numbers=np.zeros((0,), dtype=np.int32),
            elements=(),
            atom_names=(),
            res_names=(),
            chain_ids=(),
        )


def _infer_element(element_field: str, atom_name: str) -> str:
    """Normalizes an element symbol from PDB/mmCIF fields."""
    el = "".join(ch for ch in element_field.strip().upper() if ch.isalpha())
    if el in ELEMENT_SYMBOL_TO_Z:
        return el
    cleaned = "".join(ch for ch in atom_name.strip().upper() if ch.isalpha())
    if len(cleaned) >= 2 and cleaned[:2] in ELEMENT_SYMBOL_TO_Z:
        return cleaned[:2]
    if cleaned and cleaned[0] in ELEMENT_SYMBOL_TO_Z:
        return cleaned[0]
    return "C"


def _is_mmcif_text(text: str) -> bool:
    for line in text.splitlines()[:50]:
        s = line.strip()
        if s.startswith("data_") or s.startswith("_atom_site."):
            return True
    return False


def _tokenize_cif_line(line: str) -> List[str]:
    """Tokenizes a single mmCIF data row preserving single/double-quoted fields."""
    if "'" not in line and '"' not in line:
        return line.split()
    try:
        return shlex.split(line, posix=True)
    except ValueError:
        return line.split()


def _iter_mmcif_atom_site_rows(cif_text: str):
    """Yields `(col_index_map, row_tokens)` for every row in the `_atom_site` loop."""
    lines = cif_text.splitlines()
    i = 0
    n = len(lines)
    while i < n:
        stripped = lines[i].strip()
        if stripped == "loop_":
            i += 1
            headers: List[str] = []
            while i < n and lines[i].strip().startswith("_"):
                headers.append(lines[i].strip())
                i += 1
            if headers and headers[0].startswith("_atom_site."):
                col_map = {h.split(".", 1)[1]: idx for idx, h in enumerate(headers)}
                ncols = len(headers)
                buf: List[str] = []
                while i < n:
                    ln = lines[i].strip()
                    if not ln or ln.startswith("#"):
                        if buf:
                            break
                        i += 1
                        continue
                    if ln.startswith(("loop_", "_", "data_")):
                        break
                    toks = _tokenize_cif_line(ln)
                    buf.extend(toks)
                    while len(buf) >= ncols:
                        yield col_map, buf[:ncols]
                        buf = buf[ncols:]
                    i += 1
                return
            continue
        i += 1


def _get_cif_col(col_map: Dict[str, int], row: List[str], *candidates: str, default: str = "") -> str:
    for c in candidates:
        idx = col_map.get(c)
        if idx is not None and idx < len(row):
            val = row[idx]
            if val not in (".", "?"):
                return val
    return default


def parse_mmcif_chains(cif_str_or_path: str) -> Dict[str, ProteinStructure]:
    """Parses all protein chains from an mmCIF (`.cif`/`.mmcif`) string or file path.

    Handles standard RCSB PDB and AlphaFoldDB `_atom_site` loops, alternate
    conformations (keeps blank/`.`/`?`/`A`/`1`), insertion codes, multi-char
    chain IDs, >99,999 atoms, and multi-model files (reads model 1).
    """
    cif_text = _read_pdb_text(cif_str_or_path)
    chains_raw: Dict[str, Dict[Tuple[int, str], dict]] = {}
    first_model: Optional[str] = None

    for col_map, row in _iter_mmcif_atom_site_rows(cif_text):
        group_pdb = _get_cif_col(col_map, row, "group_PDB", default="ATOM")
        if group_pdb != "ATOM":
            continue

        model_num = _get_cif_col(col_map, row, "pdbx_PDB_model_num", default="1")
        if first_model is None:
            first_model = model_num
        elif model_num != first_model:
            continue

        alt_id = _get_cif_col(col_map, row, "label_alt_id", default="")
        if alt_id not in ("", "A", "1"):
            continue

        atom_name = _get_cif_col(col_map, row, "label_atom_id", "auth_atom_id")
        if atom_name not in rc.atom_order:
            continue

        res_name = _get_cif_col(col_map, row, "label_comp_id", "auth_comp_id")
        chain_id = _get_cif_col(col_map, row, "auth_asym_id", "label_asym_id", default="A")
        seq_str = _get_cif_col(col_map, row, "auth_seq_id", "label_seq_id")
        icode = _get_cif_col(col_map, row, "pdbx_PDB_ins_code", default="")

        try:
            res_seq = int(seq_str)
            x = float(_get_cif_col(col_map, row, "Cartn_x"))
            y = float(_get_cif_col(col_map, row, "Cartn_y"))
            z = float(_get_cif_col(col_map, row, "Cartn_z"))
        except (ValueError, TypeError):
            continue

        b_str = _get_cif_col(col_map, row, "B_iso_or_equiv", default="0.0")
        try:
            b_factor = float(b_str)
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
        if rec["mask"][atom_idx] == 0.0:
            rec["positions"][atom_idx] = [x, y, z]
            rec["mask"][atom_idx] = 1.0
            rec["b_factors"][atom_idx] = b_factor

    if not chains_raw:
        raise ValueError("No valid protein ATOM records found in mmCIF input.")

    result: Dict[str, ProteinStructure] = {}
    for cid, residues in chains_raw.items():
        records = list(residues.values())
        result[cid] = ProteinStructure(
            aatype=np.array([r["aatype"] for r in records], dtype=np.int32),
            atom_positions=np.stack([r["positions"] for r in records], axis=0),
            atom_mask=np.stack([r["mask"] for r in records], axis=0),
            residue_index=np.array([r["res_seq"] for r in records], dtype=np.int32),
            b_factors=np.stack([r["b_factors"] for r in records], axis=0),
            chain_tag=cid,
        )
    return result


def mmcif_to_protein(
    cif_str_or_path: str,
    chain_id: Optional[str] = None,
) -> ProteinStructure:
    """Parses a single chain from an mmCIF string or file path into `ProteinStructure`."""
    chains = parse_mmcif_chains(cif_str_or_path)
    if chain_id is None:
        return chains[next(iter(chains.keys()))]
    if chain_id not in chains:
        raise KeyError(
            f"Chain '{chain_id}' not found in mmCIF. Available chains: {list(chains.keys())}"
        )
    return chains[chain_id]


def load_mmcif(path: str, chain_id: Optional[str] = None) -> ProteinStructure:
    """Loads a `ProteinStructure` from a `.cif` / `.mmcif` file path."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"mmCIF file not found: {path}")
    return mmcif_to_protein(path, chain_id=chain_id)


def protein_to_mmcif(
    prot: ProteinStructure,
    entry_id: str = "keras_bio",
    ligands: Optional[LigandContext] = None,
) -> str:
    """Serializes a `ProteinStructure` (and optional `LigandContext`) to mmCIF format."""
    lines = [
        f"data_{entry_id}",
        "#",
        f"_entry.id {entry_id}",
        "#",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_alt_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.label_entity_id",
        "_atom_site.label_seq_id",
        "_atom_site.pdbx_PDB_ins_code",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.occupancy",
        "_atom_site.B_iso_or_equiv",
        "_atom_site.auth_seq_id",
        "_atom_site.auth_comp_id",
        "_atom_site.auth_asym_id",
        "_atom_site.auth_atom_id",
        "_atom_site.pdbx_PDB_model_num",
    ]
    chain = prot.chain_tag or "A"
    atom_serial = 1
    restypes = rc.restypes_with_x

    for i in range(len(prot.aatype)):
        aa_1 = restypes[int(prot.aatype[i])] if 0 <= int(prot.aatype[i]) < len(restypes) else "X"
        res_3 = rc.restype_1to3.get(aa_1, "UNK")
        res_idx = int(prot.residue_index[i])
        for atom_name, atom_idx in rc.atom_order.items():
            if prot.atom_mask[i, atom_idx] < 0.5:
                continue
            x, y, z = prot.atom_positions[i, atom_idx]
            bf = float(prot.b_factors[i, atom_idx]) if prot.b_factors is not None else 0.0
            elem = atom_name[0]
            lines.append(
                f"ATOM {atom_serial} {elem} {atom_name} . {res_3} {chain} 1 {i + 1} ? "
                f"{x:.3f} {y:.3f} {z:.3f} 1.00 {bf:.2f} {res_idx} {res_3} {chain} {atom_name} 1"
            )
            atom_serial += 1

    if ligands is not None and ligands.num_atoms > 0:
        for j in range(ligands.num_atoms):
            x, y, z = ligands.coords[j]
            el = ligands.elements[j]
            aname = ligands.atom_names[j]
            rname = ligands.res_names[j]
            lchain = ligands.chain_ids[j] or "Z"
            lines.append(
                f"HETATM {atom_serial} {el} {aname} . {rname} {lchain} 2 . ? "
                f"{x:.3f} {y:.3f} {z:.3f} 1.00 0.00 1 {rname} {lchain} {aname} 1"
            )
            atom_serial += 1

    lines.append("#")
    return "\n".join(lines) + "\n"


def save_mmcif(
    prot: ProteinStructure,
    path: str,
    entry_id: str = "keras_bio",
    ligands: Optional[LigandContext] = None,
) -> None:
    """Writes a `ProteinStructure` (and optional ligands) to a `.cif` / `.mmcif` file."""
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(protein_to_mmcif(prot, entry_id=entry_id, ligands=ligands))


def extract_ligands_from_pdb(
    pdb_str_or_path: str,
    exclude_waters: bool = True,
    exclude_hydrogens: bool = True,
) -> LigandContext:
    """Extracts non-polymer ligand, cofactor, and metal-ion `HETATM` atoms from PDB."""
    pdb_text = _read_pdb_text(pdb_str_or_path)
    coords: List[List[float]] = []
    zs: List[int] = []
    elements: List[str] = []
    atom_names: List[str] = []
    res_names: List[str] = []
    chain_ids: List[str] = []
    in_model = False

    for line in pdb_text.splitlines():
        if line.startswith("MODEL"):
            if in_model:
                break
            in_model = True
            continue
        if line.startswith("ENDMDL"):
            break
        if not line.startswith("HETATM") or len(line) < 54:
            continue

        alt_loc = line[16].strip()
        if alt_loc not in ("", "A", "1"):
            continue

        res_name = line[17:20].strip().upper()
        if exclude_waters and res_name in WATER_RESNAMES:
            continue

        atom_name = line[12:16].strip()
        el_field = line[76:78].strip() if len(line) >= 78 else ""
        elem = _infer_element(el_field, atom_name)
        if exclude_hydrogens and elem in ("H", "D"):
            continue

        try:
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
        except ValueError:
            continue

        coords.append([x, y, z])
        zs.append(ELEMENT_SYMBOL_TO_Z.get(elem, 6))
        elements.append(elem)
        atom_names.append(atom_name)
        res_names.append(res_name)
        chain_ids.append(line[21].strip() or "Z")

    if not coords:
        return LigandContext.empty()
    return LigandContext(
        coords=np.asarray(coords, dtype=np.float32),
        atomic_numbers=np.asarray(zs, dtype=np.int32),
        elements=tuple(elements),
        atom_names=tuple(atom_names),
        res_names=tuple(res_names),
        chain_ids=tuple(chain_ids),
    )


def extract_ligands_from_mmcif(
    cif_str_or_path: str,
    exclude_waters: bool = True,
    exclude_hydrogens: bool = True,
) -> LigandContext:
    """Extracts non-polymer ligand, cofactor, and metal-ion `HETATM` atoms from mmCIF."""
    cif_text = _read_pdb_text(cif_str_or_path)
    coords: List[List[float]] = []
    zs: List[int] = []
    elements: List[str] = []
    atom_names: List[str] = []
    res_names: List[str] = []
    chain_ids: List[str] = []
    first_model: Optional[str] = None

    for col_map, row in _iter_mmcif_atom_site_rows(cif_text):
        group_pdb = _get_cif_col(col_map, row, "group_PDB", default="ATOM")
        if group_pdb != "HETATM":
            continue

        model_num = _get_cif_col(col_map, row, "pdbx_PDB_model_num", default="1")
        if first_model is None:
            first_model = model_num
        elif model_num != first_model:
            continue

        alt_id = _get_cif_col(col_map, row, "label_alt_id", default="")
        if alt_id not in ("", "A", "1"):
            continue

        res_name = _get_cif_col(col_map, row, "label_comp_id", "auth_comp_id").upper()
        if exclude_waters and res_name in WATER_RESNAMES:
            continue

        atom_name = _get_cif_col(col_map, row, "label_atom_id", "auth_atom_id")
        type_sym = _get_cif_col(col_map, row, "type_symbol")
        elem = _infer_element(type_sym, atom_name)
        if exclude_hydrogens and elem in ("H", "D"):
            continue

        try:
            x = float(_get_cif_col(col_map, row, "Cartn_x"))
            y = float(_get_cif_col(col_map, row, "Cartn_y"))
            z = float(_get_cif_col(col_map, row, "Cartn_z"))
        except (ValueError, TypeError):
            continue

        chain_id = _get_cif_col(col_map, row, "auth_asym_id", "label_asym_id", default="Z")
        coords.append([x, y, z])
        zs.append(ELEMENT_SYMBOL_TO_Z.get(elem, 6))
        elements.append(elem)
        atom_names.append(atom_name)
        res_names.append(res_name)
        chain_ids.append(chain_id)

    if not coords:
        return LigandContext.empty()
    return LigandContext(
        coords=np.asarray(coords, dtype=np.float32),
        atomic_numbers=np.asarray(zs, dtype=np.int32),
        elements=tuple(elements),
        atom_names=tuple(atom_names),
        res_names=tuple(res_names),
        chain_ids=tuple(chain_ids),
    )


def load_structure(path: str, chain_id: Optional[str] = None) -> ProteinStructure:
    """Loads a `ProteinStructure` from either a `.pdb` or `.cif`/`.mmcif` file."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Structure file not found: {path}")
    lower = path.lower()
    if lower.endswith((".cif", ".mmcif")):
        return mmcif_to_protein(path, chain_id=chain_id)
    text = _read_pdb_text(path)
    if _is_mmcif_text(text):
        return mmcif_to_protein(text, chain_id=chain_id)
    return pdb_to_protein(text, chain_id=chain_id)


def parse_structure_with_ligands(
    str_or_path: str,
    exclude_waters: bool = True,
    exclude_hydrogens: bool = True,
) -> Tuple[Dict[str, ProteinStructure], LigandContext]:
    """Auto-detects PDB or mmCIF and returns `(protein_chains_dict, LigandContext)`."""
    text = _read_pdb_text(str_or_path)
    if _is_mmcif_text(text):
        chains = parse_mmcif_chains(text)
        ligands = extract_ligands_from_mmcif(
            text, exclude_waters=exclude_waters, exclude_hydrogens=exclude_hydrogens
        )
        return chains, ligands
    chains = parse_pdb_chains(text)
    ligands = extract_ligands_from_pdb(
        text, exclude_waters=exclude_waters, exclude_hydrogens=exclude_hydrogens
    )
    return chains, ligands


__all__ = [
    "BACKBONE_ATOM_INDICES",
    "ELEMENT_SYMBOL_TO_Z",
    "LigandContext",
    "ProteinStructure",
    "protein_to_pdb",
    "parse_pdb_chains",
    "pdb_to_protein",
    "load_pdb",
    "save_pdb",
    "protein_to_mmcif",
    "parse_mmcif_chains",
    "mmcif_to_protein",
    "load_mmcif",
    "save_mmcif",
    "load_structure",
    "extract_ligands_from_pdb",
    "extract_ligands_from_mmcif",
    "parse_structure_with_ligands",
    "extract_backbone_coords",
    "protein_to_sequence",
]
