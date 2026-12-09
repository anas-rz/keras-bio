"""Molecular graph featurization, 3D conformer I/O (XYZ/SDF), and medicinal chemistry descriptors.

Zero-dependency pure Python + NumPy implementation:
- `smiles_to_graph`: Parses SMILES into heavy-atom `MolecularGraph` (atom features,
  bond adjacency, edge features, ring membership, aromaticity).
- `parse_xyz` / `save_xyz` and `parse_sdf` / `save_sdf`: 3D conformer file I/O.
- `collate_molecular_graphs`: Batches variable-size graphs into padded tensors
  ready for multi-backend Keras 3 GNNs (`EGNN`, `SchNet`, `MPNN`).
- `compute_molecular_properties`, `check_lipinski_ro5`, `scan_structural_alerts`,
  `compute_morgan_fingerprint`, `tanimoto_similarity`: Drug-likeness (QED, Ro5,
  Veber, TPSA, cLogP), PAINS-style alerts, and circular fingerprint similarity.
"""

from dataclasses import dataclass, field
import hashlib
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Supported organic/medicinal-chemistry element vocabulary
ATOM_TYPES: Tuple[str, ...] = (
    "H",
    "B",
    "C",
    "N",
    "O",
    "F",
    "Si",
    "P",
    "S",
    "Cl",
    "Br",
    "I",
)
ELEMENT_TO_Z: Dict[str, int] = {
    "H": 1,
    "B": 5,
    "C": 6,
    "N": 7,
    "O": 8,
    "F": 9,
    "Na": 11,
    "Mg": 12,
    "Si": 14,
    "P": 15,
    "S": 16,
    "Cl": 17,
    "K": 19,
    "Ca": 20,
    "Br": 35,
    "I": 53,
}
Z_TO_ELEMENT: Dict[int, str] = {v: k for k, v in ELEMENT_TO_Z.items()}
ATOMIC_MASS: Dict[int, float] = {
    1: 1.008,
    5: 10.81,
    6: 12.011,
    7: 14.007,
    8: 15.999,
    9: 18.998,
    11: 22.990,
    12: 24.305,
    14: 28.085,
    15: 30.974,
    16: 32.06,
    17: 35.45,
    19: 39.098,
    20: 40.078,
    35: 79.904,
    53: 126.904,
}
DEFAULT_VALENCE: Dict[int, int] = {
    1: 1,
    5: 3,
    6: 4,
    7: 3,
    8: 2,
    9: 1,
    14: 4,
    15: 3,
    16: 2,
    17: 1,
    35: 1,
    53: 1,
}
ATOM_FEATURE_DIM: int = len(ATOM_TYPES) + 1 + 6  # element one-hot (+other) + 6 scalar props = 19
EDGE_FEATURE_DIM: int = 6  # [single, double, triple, aromatic, in_ring, conjugated]

_SMILES_TOKEN_RE = re.compile(
    r"(\[[^\]]+\]|Br|Cl|Si|Na|Mg|Ca|[BCNOPSFIBcnops]|=|#|:|-|\+|\\|/|\(|\)|\.|%\d\d|\d)"
)
_BRACKET_ATOM_RE = re.compile(
    r"^\[(?P<isotope>\d+)?(?P<symbol>[A-Z][a-z]?|[bcnops])(?P<chiral>@@?)?(?:H(?P<hcount>\d*))?(?P<charge>[+-]\d*|[+-]+)?(?::\d+)?\]$"
)

# Structural alerts (medicinal chemistry PAINS / reactive / toxicophore patterns)
STRUCTURAL_ALERTS: Dict[str, re.Pattern] = {
    "nitro_group": re.compile(r"\[N\+\]\(=O\)\[O-\]|N\(=O\)=O"),
    "acyl_halide": re.compile(r"C\(=O\)(?:Cl|Br|F)"),
    "peroxide": re.compile(r"OO"),
    "epoxide_or_aziridine": re.compile(r"C1O1|O1CC1|C1OC1|N1CC1"),
    "michael_acceptor": re.compile(r"C=CC\(=O\)|C\(=O\)C=C"),
    "hydrazine": re.compile(r"NN"),
    "polyhalogenated_carbon": re.compile(r"C\((?:Cl|Br)\)\((?:Cl|Br)\)(?:Cl|Br)"),
    "isocyanate_or_isothiocyanate": re.compile(r"N=C=O|N=C=S"),
}


@dataclass
class MolecularGraph:
    """Graph and optional 3D conformer representation of a molecule.

    Attributes:
        atomic_numbers: `(N,)` int32 atomic numbers.
        atom_features: `(N, ATOM_FEATURE_DIM)` float32 per-atom features.
        edge_index: `(2, E)` int32 directed edges (both directions for undirected bonds).
        edge_features: `(E, EDGE_FEATURE_DIM)` float32 per-edge bond features.
        coords: Optional `(N, 3)` float32 3D Cartesian coordinates in Angstroms.
        smiles: Optional SMILES string.
        name: Optional molecule identifier.
        properties: Optional dict of parsed SDF/metadata properties.
    """

    atomic_numbers: np.ndarray
    atom_features: np.ndarray
    edge_index: np.ndarray
    edge_features: np.ndarray
    coords: Optional[np.ndarray] = None
    smiles: Optional[str] = None
    name: Optional[str] = None
    properties: Dict[str, Any] = field(default_factory=dict)

    @property
    def num_atoms(self) -> int:
        return int(self.atomic_numbers.shape[0])

    @property
    def num_edges(self) -> int:
        return int(self.edge_index.shape[1])


def _parse_bracket_atom(token: str) -> Tuple[int, bool, int, Optional[int]]:
    """Returns (atomic_number, is_aromatic, formal_charge, explicit_h_count)."""
    m = _BRACKET_ATOM_RE.match(token)
    if not m:
        raise ValueError(f"Unsupported bracket atom token in SMILES: {token!r}")
    sym = m.group("symbol")
    is_aromatic = sym.islower()
    elem = sym.upper() if is_aromatic else sym
    z = ELEMENT_TO_Z.get(elem, 6)

    charge_str = m.group("charge")
    charge = 0
    if charge_str:
        if len(charge_str) > 1 and charge_str[1:].isdigit():
            sign = 1 if charge_str[0] == "+" else -1
            charge = sign * int(charge_str[1:])
        else:
            charge = charge_str.count("+") - charge_str.count("-")

    h_raw = m.group("hcount")
    if "H" in token[1 + len(sym) :]:
        explicit_h = int(h_raw) if h_raw else 1
    else:
        explicit_h = 0
    return z, is_aromatic, charge, explicit_h


def _find_ring_atoms_and_bonds(
    num_atoms: int, bonds: List[Tuple[int, int, float]]
) -> Tuple[set, set]:
    """Identifies atoms and edges belonging to at least one cycle via DFS biconnected check."""
    adj: List[List[int]] = [[] for _ in range(num_atoms)]
    for u, v, _ in bonds:
        adj[u].append(v)
        adj[v].append(u)

    ring_atoms: set = set()
    ring_edges: set = set()
    for u, v, _ in bonds:
        # An edge (u, v) is in a cycle iff u can reach v without traversing (u, v)
        visited = {u}
        stack = [n for n in adj[u] if n != v]
        in_cycle = False
        while stack:
            cur = stack.pop()
            if cur == v:
                in_cycle = True
                break
            if cur in visited:
                continue
            visited.add(cur)
            for nxt in adj[cur]:
                if nxt not in visited:
                    stack.append(nxt)
        if in_cycle:
            ring_atoms.add(u)
            ring_atoms.add(v)
            ring_edges.add((min(u, v), max(u, v)))
    return ring_atoms, ring_edges


def _build_atom_and_edge_features(
    atomic_numbers: List[int],
    aromatic_flags: List[bool],
    formal_charges: List[int],
    explicit_hs: List[Optional[int]],
    bonds: List[Tuple[int, int, float]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(atomic_numbers)
    ring_atoms, ring_edges = _find_ring_atoms_and_bonds(n, bonds)

    degree = [0] * n
    bond_order_sum = [0.0] * n
    for u, v, bo in bonds:
        degree[u] += 1
        degree[v] += 1
        bond_order_sum[u] += bo
        bond_order_sum[v] += bo

    atom_feats = np.zeros((n, ATOM_FEATURE_DIM), dtype=np.float32)
    h_counts = np.zeros(n, dtype=np.int32)
    atom_type_idx = {el: i for i, el in enumerate(ATOM_TYPES)}

    for i in range(n):
        z = atomic_numbers[i]
        el = Z_TO_ELEMENT.get(z, "OTHER")
        idx = atom_type_idx.get(el, len(ATOM_TYPES))
        atom_feats[i, idx] = 1.0

        if explicit_hs[i] is not None:
            nh = int(explicit_hs[i])
        else:
            val = DEFAULT_VALENCE.get(z, 0)
            used = int(round(bond_order_sum[i]))
            nh = max(0, val - used + (formal_charges[i] if z in (7, 8, 15, 16) else 0))
        h_counts[i] = nh

        offset = len(ATOM_TYPES) + 1
        atom_feats[i, offset + 0] = min(degree[i], 6) / 6.0
        atom_feats[i, offset + 1] = np.clip(formal_charges[i], -2, 2) / 2.0
        atom_feats[i, offset + 2] = 1.0 if aromatic_flags[i] else 0.0
        atom_feats[i, offset + 3] = min(nh, 4) / 4.0
        atom_feats[i, offset + 4] = 1.0 if i in ring_atoms else 0.0
        atom_feats[i, offset + 5] = ATOMIC_MASS.get(z, 12.0) / 100.0

    src: List[int] = []
    dst: List[int] = []
    e_feats: List[List[float]] = []
    for u, v, bo in bonds:
        is_ring = 1.0 if (min(u, v), max(u, v)) in ring_edges else 0.0
        is_arom = 1.0 if abs(bo - 1.5) < 1e-3 else 0.0
        is_conj = 1.0 if (is_arom > 0.5 or bo >= 2.0 or (aromatic_flags[u] and aromatic_flags[v])) else 0.0
        vec = [
            1.0 if abs(bo - 1.0) < 1e-3 else 0.0,
            1.0 if abs(bo - 2.0) < 1e-3 else 0.0,
            1.0 if abs(bo - 3.0) < 1e-3 else 0.0,
            is_arom,
            is_ring,
            is_conj,
        ]
        src.extend([u, v])
        dst.extend([v, u])
        e_feats.extend([vec, vec])

    edge_index = (
        np.array([src, dst], dtype=np.int32)
        if src
        else np.zeros((2, 0), dtype=np.int32)
    )
    edge_features = (
        np.array(e_feats, dtype=np.float32)
        if e_feats
        else np.zeros((0, EDGE_FEATURE_DIM), dtype=np.float32)
    )
    return atom_feats, edge_index, edge_features, h_counts


def smiles_to_graph(smiles: str, name: Optional[str] = None) -> MolecularGraph:
    """Parses a SMILES string into a `MolecularGraph` without RDKit.

    Supports organic elements, aromatic atoms, brackets with charges/explicit H,
    single/double/triple/aromatic bonds, branches, ring closures (`1`-`9`, `%10`-`%99`),
    and multi-component disconnected fragments (`.`).

    Args:
        smiles: Valid SMILES string.
        name: Optional molecule name.

    Returns:
        `MolecularGraph` instance with atom and bond features.

    Raises:
        ValueError: If SMILES has unbalanced parentheses/rings or no atoms.
    """
    s = smiles.strip()
    if not s:
        raise ValueError("Empty SMILES string.")

    tokens = _SMILES_TOKEN_RE.findall(s)
    if "".join(tokens) != s:
        raise ValueError(f"Unrecognized syntax in SMILES: {smiles!r}")

    atomic_numbers: List[int] = []
    aromatic_flags: List[bool] = []
    formal_charges: List[int] = []
    explicit_hs: List[Optional[int]] = []
    bonds: List[Tuple[int, int, float]] = []

    stack: List[Optional[int]] = []
    ring_open: Dict[str, Tuple[int, Optional[float]]] = {}
    prev_atom: Optional[int] = None
    pending_bond: Optional[float] = None

    bond_map = {"-": 1.0, "=": 2.0, "#": 3.0, ":": 1.5, "/": 1.0, "\\": 1.0}

    for tok in tokens:
        if tok == "(":
            if prev_atom is None:
                raise ValueError(f"Branch '(' with no preceding atom in SMILES: {smiles!r}")
            stack.append(prev_atom)
        elif tok == ")":
            if not stack:
                raise ValueError(f"Unmatched ')' in SMILES: {smiles!r}")
            prev_atom = stack.pop()
            pending_bond = None
        elif tok == ".":
            prev_atom = None
            pending_bond = None
        elif tok in bond_map:
            pending_bond = bond_map[tok]
        elif tok.isdigit() or tok.startswith("%"):
            if prev_atom is None:
                raise ValueError(f"Ring digit {tok!r} with no preceding atom in SMILES: {smiles!r}")
            if tok in ring_open:
                start_idx, start_bond = ring_open.pop(tok)
                if start_idx == prev_atom:
                    raise ValueError(f"Self-loop ring closure in SMILES: {smiles!r}")
                bo = pending_bond if pending_bond is not None else start_bond
                if bo is None:
                    bo = 1.5 if (aromatic_flags[start_idx] and aromatic_flags[prev_atom]) else 1.0
                bonds.append((start_idx, prev_atom, bo))
                pending_bond = None
            else:
                ring_open[tok] = (prev_atom, pending_bond)
                pending_bond = None
        elif tok == "+":
            raise ValueError(f"Bare '+' outside brackets in SMILES: {smiles!r}")
        else:
            if tok.startswith("["):
                z, is_arom, charge, exp_h = _parse_bracket_atom(tok)
            else:
                is_arom = tok.islower()
                elem = tok.upper() if is_arom else tok
                if elem not in ELEMENT_TO_Z:
                    raise ValueError(f"Unknown atom symbol {tok!r} in SMILES: {smiles!r}")
                z = ELEMENT_TO_Z[elem]
                charge = 0
                exp_h = None

            idx = len(atomic_numbers)
            atomic_numbers.append(z)
            aromatic_flags.append(is_arom)
            formal_charges.append(charge)
            explicit_hs.append(exp_h)

            if prev_atom is not None:
                bo = pending_bond
                if bo is None:
                    bo = 1.5 if (aromatic_flags[prev_atom] and is_arom) else 1.0
                bonds.append((prev_atom, idx, bo))
            prev_atom = idx
            pending_bond = None

    if stack:
        raise ValueError(f"Unclosed '(' in SMILES: {smiles!r}")
    if ring_open:
        raise ValueError(f"Unclosed ring closure(s) {list(ring_open.keys())} in SMILES: {smiles!r}")
    if not atomic_numbers:
        raise ValueError(f"No atoms parsed from SMILES: {smiles!r}")

    atom_feats, edge_index, edge_features, h_counts = _build_atom_and_edge_features(
        atomic_numbers, aromatic_flags, formal_charges, explicit_hs, bonds
    )
    return MolecularGraph(
        atomic_numbers=np.asarray(atomic_numbers, dtype=np.int32),
        atom_features=atom_feats,
        edge_index=edge_index,
        edge_features=edge_features,
        coords=None,
        smiles=s,
        name=name,
        properties={"implicit_h_counts": h_counts, "aromatic_flags": aromatic_flags, "bonds": bonds},
    )


def is_valid_smiles(smiles: str) -> bool:
    """Returns True if `smiles` parses cleanly into a valid molecular graph."""
    try:
        smiles_to_graph(smiles)
        return True
    except ValueError:
        return False


def parse_xyz(xyz_text: str, cutoff: float = 1.9) -> MolecularGraph:
    """Parses a 3D XYZ molecular conformer string into a `MolecularGraph`.

    Constructs covalent bond edges automatically between atom pairs within
    `cutoff` Angstroms (or covalent radii heuristic when hydrogen is involved).
    """
    lines = [ln.strip() for ln in xyz_text.strip().splitlines() if ln.strip()]
    if len(lines) < 3:
        raise ValueError("XYZ content must contain atom count, comment, and coordinates.")
    n_atoms = int(lines[0])
    comment = lines[1]
    atom_lines = lines[2 : 2 + n_atoms]
    if len(atom_lines) != n_atoms:
        raise ValueError(f"Expected {n_atoms} coordinate lines in XYZ, found {len(atom_lines)}.")

    atomic_numbers: List[int] = []
    coords = np.zeros((n_atoms, 3), dtype=np.float32)
    for i, ln in enumerate(atom_lines):
        parts = ln.split()
        sym = parts[0]
        z = ELEMENT_TO_Z.get(sym, int(sym) if sym.isdigit() else 6)
        atomic_numbers.append(z)
        coords[i] = [float(parts[1]), float(parts[2]), float(parts[3])]

    # Infer bonds from pairwise Euclidean distances
    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.sqrt(np.sum(diff**2, axis=-1))
    bonds: List[Tuple[int, int, float]] = []
    for i in range(n_atoms):
        for j in range(i + 1, n_atoms):
            max_d = 1.25 if (atomic_numbers[i] == 1 or atomic_numbers[j] == 1) else cutoff
            if 0.4 < dist[i, j] <= max_d:
                bonds.append((i, j, 1.0))

    atom_feats, edge_index, edge_features, _ = _build_atom_and_edge_features(
        atomic_numbers,
        [False] * n_atoms,
        [0] * n_atoms,
        [0] * n_atoms,
        bonds,
    )
    return MolecularGraph(
        atomic_numbers=np.asarray(atomic_numbers, dtype=np.int32),
        atom_features=atom_feats,
        edge_index=edge_index,
        edge_features=edge_features,
        coords=coords,
        name=comment,
    )


def save_xyz(graph: MolecularGraph) -> str:
    """Serializes a 3D `MolecularGraph` to XYZ string format."""
    if graph.coords is None:
        raise ValueError("MolecularGraph has no 3D coords to export as XYZ.")
    lines = [str(graph.num_atoms), graph.name or graph.smiles or "keras-bio molecule"]
    for z, xyz in zip(graph.atomic_numbers, graph.coords):
        sym = Z_TO_ELEMENT.get(int(z), "C")
        lines.append(f"{sym:2s} {xyz[0]:12.6f} {xyz[1]:12.6f} {xyz[2]:12.6f}")
    return "\n".join(lines) + "\n"


def parse_sdf(sdf_text: str) -> List[MolecularGraph]:
    """Parses one or more V2000 SDF/MOL molecule records into `MolecularGraph` objects."""
    records = [r for r in sdf_text.split("$$$$") if r.strip()]
    graphs: List[MolecularGraph] = []

    for rec in records:
        lines = rec.lstrip("\r\n").splitlines()
        if len(lines) < 4:
            continue
        name = lines[0].strip()
        counts_line = lines[3]
        n_atoms = int(counts_line[0:3].strip())
        n_bonds = int(counts_line[3:6].strip())

        atomic_numbers: List[int] = []
        aromatic_flags: List[bool] = [False] * n_atoms
        formal_charges: List[int] = [0] * n_atoms
        coords = np.zeros((n_atoms, 3), dtype=np.float32)

        for i in range(n_atoms):
            ln = lines[4 + i]
            x = float(ln[0:10].strip())
            y = float(ln[10:20].strip())
            z_coord = float(ln[20:30].strip())
            sym = ln[31:34].strip()
            coords[i] = [x, y, z_coord]
            atomic_numbers.append(ELEMENT_TO_Z.get(sym, 6))

        bonds: List[Tuple[int, int, float]] = []
        bo_lookup = {1: 1.0, 2: 2.0, 3: 3.0, 4: 1.5}
        for b in range(n_bonds):
            ln = lines[4 + n_atoms + b]
            u = int(ln[0:3].strip()) - 1
            v = int(ln[3:6].strip()) - 1
            btype = int(ln[6:9].strip())
            bo = bo_lookup.get(btype, 1.0)
            if btype == 4:
                aromatic_flags[u] = True
                aromatic_flags[v] = True
            bonds.append((u, v, bo))

        # Parse M  CHG lines and SDF <PROP> blocks
        props: Dict[str, Any] = {}
        idx = 4 + n_atoms + n_bonds
        while idx < len(lines):
            ln = lines[idx].strip()
            if ln.startswith("M  CHG"):
                parts = ln.split()
                cnt = int(parts[2])
                for c in range(cnt):
                    a_idx = int(parts[3 + 2 * c]) - 1
                    chg = int(parts[4 + 2 * c])
                    if 0 <= a_idx < n_atoms:
                        formal_charges[a_idx] = chg
            elif ln.startswith("> <"):
                prop_name = ln.split("<", 1)[1].split(">", 1)[0].strip()
                val_lines = []
                idx += 1
                while idx < len(lines) and lines[idx].strip():
                    val_lines.append(lines[idx].strip())
                    idx += 1
                props[prop_name] = "\n".join(val_lines)
            idx += 1

        atom_feats, edge_index, edge_features, _ = _build_atom_and_edge_features(
            atomic_numbers,
            aromatic_flags,
            formal_charges,
            [None] * n_atoms,
            bonds,
        )
        graphs.append(
            MolecularGraph(
                atomic_numbers=np.asarray(atomic_numbers, dtype=np.int32),
                atom_features=atom_feats,
                edge_index=edge_index,
                edge_features=edge_features,
                coords=coords,
                name=name or None,
                properties=props,
            )
        )
    return graphs


def save_sdf(graphs: Sequence[MolecularGraph]) -> str:
    """Serializes one or more 3D `MolecularGraph` objects to V2000 SDF format."""
    blocks: List[str] = []
    for g in graphs:
        coords = g.coords if g.coords is not None else np.zeros((g.num_atoms, 3), dtype=np.float32)
        # Extract unique undirected bonds
        seen = set()
        undirected = []
        for e in range(g.num_edges):
            u, v = int(g.edge_index[0, e]), int(g.edge_index[1, e])
            key = (min(u, v), max(u, v))
            if key in seen:
                continue
            seen.add(key)
            ef = g.edge_features[e]
            btype = 4 if ef[3] > 0.5 else (3 if ef[2] > 0.5 else (2 if ef[1] > 0.5 else 1))
            undirected.append((u + 1, v + 1, btype))

        lines = [
            g.name or g.smiles or "keras-bio",
            "  keras-bio 3D",
            "",
            f"{g.num_atoms:3d}{len(undirected):3d}  0  0  0  0  0  0  0  0999 V2000",
        ]
        for z, xyz in zip(g.atomic_numbers, coords):
            sym = Z_TO_ELEMENT.get(int(z), "C")
            lines.append(
                f"{xyz[0]:10.4f}{xyz[1]:10.4f}{xyz[2]:10.4f} {sym:<3s} 0  0  0  0  0  0  0  0  0  0  0  0"
            )
        for u, v, btype in undirected:
            lines.append(f"{u:3d}{v:3d}{btype:3d}  0  0  0  0")
        lines.append("M  END")
        for k, val in g.properties.items():
            if isinstance(val, (str, int, float)):
                lines.append(f"> <{k}>")
                lines.append(str(val))
                lines.append("")
        lines.append("$$$$")
        blocks.append("\n".join(lines))
    return "\n".join(blocks) + "\n"


def collate_molecular_graphs(
    graphs: Sequence[MolecularGraph],
    max_atoms: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    """Pads a batch of `MolecularGraph` objects into dense multi-backend tensors.

    Returns a dict with:
        - `atom_features`: `(B, N_max, ATOM_FEATURE_DIM)` float32
        - `atomic_numbers`: `(B, N_max)` int32
        - `node_mask`: `(B, N_max)` float32 (`1.0` for real atoms, `0.0` for padding)
        - `adjacency`: `(B, N_max, N_max)` float32 binary bond adjacency
        - `edge_features`: `(B, N_max, N_max, EDGE_FEATURE_DIM)` float32 dense edge features
        - `coords`: `(B, N_max, 3)` float32 (zeros if a graph has no 3D coordinates)
    """
    b = len(graphs)
    n_max = max_atoms if max_atoms is not None else max(g.num_atoms for g in graphs)
    atom_dim = graphs[0].atom_features.shape[-1]
    edge_dim = graphs[0].edge_features.shape[-1] if graphs[0].edge_features.ndim == 2 else EDGE_FEATURE_DIM

    atom_features = np.zeros((b, n_max, atom_dim), dtype=np.float32)
    atomic_numbers = np.zeros((b, n_max), dtype=np.int32)
    node_mask = np.zeros((b, n_max), dtype=np.float32)
    adjacency = np.zeros((b, n_max, n_max), dtype=np.float32)
    edge_features = np.zeros((b, n_max, n_max, edge_dim), dtype=np.float32)
    coords = np.zeros((b, n_max, 3), dtype=np.float32)

    for i, g in enumerate(graphs):
        n = min(g.num_atoms, n_max)
        atom_features[i, :n] = g.atom_features[:n]
        atomic_numbers[i, :n] = g.atomic_numbers[:n]
        node_mask[i, :n] = 1.0
        if g.coords is not None:
            coords[i, :n] = g.coords[:n]
        for e in range(g.num_edges):
            u, v = int(g.edge_index[0, e]), int(g.edge_index[1, e])
            if u < n and v < n:
                adjacency[i, u, v] = 1.0
                edge_features[i, u, v] = g.edge_features[e]

    return {
        "atom_features": atom_features,
        "atomic_numbers": atomic_numbers,
        "node_mask": node_mask,
        "adjacency": adjacency,
        "edge_features": edge_features,
        "coords": coords,
    }


def _ads_desirability(x: float, a: float, b: float, c: float, d: float, e: float, f: float, dmax: float) -> float:
    """Asymmetric double sigmoidal (ADS) desirability curve from Bickerton et al. (QED)."""
    exp1 = math.exp(-(x - c + d / 2.0) / e)
    exp2 = math.exp(-(x - c - d / 2.0) / f)
    val = a + (b / (1.0 + exp1)) * (1.0 - 1.0 / (1.0 + exp2))
    return max(1e-6, min(1.0, val / dmax))


def scan_structural_alerts(smiles: str) -> List[str]:
    """Scans a SMILES string for medicinal chemistry PAINS / reactive alerts."""
    alerts: List[str] = []
    for name, pattern in STRUCTURAL_ALERTS.items():
        if pattern.search(smiles):
            alerts.append(name)
    return alerts


def compute_molecular_properties(smiles: str) -> Dict[str, Any]:
    """Computes medicinal chemistry physicochemical properties directly from SMILES.

    Returns:
        Dict with `mw`, `heavy_atoms`, `hbd`, `hba`, `tpsa`, `clogp`,
        `rotatable_bonds`, `num_rings`, `aromatic_atoms`, `fraction_csp3`,
        `qed`, `lipinski_violations`, `passes_ro5`, `passes_veber`,
        `structural_alerts`, and `num_alerts`.
    """
    g = smiles_to_graph(smiles)
    n = g.num_atoms
    z_arr = g.atomic_numbers
    h_counts = g.properties.get("implicit_h_counts", np.zeros(n, dtype=np.int32))
    arom_flags = g.properties.get("aromatic_flags", [False] * n)
    bonds = g.properties.get("bonds", [])

    # Molecular weight (heavy atoms + implicit hydrogens)
    mw = float(
        sum(ATOMIC_MASS.get(int(z), 12.011) for z in z_arr)
        + np.sum(h_counts) * ATOMIC_MASS[1]
    )
    heavy_atoms = int(np.sum(z_arr > 1))

    # H-bond donors (N-H, O-H) and acceptors (N, O)
    hbd = int(
        sum(int(h_counts[i]) for i in range(n) if z_arr[i] in (7, 8) and h_counts[i] > 0)
    )
    hba = int(sum(1 for z in z_arr if z in (7, 8)))

    # Topological Polar Surface Area (Ertl approximation per N/O/S atom)
    tpsa = 0.0
    for i in range(n):
        z = int(z_arr[i])
        nh = int(h_counts[i])
        if z == 8:
            tpsa += 20.23 if nh > 0 else (17.07 if not arom_flags[i] else 13.14)
        elif z == 7:
            if arom_flags[i]:
                tpsa += 15.79 if nh > 0 else 12.89
            else:
                tpsa += 26.02 if nh >= 2 else (12.03 if nh == 1 else 3.24)

    # Atom-additive cLogP estimate (Wildman-Crippen inspired)
    clogp = 0.0
    for i in range(n):
        z = int(z_arr[i])
        nh = int(h_counts[i])
        if z == 6:
            clogp += 0.30 if arom_flags[i] else (0.14 + 0.12 * nh)
        elif z == 7:
            clogp += -0.55 if not arom_flags[i] else -0.32
        elif z == 8:
            clogp += -0.68 if nh > 0 else -0.30
        elif z == 9:
            clogp += 0.42
        elif z == 17:
            clogp += 0.69
        elif z == 35:
            clogp += 0.85
        elif z == 53:
            clogp += 1.05
        elif z == 16:
            clogp += 0.64
        elif z == 15:
            clogp += 0.20

    # Ring count via Euler's formula (E - V + C)
    adj: List[List[int]] = [[] for _ in range(n)]
    for u, v, _ in bonds:
        adj[u].append(v)
        adj[v].append(u)
    visited = set()
    components = 0
    for i in range(n):
        if i not in visited:
            components += 1
            stack = [i]
            while stack:
                cur = stack.pop()
                if cur not in visited:
                    visited.add(cur)
                    stack.extend(adj[cur])
    num_rings = max(0, len(bonds) - n + components)

    # Rotatable bonds: non-ring single bonds between non-terminal heavy atoms
    _, ring_edges = _find_ring_atoms_and_bonds(n, bonds)
    rotatable = 0
    for u, v, bo in bonds:
        if (
            abs(bo - 1.0) < 1e-3
            and (min(u, v), max(u, v)) not in ring_edges
            and len(adj[u]) > 1
            and len(adj[v]) > 1
        ):
            rotatable += 1

    aromatic_atoms = int(sum(1 for a in arom_flags if a))
    n_carbons = int(np.sum(z_arr == 6))
    sp3_carbons = sum(
        1
        for i in range(n)
        if z_arr[i] == 6
        and not arom_flags[i]
        and all(abs(bo - 1.0) < 1e-3 for u, v, bo in bonds if u == i or v == i)
    )
    fraction_csp3 = float(sp3_carbons / max(1, n_carbons))

    alerts = scan_structural_alerts(smiles)

    # Bickerton QED desirability weighted geometric mean
    d_mw = _ads_desirability(mw, 2.817, 392.575, 290.749, 2.420, 49.223, 65.371, 104.981)
    d_logp = _ads_desirability(clogp, 3.173, 137.862, 2.535, 4.581, 0.823, 0.576, 131.319)
    d_hba = _ads_desirability(float(hba), 2.949, 160.461, 3.615, 4.436, 0.290, 1.301, 148.776)
    d_hbd = _ads_desirability(float(hbd), 1.619, 1010.051, 0.985, 0.0001, 0.714, 0.921, 258.163)
    d_psa = _ads_desirability(tpsa, 1.877, 1252.232, 62.908, 87.834, 12.020, 28.513, 1045.686)
    d_rotb = _ads_desirability(float(rotatable), 0.010, 272.412, 2.558, 1.566, 1.272, 2.758, 105.442)
    d_arom = _ads_desirability(float(aromatic_atoms) / 6.0, 3.218, 957.737, 2.275, 0.0001, 1.318, 0.376, 312.337)
    d_alerts = _ads_desirability(float(len(alerts)), 0.010, 1199.094, -0.090, 0.0001, 0.186, 0.875, 417.725)

    weights = [0.66, 0.46, 0.05, 0.61, 0.06, 0.65, 0.48, 0.95]
    ds = [d_mw, d_logp, d_hba, d_hbd, d_psa, d_rotb, d_arom, d_alerts]
    qed = float(math.exp(sum(w * math.log(d) for w, d in zip(weights, ds)) / sum(weights)))

    ro5_violations = int(mw > 500.0) + int(clogp > 5.0) + int(hbd > 5) + int(hba > 10)
    passes_veber = bool(rotatable <= 10 and tpsa <= 140.0)

    return {
        "mw": round(mw, 3),
        "heavy_atoms": heavy_atoms,
        "hbd": hbd,
        "hba": hba,
        "tpsa": round(tpsa, 3),
        "clogp": round(clogp, 3),
        "rotatable_bonds": rotatable,
        "num_rings": num_rings,
        "aromatic_atoms": aromatic_atoms,
        "fraction_csp3": round(fraction_csp3, 4),
        "qed": round(qed, 4),
        "lipinski_violations": ro5_violations,
        "passes_ro5": ro5_violations <= 1,
        "passes_veber": passes_veber,
        "structural_alerts": alerts,
        "num_alerts": len(alerts),
    }


def check_lipinski_ro5(smiles: str) -> bool:
    """Returns True if molecule satisfies Lipinski's Rule of Five (<= 1 violation)."""
    return bool(compute_molecular_properties(smiles)["passes_ro5"])


def compute_morgan_fingerprint(
    smiles: str, radius: int = 2, n_bits: int = 1024
) -> np.ndarray:
    """Computes a binary circular Morgan/ECFP-like fingerprint purely in NumPy.

    Args:
        smiles: SMILES string.
        radius: Neighborhood radius (radius=2 corresponds to ECFP4).
        n_bits: Fingerprint bit vector length.

    Returns:
        Binary float32 array of shape `(n_bits,)`.
    """
    g = smiles_to_graph(smiles)
    n = g.num_atoms
    z_arr = g.atomic_numbers
    h_counts = g.properties.get("implicit_h_counts", np.zeros(n, dtype=np.int32))
    arom = g.properties.get("aromatic_flags", [False] * n)
    bonds = g.properties.get("bonds", [])

    adj: List[List[Tuple[int, int]]] = [[] for _ in range(n)]
    for u, v, bo in bonds:
        bo_code = int(round(bo * 2))
        adj[u].append((v, bo_code))
        adj[v].append((u, bo_code))

    def _hash_int(text: str) -> int:
        return int(hashlib.blake2b(text.encode("utf-8"), digest_size=8).hexdigest(), 16)

    fp = np.zeros(n_bits, dtype=np.float32)
    invariants = [
        _hash_int(f"0:{int(z_arr[i])}:{len(adj[i])}:{int(h_counts[i])}:{int(arom[i])}")
        for i in range(n)
    ]
    for inv in invariants:
        fp[inv % n_bits] = 1.0

    for r in range(1, radius + 1):
        new_inv = []
        for i in range(n):
            nbrs = sorted((bo_code, invariants[j]) for j, bo_code in adj[i])
            sig = f"{r}:{invariants[i]}:" + ",".join(f"{b}-{h}" for b, h in nbrs)
            hv = _hash_int(sig)
            new_inv.append(hv)
            fp[hv % n_bits] = 1.0
        invariants = new_inv

    return fp


def tanimoto_similarity(fp_a: np.ndarray, fp_b: np.ndarray) -> float:
    """Computes Tanimoto (Jaccard) similarity between two binary fingerprints."""
    a = np.asarray(fp_a, dtype=np.float32) > 0.5
    b = np.asarray(fp_b, dtype=np.float32) > 0.5
    union = float(np.sum(np.logical_or(a, b)))
    if union == 0.0:
        return 1.0
    return float(np.sum(np.logical_and(a, b)) / union)
