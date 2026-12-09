"""3D protein structure alignment, quality, and design evaluation metrics.

Provides backend-agnostic geometric evaluation primitives for end-to-end protein
design: Kabsch rigid-body superposition, C-alpha / backbone RMSD (scRMSD),
TM-score, steric clash detection, and sequence recovery.
"""

from typing import Dict, Optional, Tuple, Union

from keras import ops
import numpy as np

from keras_bio.structure.esmfold import residue_constants as rc


def _as_numpy_float64(x) -> np.ndarray:
    """Converts a Keras tensor or array-like to a float64 NumPy array."""
    if isinstance(x, np.ndarray):
        return x.astype(np.float64, copy=False)
    try:
        arr = ops.convert_to_numpy(x)
    except Exception:
        arr = np.asarray(x)
    return np.asarray(arr, dtype=np.float64)


def _kabsch_single(
    mobile: np.ndarray,
    target: np.ndarray,
    weights: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Kabsch rigid alignment for a single pair of `[N, 3]` coordinate sets.

    Finds rotation `R` (`[3, 3]`, `det(R) == +1`) and translation `t` (`[3]`)
    minimizing weighted squared error `sum_i w_i || (mobile_i @ R.T + t) - target_i ||^2`.
    """
    n = mobile.shape[0]
    if weights is None:
        w = np.ones((n,), dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)

    w_sum = float(np.sum(w))
    if w_sum <= 1e-12:
        R = np.eye(3, dtype=np.float64)
        t = np.zeros((3,), dtype=np.float64)
        return mobile.copy(), R, t

    w_norm = w / w_sum
    mu_m = np.sum(mobile * w_norm[:, None], axis=0)
    mu_t = np.sum(target * w_norm[:, None], axis=0)

    p = mobile - mu_m[None, :]
    q = target - mu_t[None, :]

    # Covariance matrix H = P^T W Q
    H = (p * w_norm[:, None]).T @ q
    U, _, Vt = np.linalg.svd(H)

    # Ensure proper rotation (det(R) = +1, no reflection)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, -1.0 if d < 0.0 else 1.0])
    R = Vt.T @ D @ U.T
    t = mu_t - mu_m @ R.T
    aligned = mobile @ R.T + t[None, :]
    return aligned, R, t


def kabsch_align(
    mobile,
    target,
    mask=None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aligns `mobile` 3D coordinates onto `target` using the Kabsch algorithm.

    Supports both unbatched `[N, 3]` and batched `[B, N, 3]` coordinate arrays
    (NumPy arrays or Keras tensors from any backend).

    Args:
        mobile: Coordinates to align, shape `[N, 3]` or `[B, N, 3]`.
        target: Reference coordinates, shape `[N, 3]` or `[B, N, 3]`.
        mask: Optional binary/weight mask of shape `[N]` or `[B, N]`.

    Returns:
        Tuple `(aligned, rotation, translation)` as float32 NumPy arrays:
            - `aligned`: Aligned `mobile` coordinates matching input shape.
            - `rotation`: Rotation matrix `[3, 3]` or `[B, 3, 3]`.
            - `translation`: Translation vector `[3]` or `[B, 3]`.
    """
    m = _as_numpy_float64(mobile)
    t = _as_numpy_float64(target)
    if m.shape != t.shape:
        raise ValueError(f"Coordinate shapes must match, got {m.shape} and {t.shape}.")

    w = _as_numpy_float64(mask) if mask is not None else None

    if m.ndim == 2:
        aligned, R, tr = _kabsch_single(m, t, w)
        return aligned.astype(np.float32), R.astype(np.float32), tr.astype(np.float32)

    if m.ndim == 3:
        b = m.shape[0]
        aligned_list, R_list, tr_list = [], [], []
        for i in range(b):
            wi = w[i] if w is not None else None
            al, Ri, tri = _kabsch_single(m[i], t[i], wi)
            aligned_list.append(al)
            R_list.append(Ri)
            tr_list.append(tri)
        return (
            np.stack(aligned_list, axis=0).astype(np.float32),
            np.stack(R_list, axis=0).astype(np.float32),
            np.stack(tr_list, axis=0).astype(np.float32),
        )

    raise ValueError(f"Expected 2D [N, 3] or 3D [B, N, 3] coordinates, got shape {m.shape}.")


def compute_rmsd(
    coords_a,
    coords_b,
    mask=None,
    align: bool = True,
) -> Union[float, np.ndarray]:
    """Computes Root-Mean-Square Deviation (RMSD, in Angstroms) between two structures.

    Commonly used as C-alpha RMSD or self-consistency RMSD (`scRMSD`) between a
    target backbone and an ESMFold-refolded backbone.

    Args:
        coords_a: Coordinates of shape `[N, 3]` or `[B, N, 3]`.
        coords_b: Reference coordinates of shape `[N, 3]` or `[B, N, 3]`.
        mask: Optional binary mask of shape `[N]` or `[B, N]`.
        align: If `True`, performs Kabsch superposition before computing RMSD.

    Returns:
        Scalar float (for 2D inputs) or float32 array of shape `[B]` (for 3D inputs).
    """
    a = _as_numpy_float64(coords_a)
    b = _as_numpy_float64(coords_b)
    if a.shape != b.shape:
        raise ValueError(f"Coordinate shapes must match, got {a.shape} and {b.shape}.")

    w = _as_numpy_float64(mask) if mask is not None else None

    if align:
        a_aligned, _, _ = kabsch_align(a, b, mask=w)
        a = a_aligned.astype(np.float64)

    sq_diff = np.sum((a - b) ** 2, axis=-1)  # [N] or [B, N]

    if a.ndim == 2:
        if w is None:
            return float(np.sqrt(np.mean(sq_diff)))
        denom = max(float(np.sum(w)), 1e-12)
        return float(np.sqrt(np.sum(sq_diff * w) / denom))

    if a.ndim == 3:
        if w is None:
            return np.sqrt(np.mean(sq_diff, axis=-1)).astype(np.float32)
        denom = np.maximum(np.sum(w, axis=-1), 1e-12)
        return np.sqrt(np.sum(sq_diff * w, axis=-1) / denom).astype(np.float32)

    raise ValueError(f"Expected 2D or 3D coordinates, got shape {a.shape}.")


def _tm_d0(length: int) -> float:
    """Standard Zhang & Skolnick length-dependent TM-score scale d0."""
    if length <= 21:
        return 0.5
    return max(0.5, 1.24 * ((length - 15) ** (1.0 / 3.0)) - 1.8)


def _tm_score_single(
    mobile: np.ndarray,
    target: np.ndarray,
    mask: Optional[np.ndarray] = None,
    length_norm: Optional[int] = None,
) -> float:
    """Computes TM-score in `[0, 1]` using iterative Kabsch search."""
    if mask is not None:
        valid = np.asarray(mask, dtype=np.float64) > 0.5
        m = mobile[valid]
        t = target[valid]
    else:
        m = mobile
        t = target

    n = m.shape[0]
    if n == 0:
        return 0.0

    l_norm = int(length_norm) if length_norm is not None else n
    d0 = _tm_d0(l_norm)
    d0_sq = d0 * d0

    def _eval_tm(al: np.ndarray) -> float:
        d2 = np.sum((al - t) ** 2, axis=-1)
        return float(np.sum(1.0 / (1.0 + d2 / d0_sq)) / l_norm)

    best_tm = 0.0

    # Candidate initial fragment lengths (matching TM-score search heuristic)
    init_lens = [n]
    if n >= 16:
        init_lens.extend([n // 2, n // 4, 8])
    elif n >= 4:
        init_lens.append(max(4, n // 2))

    for frag_len in init_lens:
        frag_len = min(frag_len, n)
        step = max(1, frag_len // 2)
        starts = list(range(0, max(1, n - frag_len + 1), step))
        if (n - frag_len) not in starts:
            starts.append(n - frag_len)

        for start in starts:
            w = np.zeros((n,), dtype=np.float64)
            w[start : start + frag_len] = 1.0
            al, _, _ = _kabsch_single(m, t, w)
            score = _eval_tm(al)
            if score > best_tm:
                best_tm = score

            # Iterative refinement using TM-score distance weights
            for _ in range(3):
                d2 = np.sum((al - t) ** 2, axis=-1)
                w_iter = 1.0 / (1.0 + d2 / d0_sq)
                al, _, _ = _kabsch_single(m, t, w_iter)
                score = _eval_tm(al)
                if score > best_tm:
                    best_tm = score

    return float(min(1.0, max(0.0, best_tm)))


def compute_tm_score(
    coords_a,
    coords_b,
    mask=None,
    length_norm: Optional[int] = None,
) -> Union[float, np.ndarray]:
    """Computes the Zhang & Skolnick TM-score between two aligned residue sets.

    TM-score lies in `(0, 1]`, where `> 0.5` indicates the same fold and `1.0`
    indicates an exact structural match.

    Args:
        coords_a: C-alpha coordinates of shape `[N, 3]` or `[B, N, 3]`.
        coords_b: Reference C-alpha coordinates of shape `[N, 3]` or `[B, N, 3]`.
        mask: Optional binary residue mask of shape `[N]` or `[B, N]`.
        length_norm: Optional normalization length `L_target` (defaults to number
            of valid residues).

    Returns:
        Scalar float (for 2D inputs) or float32 array of shape `[B]` (for 3D inputs).
    """
    a = _as_numpy_float64(coords_a)
    b = _as_numpy_float64(coords_b)
    if a.shape != b.shape:
        raise ValueError(f"Coordinate shapes must match, got {a.shape} and {b.shape}.")

    w = _as_numpy_float64(mask) if mask is not None else None

    if a.ndim == 2:
        return _tm_score_single(a, b, w, length_norm=length_norm)

    if a.ndim == 3:
        scores = [
            _tm_score_single(
                a[i], b[i], w[i] if w is not None else None, length_norm=length_norm
            )
            for i in range(a.shape[0])
        ]
        return np.array(scores, dtype=np.float32)

    raise ValueError(f"Expected 2D or 3D coordinates, got shape {a.shape}.")


def compute_clash_score(
    atom_positions,
    atom_mask,
    tolerance: float = 0.4,
    min_seq_sep: int = 2,
) -> Dict[str, float]:
    """Detects steric clashes between non-local heavy atoms.

    A steric clash occurs between atoms `a` and `b` in residues separated by at
    least `min_seq_sep` when `dist(a, b) < vdw(a) + vdw(b) - tolerance`.

    Args:
        atom_positions: Atom37 coordinates of shape `[N, 37, 3]`.
        atom_mask: Atom37 binary existence mask of shape `[N, 37]`.
        tolerance: Allowed van der Waals overlap in Angstroms (default `0.4` A).
        min_seq_sep: Minimum sequence separation `|i - j|` to check (default `2`,
            skipping intra-residue and peptide-bonded adjacent residues).

    Returns:
        Dictionary with:
            - `num_clashes`: Total number of clashing heavy atom pairs.
            - `num_atoms`: Total number of valid heavy atoms.
            - `clash_score`: Clashes per 1000 atoms (MolProbity-style scale).
            - `clashing_residue_fraction`: Fraction of residues involved in >= 1 clash.
    """
    pos = _as_numpy_float64(atom_positions)
    mask = _as_numpy_float64(atom_mask) > 0.5
    if pos.ndim != 3 or pos.shape[1:] != (rc.atom_type_num, 3):
        raise ValueError(
            f"Expected atom37 positions of shape [N, 37, 3], got {pos.shape}."
        )

    n_res = pos.shape[0]
    vdw_per_atom37 = np.array(
        [rc.van_der_waals_radius.get(name[0], 1.7) for name in rc.atom_types],
        dtype=np.float64,
    )

    res_idx_grid, atom_idx_grid = np.where(mask)
    n_atoms = int(res_idx_grid.shape[0])
    if n_atoms == 0:
        return {
            "num_clashes": 0,
            "num_atoms": 0,
            "clash_score": 0.0,
            "clashing_residue_fraction": 0.0,
        }

    flat_pos = pos[res_idx_grid, atom_idx_grid]  # [M, 3]
    flat_vdw = vdw_per_atom37[atom_idx_grid]  # [M]

    # Pairwise distances
    diff = flat_pos[:, None, :] - flat_pos[None, :, :]
    dist = np.sqrt(np.sum(diff ** 2, axis=-1))
    min_dist = flat_vdw[:, None] + flat_vdw[None, :] - float(tolerance)

    seq_sep = np.abs(res_idx_grid[:, None] - res_idx_grid[None, :])
    upper = np.triu(np.ones((n_atoms, n_atoms), dtype=bool), k=1)
    clash_matrix = upper & (seq_sep >= min_seq_sep) & (dist < min_dist)

    num_clashes = int(np.sum(clash_matrix))
    clashing_a, clashing_b = np.where(clash_matrix)
    clashing_residues = set(res_idx_grid[clashing_a].tolist()) | set(
        res_idx_grid[clashing_b].tolist()
    )

    return {
        "num_clashes": num_clashes,
        "num_atoms": n_atoms,
        "clash_score": float(1000.0 * num_clashes / max(n_atoms, 1)),
        "clashing_residue_fraction": float(len(clashing_residues) / max(n_res, 1)),
    }


def compute_sequence_recovery(
    pred_seq: str,
    true_seq: str,
    mask: Optional[np.ndarray] = None,
) -> float:
    """Computes amino acid sequence recovery fraction between two equal-length sequences."""
    if len(pred_seq) != len(true_seq):
        raise ValueError(
            f"Sequence lengths must match, got {len(pred_seq)} and {len(true_seq)}."
        )
    if len(true_seq) == 0:
        return 0.0

    matches = np.array(
        [1.0 if a == b else 0.0 for a, b in zip(pred_seq, true_seq)],
        dtype=np.float64,
    )
    if mask is None:
        return float(np.mean(matches))
    w = _as_numpy_float64(mask)
    denom = max(float(np.sum(w)), 1e-12)
    return float(np.sum(matches * w) / denom)


def _dihedral_angle_deg(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    """Computes signed dihedral angle in degrees in [-180, 180] for 4 points."""
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    b1_norm = np.linalg.norm(b1)
    if b1_norm < 1e-8:
        return 0.0
    b1_u = b1 / b1_norm
    v = b0 - np.dot(b0, b1_u) * b1_u
    w = b2 - np.dot(b2, b1_u) * b1_u
    x = np.dot(v, w)
    y = np.dot(np.cross(b1_u, v), w)
    return float(np.degrees(np.arctan2(y, x)))


def compute_secondary_structure(
    backbone_coords,
    mask=None,
) -> Dict[str, object]:
    """Estimates 3-state secondary structure (`H` helix, `E` strand, `C` coil) from backbone geometry.

    Uses Ramachandran `(phi, psi)` dihedral angles computed from `[N, CA, C, O]`
    coordinates without requiring external DSSP binaries.

    Args:
        backbone_coords: Backbone `[N, CA, C, O]` coordinates of shape `[L, 4, 3]`.
        mask: Optional `[L]` binary validity mask.

    Returns:
        Dictionary with `ss_string`, `helix_fraction`, `strand_fraction`,
        `coil_fraction`, `phi` (degrees), and `psi` (degrees).
    """
    bb = _as_numpy_float64(backbone_coords)
    if bb.ndim != 3 or bb.shape[1] < 3 or bb.shape[2] != 3:
        raise ValueError(
            f"Expected backbone_coords of shape [L, 4, 3] (or [L, 3, 3]), got {bb.shape}."
        )
    n = bb.shape[0]
    valid = (
        np.ones((n,), dtype=bool)
        if mask is None
        else (_as_numpy_float64(mask) > 0.5)
    )

    phi = np.full((n,), np.nan, dtype=np.float32)
    psi = np.full((n,), np.nan, dtype=np.float32)
    ss = ["C"] * n

    for i in range(n):
        if not valid[i]:
            continue
        if i > 0 and valid[i - 1]:
            phi[i] = _dihedral_angle_deg(bb[i - 1, 2], bb[i, 0], bb[i, 1], bb[i, 2])
        if i < n - 1 and valid[i + 1]:
            psi[i] = _dihedral_angle_deg(bb[i, 0], bb[i, 1], bb[i, 2], bb[i + 1, 0])

        if np.isfinite(phi[i]) and np.isfinite(psi[i]):
            ph, ps = float(phi[i]), float(psi[i])
            if -100.0 <= ph <= -30.0 and -80.0 <= ps <= -10.0:
                ss[i] = "H"
            elif -180.0 <= ph <= -60.0 and (ps >= 70.0 or ps <= -150.0):
                ss[i] = "E"

    denom = max(int(np.sum(valid)), 1)
    n_h = sum(1 for i, c in enumerate(ss) if valid[i] and c == "H")
    n_e = sum(1 for i, c in enumerate(ss) if valid[i] and c == "E")
    n_c = denom - n_h - n_e

    return {
        "ss_string": "".join(ss),
        "helix_fraction": float(n_h / denom),
        "strand_fraction": float(n_e / denom),
        "coil_fraction": float(n_c / denom),
        "phi": phi,
        "psi": psi,
    }


def compute_interface_metrics(
    ca_coords,
    chain_ids,
    pae=None,
    contact_cutoff: float = 8.0,
) -> Dict[str, Optional[float]]:
    """Computes protein-protein interface metrics for multi-chain complexes (binder design).

    Args:
        ca_coords: C-alpha coordinates of shape `[L, 3]`.
        chain_ids: Integer or string chain identifier per residue of shape `[L]`.
        pae: Optional `[L, L]` Predicted Aligned Error matrix (e.g. from ESMFold).
        contact_cutoff: C-alpha contact distance threshold in Angstroms (default `8.0`).

    Returns:
        Dictionary with `num_interface_contacts`, `interface_residue_count`,
        `min_interchain_distance`, and `mean_ipae` (if `pae` provided).
    """
    ca = _as_numpy_float64(ca_coords)
    chains = np.asarray(chain_ids).reshape(-1)
    if ca.ndim != 2 or ca.shape[1] != 3 or ca.shape[0] != chains.shape[0]:
        raise ValueError(
            f"Mismatched ca_coords {ca.shape} and chain_ids {chains.shape}."
        )

    inter_mask = chains[:, None] != chains[None, :]
    if not np.any(inter_mask):
        return {
            "num_interface_contacts": 0,
            "interface_residue_count": 0,
            "min_interchain_distance": None,
            "mean_ipae": None,
        }

    diff = ca[:, None, :] - ca[None, :, :]
    dist = np.sqrt(np.sum(diff ** 2, axis=-1))

    upper_inter = np.triu(inter_mask, k=1)
    contacts = upper_inter & (dist <= float(contact_cutoff))
    num_contacts = int(np.sum(contacts))
    idx_a, idx_b = np.where(contacts)
    iface_res = len(set(idx_a.tolist()) | set(idx_b.tolist()))
    min_dist = float(np.min(dist[upper_inter]))

    mean_ipae = None
    if pae is not None:
        pae_arr = _as_numpy_float64(pae)
        mean_ipae = float(np.mean(pae_arr[inter_mask]))

    return {
        "num_interface_contacts": num_contacts,
        "interface_residue_count": iface_res,
        "min_interchain_distance": min_dist,
        "mean_ipae": mean_ipae,
    }


__all__ = [
    "kabsch_align",
    "compute_rmsd",
    "compute_tm_score",
    "compute_clash_score",
    "compute_sequence_recovery",
    "compute_secondary_structure",
    "compute_interface_metrics",
]
