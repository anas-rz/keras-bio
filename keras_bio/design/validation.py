"""Forward-folding structure validation and candidate ranking for protein design.

Re-folds designed amino acid sequences with `ESMFoldModel` and evaluates
self-consistency (`scRMSD`, `scTM`), folding confidence (`pLDDT`, `pTM`, `PAE`),
steric clashes, optional ESM-2 pseudo-perplexity, and biophysical developability.
"""

from typing import Any, Dict, List, Optional, Sequence

from keras import ops
import numpy as np

from keras_bio.design.scoring import (
    cluster_sequences_by_identity,
    compute_esm2_pll,
    filter_developability,
)
from keras_bio.structure.esmfold import residue_constants as rc
from keras_bio.structure.io import extract_backbone_coords, pdb_to_protein
from keras_bio.structure.metrics import (
    compute_clash_score,
    compute_interface_metrics,
    compute_rmsd,
    compute_secondary_structure,
    compute_tm_score,
)


def validate_designed_sequences(
    sequences: Sequence[str],
    esmfold_model: Any,
    target_backbone_coords: Optional[np.ndarray] = None,
    target_pdb: Optional[str] = None,
    target_chain_id: Optional[str] = None,
    target_mask: Optional[np.ndarray] = None,
    esm2_mlm_model: Optional[Any] = None,
    num_recycles: int = 0,
    check_clashes: bool = True,
    check_developability: bool = True,
) -> Dict[str, Any]:
    """Validates and ranks designed protein sequences via forward folding in ESMFold.

    Args:
        sequences: List of designed 1-letter amino acid strings.
        esmfold_model: `ESMFoldModel` instance used for forward structure prediction.
        target_backbone_coords: Optional target backbone coordinates of shape `[L, 4, 3]`
            (`[N, CA, C, O]`) or `[L, 3]` (`CA` only) for computing `scRMSD` and `scTM`.
        target_pdb: Optional PDB string or file path (alternative to `target_backbone_coords`).
        target_chain_id: Optional chain ID when `target_pdb` is provided.
        target_mask: Optional `[L]` binary validity mask for target backbone.
        esm2_mlm_model: Optional `ESM2ForMaskedLM` model for ESM-2 PLL scoring.
        num_recycles: Number of ESMFold trunk recycles.
        check_clashes: If `True`, computes MolProbity-style heavy-atom clash score.
        check_developability: If `True`, runs biophysical developability filters.

    Returns:
        Dictionary with:
            - `candidates`: List of per-sequence validation dicts sorted best-first.
            - `summary`: Aggregate statistics (`num_evaluated`, `best_sc_rmsd`,
              `best_plddt`, `developability_pass_rate`).
    """
    target_ca = None
    if target_pdb is not None and target_backbone_coords is None:
        prot = pdb_to_protein(target_pdb, chain_id=target_chain_id)
        bb, bb_mask = extract_backbone_coords(prot)
        target_ca = bb[:, 1, :]
        if target_mask is None:
            target_mask = bb_mask
    elif target_backbone_coords is not None:
        arr = np.asarray(target_backbone_coords, dtype=np.float32)
        if arr.ndim == 3 and arr.shape[1] >= 2:
            target_ca = arr[:, 1, :]  # CA
        elif arr.ndim == 2 and arr.shape[1] == 3:
            target_ca = arr
        else:
            raise ValueError(
                f"Expected target_backbone_coords of shape [L, 4, 3] or [L, 3], got {arr.shape}."
            )

    candidates: List[Dict[str, Any]] = []

    for idx, seq in enumerate(sequences):
        seq_clean = seq.strip().upper()
        seq_len = len(seq_clean)

        fold_out = esmfold_model.infer(seq_clean, num_recycles=num_recycles)
        atom37_pos = ops.convert_to_numpy(fold_out["atom37_positions"])[0, :seq_len]
        atom37_mask = ops.convert_to_numpy(fold_out["atom37_atom_exists"])[0, :seq_len]
        plddt_ca = ops.convert_to_numpy(fold_out["plddt"])[0, :seq_len, 1]
        mean_plddt = float(np.mean(plddt_ca))
        ptm = float(ops.convert_to_numpy(fold_out["ptm"])[0])
        pae = ops.convert_to_numpy(fold_out["predicted_aligned_error"])[
            0, :seq_len, :seq_len
        ]
        mean_pae = float(np.mean(pae))
        pred_ca = atom37_pos[:, 1, :]  # [L, 3]

        sc_rmsd = None
        sc_tm = None
        if target_ca is not None and target_ca.shape[0] == seq_len:
            sc_rmsd = float(
                compute_rmsd(pred_ca, target_ca, mask=target_mask, align=True)
            )
            sc_tm = float(
                compute_tm_score(pred_ca, target_ca, mask=target_mask)
            )

        clash_info = (
            compute_clash_score(atom37_pos, atom37_mask) if check_clashes else None
        )
        dev_info = filter_developability(seq_clean) if check_developability else None
        esm2_info = (
            compute_esm2_pll(seq_clean, esm2_mlm_model)
            if esm2_mlm_model is not None
            else None
        )

        # Composite ranking score (higher is better)
        rank_score = mean_plddt + ptm
        if sc_tm is not None:
            rank_score += sc_tm
        if sc_rmsd is not None:
            rank_score -= 0.1 * sc_rmsd
        if clash_info is not None:
            rank_score -= 0.01 * min(clash_info["clash_score"], 50.0)
        if dev_info is not None and dev_info["passed"]:
            rank_score += 0.1

        candidates.append(
            {
                "index": idx,
                "sequence": seq_clean,
                "length": seq_len,
                "mean_plddt": mean_plddt,
                "ptm": ptm,
                "mean_pae": mean_pae,
                "sc_rmsd": sc_rmsd,
                "sc_tm": sc_tm,
                "clash_info": clash_info,
                "developability": dev_info,
                "esm2_pll": esm2_info["mean_pll"] if esm2_info is not None else None,
                "esm2_pseudo_perplexity": (
                    esm2_info["pseudo_perplexity"] if esm2_info is not None else None
                ),
                "rank_score": float(rank_score),
                "pdb": fold_out["pdbs"][0],
            }
        )

    candidates.sort(key=lambda c: c["rank_score"], reverse=True)

    sc_rmsds = [c["sc_rmsd"] for c in candidates if c["sc_rmsd"] is not None]
    dev_flags = [
        c["developability"]["passed"]
        for c in candidates
        if c["developability"] is not None
    ]
    summary = {
        "num_evaluated": len(candidates),
        "best_plddt": max((c["mean_plddt"] for c in candidates), default=0.0),
        "best_ptm": max((c["ptm"] for c in candidates), default=0.0),
        "best_sc_rmsd": min(sc_rmsds) if sc_rmsds else None,
        "developability_pass_rate": (
            float(np.mean(dev_flags)) if dev_flags else None
        ),
    }
    return {"candidates": candidates, "summary": summary}


def validate_complex_binders(
    target_sequence: str,
    binder_sequences: Sequence[str],
    esmfold_model: Any,
    target_backbone_coords: Optional[np.ndarray] = None,
    binder_backbone_coords: Optional[np.ndarray] = None,
    chain_break_offset: int = 50,
    num_recycles: int = 0,
    check_developability: bool = True,
) -> Dict[str, Any]:
    """Validates designed binder sequences in complex with a target chain using ESMFold.

    Uses the standard ESMFold multi-chain `position_ids` jump (`chain_break_offset`)
    between target and binder residues, then evaluates interface PAE (`mean_ipae`),
    interface contacts, binder pLDDT, complex pTM, optional binder `scRMSD`, and
    binder developability.
    """
    target_clean = target_sequence.strip().upper()
    L_t = len(target_clean)
    target_aa = [rc.restype_order_with_x.get(ch, rc.restype_num) for ch in target_clean]

    binder_ca_ref = None
    if binder_backbone_coords is not None:
        arr = np.asarray(binder_backbone_coords, dtype=np.float32)
        binder_ca_ref = arr[:, 1, :] if arr.ndim == 3 else arr

    candidates: List[Dict[str, Any]] = []

    for idx, binder_seq in enumerate(binder_sequences):
        binder_clean = binder_seq.strip().upper()
        L_b = len(binder_clean)
        binder_aa = [
            rc.restype_order_with_x.get(ch, rc.restype_num) for ch in binder_clean
        ]

        full_aa = np.array([target_aa + binder_aa], dtype=np.int32)  # [1, L_t + L_b]
        pos_ids = np.concatenate(
            [
                np.arange(L_t, dtype=np.int32),
                np.arange(L_t + chain_break_offset, L_t + chain_break_offset + L_b, dtype=np.int32),
            ]
        )[None, :]
        mask = np.ones((1, L_t + L_b), dtype=np.float32)

        fold_out = esmfold_model(
            ops.convert_to_tensor(full_aa),
            attention_mask=ops.convert_to_tensor(mask),
            position_ids=ops.convert_to_tensor(pos_ids),
            num_recycles=num_recycles,
            training=False,
        )
        atom37 = ops.convert_to_numpy(fold_out["atom37_positions"])[0]
        ca_all = atom37[:, 1, :]
        plddt_ca = ops.convert_to_numpy(fold_out["plddt"])[0, :, 1]
        pae = ops.convert_to_numpy(fold_out["predicted_aligned_error"])[0]
        ptm = float(ops.convert_to_numpy(fold_out["ptm"])[0])

        chain_ids = np.array([0] * L_t + [1] * L_b, dtype=np.int32)
        iface = compute_interface_metrics(ca_all, chain_ids, pae=pae)
        binder_plddt = float(np.mean(plddt_ca[L_t:]))

        binder_sc_rmsd = None
        if binder_ca_ref is not None and binder_ca_ref.shape[0] == L_b:
            binder_sc_rmsd = float(compute_rmsd(ca_all[L_t:], binder_ca_ref, align=True))

        dev_info = filter_developability(binder_clean) if check_developability else None
        pdb_str = esmfold_model.output_to_pdb(fold_out)[0]

        rank_score = binder_plddt + ptm
        if iface["mean_ipae"] is not None:
            rank_score -= 0.05 * iface["mean_ipae"]
        if binder_sc_rmsd is not None:
            rank_score -= 0.1 * binder_sc_rmsd
        if dev_info is not None and dev_info["passed"]:
            rank_score += 0.1

        candidates.append(
            {
                "index": idx,
                "sequence": binder_clean,
                "target_sequence": target_clean,
                "binder_plddt": binder_plddt,
                "mean_plddt": float(np.mean(plddt_ca)),
                "ptm": ptm,
                "mean_ipae": iface["mean_ipae"],
                "num_interface_contacts": iface["num_interface_contacts"],
                "min_interchain_distance": iface["min_interchain_distance"],
                "sc_rmsd": binder_sc_rmsd,
                "developability": dev_info,
                "rank_score": float(rank_score),
                "pdb": pdb_str,
            }
        )

    candidates.sort(key=lambda c: c["rank_score"], reverse=True)
    ipaes = [c["mean_ipae"] for c in candidates if c["mean_ipae"] is not None]
    summary = {
        "num_evaluated": len(candidates),
        "best_binder_plddt": max((c["binder_plddt"] for c in candidates), default=0.0),
        "best_mean_ipae": min(ipaes) if ipaes else None,
        "best_ptm": max((c["ptm"] for c in candidates), default=0.0),
    }
    return {"candidates": candidates, "summary": summary}


def select_diverse_candidates(
    candidates: Sequence[Dict[str, Any]],
    max_candidates: int = 10,
    identity_threshold: float = 0.8,
    min_plddt: Optional[float] = None,
    max_sc_rmsd: Optional[float] = None,
    min_sc_tm: Optional[float] = None,
    require_developability: bool = False,
) -> List[Dict[str, Any]]:
    """Filters ranked candidates by quality thresholds and selects diverse cluster representatives."""
    filtered: List[Dict[str, Any]] = []
    for c in candidates:
        plddt = c.get("binder_plddt", c.get("mean_plddt"))
        if min_plddt is not None and plddt is not None and plddt < min_plddt:
            continue
        if max_sc_rmsd is not None and c.get("sc_rmsd") is not None and c["sc_rmsd"] > max_sc_rmsd:
            continue
        if min_sc_tm is not None and c.get("sc_tm") is not None and c["sc_tm"] < min_sc_tm:
            continue
        if require_developability and c.get("developability") is not None:
            if not c["developability"]["passed"]:
                continue
        filtered.append(c)

    if not filtered:
        return []

    seqs = [c["sequence"] for c in filtered]
    clusters = cluster_sequences_by_identity(seqs, threshold=identity_threshold)
    # Candidates are already sorted best-first, so cluster[0] is the top representative
    selected = [filtered[cluster[0]] for cluster in clusters[:max_candidates]]
    return selected


__all__ = [
    "validate_designed_sequences",
    "validate_complex_binders",
    "select_diverse_candidates",
]
