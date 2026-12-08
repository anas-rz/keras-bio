"""Sequence and structure design samplers for keras-bio.

Provides:
- `esm2_gibbs_sample`: Iterative masked Gibbs sampling using `ESM2ForMaskedLM`
  for sequence generation and diversification with fixed-position constraints.
- `hallucinate_protein`: Metropolis-Hastings MCMC de novo protein hallucination
  through `ESMFoldModel` optimizing pLDDT, pTM, and optional motif RMSD.
"""

from typing import Any, Dict, List, Optional, Sequence, Union

from keras import ops
import numpy as np

from keras_bio.protein.esm2.tokenizer import ESMTokenizer
from keras_bio.structure.metrics import compute_rmsd

_STANDARD_AAS = "ACDEFGHIKLMNPQRSTVWY"


def esm2_gibbs_sample(
    sequence_or_length: Union[str, int],
    model,
    tokenizer: Optional[ESMTokenizer] = None,
    num_steps: int = 20,
    num_samples: int = 1,
    fixed_positions: Optional[Sequence[int]] = None,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    omit_aas: str = "",
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Generates or diversifies protein sequences via iterative masked Gibbs sampling on ESM-2.

    Args:
        sequence_or_length: Initial 1-letter sequence string (for diversification) or
            integer length (for de novo generation from an all-mask template).
        model: `ESM2ForMaskedLM` instance.
        tokenizer: Optional `ESMTokenizer`.
        num_steps: Number of single-site Gibbs resampling steps.
        num_samples: Number of parallel sequences to sample.
        fixed_positions: Optional 0-based residue positions held fixed.
        temperature: Sampling temperature (`<= 0` for greedy argmax).
        top_k: Optional top-k filtering over the 20 standard amino acids.
        omit_aas: Optional string of 1-letter amino acids to exclude.
        seed: Optional NumPy RNG seed.

    Returns:
        Dictionary with `sequences` (list of str) and `token_ids` (`[B, L+2]`).
    """
    rng = np.random.default_rng(seed)
    if tokenizer is None:
        tokenizer = ESMTokenizer()

    mask_id = int(tokenizer.mask_token_id)
    cls_id = int(tokenizer.cls_token_id)
    eos_id = int(tokenizer.eos_token_id)

    omit_set = set(omit_aas.upper())
    allowed_aas = [aa for aa in _STANDARD_AAS if aa not in omit_set]
    if not allowed_aas:
        raise ValueError("All 20 standard amino acids were omitted.")
    allowed_ids = np.array(
        [tokenizer.token_to_id[aa] for aa in allowed_aas], dtype=np.int32
    )

    if isinstance(sequence_or_length, int):
        seq_len = int(sequence_or_length)
        init_row = np.full((seq_len + 2,), mask_id, dtype=np.int32)
        init_row[0] = cls_id
        init_row[-1] = eos_id
    else:
        seq_str = sequence_or_length.strip().upper()
        seq_len = len(seq_str)
        init_row = tokenizer([seq_str], return_tensors="np")["input_ids"][0].astype(
            np.int32
        )

    fixed_set = set(fixed_positions) if fixed_positions is not None else set()
    mutable_positions = [i for i in range(seq_len) if i not in fixed_set]
    if not mutable_positions:
        raise ValueError("No mutable positions available for Gibbs sampling.")

    tokens = np.repeat(init_row[None, :], num_samples, axis=0)
    attn_mask = np.ones_like(tokens, dtype=np.int32)

    # Ensure every mutable position is visited at least once if starting from masks
    if isinstance(sequence_or_length, int):
        order = list(mutable_positions)
        rng.shuffle(order)
        schedule = order + list(
            rng.choice(mutable_positions, size=max(0, num_steps - len(order)), replace=True)
        )
    else:
        schedule = list(rng.choice(mutable_positions, size=num_steps, replace=True))

    for pos in schedule:
        tok_pos = pos + 1  # account for <cls>
        tokens[:, tok_pos] = mask_id

        out = model(
            {
                "input_ids": ops.convert_to_tensor(tokens),
                "attention_mask": ops.convert_to_tensor(attn_mask),
            },
            training=False,
        )
        logits = out["logits"] if isinstance(out, dict) else out
        pos_logits = ops.convert_to_numpy(logits)[:, tok_pos, :][:, allowed_ids]  # [B, A]

        for bi in range(num_samples):
            row = pos_logits[bi].astype(np.float64)
            if temperature <= 0.0:
                chosen_idx = int(np.argmax(row))
            else:
                row = row / float(temperature)
                if top_k is not None and 0 < top_k < len(row):
                    top_idx = np.argpartition(row, -top_k)[-top_k:]
                    masked_row = np.full_like(row, -1e9)
                    masked_row[top_idx] = row[top_idx]
                    row = masked_row
                row = row - np.max(row)
                probs = np.exp(row)
                probs = probs / np.sum(probs)
                chosen_idx = int(rng.choice(len(allowed_ids), p=probs))
            tokens[bi, tok_pos] = int(allowed_ids[chosen_idx])

    sequences = [
        tokenizer.decode(tokens[bi], skip_special_tokens=True).replace(" ", "")
        for bi in range(num_samples)
    ]
    return {"sequences": sequences, "token_ids": tokens}


def hallucinate_protein(
    length_or_init_seq: Union[int, str],
    esmfold_model,
    num_steps: int = 10,
    num_recycles: int = 0,
    fixed_positions: Optional[Sequence[int]] = None,
    target_ca_coords: Optional[np.ndarray] = None,
    motif_positions: Optional[Sequence[int]] = None,
    plddt_weight: float = 1.0,
    ptm_weight: float = 1.0,
    rmsd_weight: float = 0.5,
    beta_start: float = 1.0,
    beta_end: float = 10.0,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """De novo protein hallucination via Metropolis-Hastings MCMC through ESMFold.

    Optimizes a sequence to maximize ESMFold structural confidence (`pLDDT` and `pTM`),
    and optionally match a target 3D C-alpha motif (`target_ca_coords` at `motif_positions`).

    Args:
        length_or_init_seq: Integer length for random initialization or starting sequence.
        esmfold_model: `ESMFoldModel` instance.
        num_steps: Number of MCMC mutation steps.
        num_recycles: Number of ESMFold trunk recycles per evaluation.
        fixed_positions: Optional 0-based residue indices held fixed during MCMC.
        target_ca_coords: Optional `[M, 3]` target C-alpha coordinates for motif scaffolding.
        motif_positions: Optional 0-based residue indices corresponding to `target_ca_coords`.
        plddt_weight: Weight on mean C-alpha pLDDT in `[0, 1]`.
        ptm_weight: Weight on predicted TM-score in `[0, 1]`.
        rmsd_weight: Penalty weight on motif C-alpha RMSD (in Angstroms).
        beta_start: Initial inverse temperature for Metropolis acceptance.
        beta_end: Final inverse temperature (linearly annealed).
        seed: Optional NumPy RNG seed.

    Returns:
        Dictionary with `best_sequence`, `best_score`, `best_pdb`, `best_output`,
        and `trajectory` (list of step metrics).
    """
    rng = np.random.default_rng(seed)
    aa_list = list(_STANDARD_AAS)

    if isinstance(length_or_init_seq, int):
        seq = [aa_list[int(i)] for i in rng.integers(0, len(aa_list), size=length_or_init_seq)]
    else:
        seq = list(length_or_init_seq.strip().upper())

    seq_len = len(seq)
    fixed_set = set(fixed_positions) if fixed_positions is not None else set()
    mutable_positions = [i for i in range(seq_len) if i not in fixed_set]
    if not mutable_positions:
        raise ValueError("No mutable positions available for hallucination.")

    def _evaluate(seq_chars: List[str]):
        seq_str = "".join(seq_chars)
        out = esmfold_model.infer(seq_str, num_recycles=num_recycles)
        plddt_np = ops.convert_to_numpy(out["plddt"])[0, :seq_len, 1]  # CA pLDDT
        mean_plddt = float(np.mean(plddt_np))
        ptm_val = float(ops.convert_to_numpy(out["ptm"])[0])
        score = plddt_weight * mean_plddt + ptm_weight * ptm_val

        motif_rmsd = None
        if target_ca_coords is not None:
            pred_ca = ops.convert_to_numpy(out["atom37_positions"])[0, :seq_len, 1, :]
            if motif_positions is not None:
                pred_sub = pred_ca[list(motif_positions)]
            else:
                pred_sub = pred_ca
            motif_rmsd = float(compute_rmsd(pred_sub, target_ca_coords, align=True))
            score -= rmsd_weight * motif_rmsd

        return score, mean_plddt, ptm_val, motif_rmsd, out

    cur_score, cur_plddt, cur_ptm, cur_rmsd, cur_out = _evaluate(seq)
    best_seq = "".join(seq)
    best_score = cur_score
    best_out = cur_out

    trajectory = [
        {
            "step": 0,
            "score": cur_score,
            "plddt": cur_plddt,
            "ptm": cur_ptm,
            "motif_rmsd": cur_rmsd,
            "accepted": True,
        }
    ]

    for step in range(1, num_steps + 1):
        beta = beta_start + (beta_end - beta_start) * (step / max(num_steps, 1))
        pos = int(rng.choice(mutable_positions))
        old_aa = seq[pos]
        candidates = [a for a in aa_list if a != old_aa]
        new_aa = candidates[int(rng.integers(0, len(candidates)))]

        proposal = list(seq)
        proposal[pos] = new_aa
        prop_score, prop_plddt, prop_ptm, prop_rmsd, prop_out = _evaluate(proposal)

        delta = prop_score - cur_score
        accepted = delta >= 0.0 or float(rng.random()) < float(np.exp(beta * delta))
        if accepted:
            seq = proposal
            cur_score, cur_plddt, cur_ptm, cur_rmsd, cur_out = (
                prop_score,
                prop_plddt,
                prop_ptm,
                prop_rmsd,
                prop_out,
            )
            if cur_score > best_score:
                best_score = cur_score
                best_seq = "".join(seq)
                best_out = cur_out

        trajectory.append(
            {
                "step": step,
                "score": cur_score,
                "plddt": cur_plddt,
                "ptm": cur_ptm,
                "motif_rmsd": cur_rmsd,
                "accepted": accepted,
            }
        )

    return {
        "best_sequence": best_seq,
        "best_score": float(best_score),
        "best_pdb": best_out["pdbs"][0],
        "best_output": best_out,
        "trajectory": trajectory,
    }


__all__ = [
    "esm2_gibbs_sample",
    "hallucinate_protein",
]
