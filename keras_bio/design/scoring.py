"""Protein sequence scoring, zero-shot mutation effect prediction, and biophysical filters.

Provides multi-backend ESM-2 pseudo-log-likelihood (PLL / pseudo-perplexity),
zero-shot single/multi-mutant fitness scoring (wild-type marginal and masked
marginal), and zero-dependency biophysical developability filters.
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple

from keras import ops
import numpy as np

from keras_bio.protein.esm2.tokenizer import ESMTokenizer

# Monoisotopic / average residue molecular weights (Da) minus H2O (18.015 Da)
_AA_MW: Dict[str, float] = {
    "A": 89.094, "R": 174.203, "N": 132.119, "D": 133.104, "C": 121.154,
    "Q": 146.146, "E": 147.131, "G": 75.067, "H": 155.156, "I": 131.175,
    "L": 131.175, "K": 146.189, "M": 149.208, "F": 165.192, "P": 115.132,
    "S": 105.093, "T": 119.120, "W": 204.228, "Y": 181.191, "V": 117.148,
}
_WATER_MW: float = 18.015

# Kyte-Doolittle hydropathy index
_KYTE_DOOLITTLE: Dict[str, float] = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5,
    "M": 1.9, "A": 1.8, "G": -0.4, "T": -0.7, "S": -0.8,
    "W": -0.9, "Y": -1.3, "P": -1.6, "H": -3.2, "E": -3.5,
    "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
}

# Standard sidechain & terminus pKa values (EMBOSS / Lehninger)
_PKA_POS = {"K": 10.5, "R": 12.5, "H": 6.0, "N_term": 8.0}
_PKA_NEG = {"D": 3.9, "E": 4.1, "C": 8.3, "Y": 10.1, "C_term": 3.1}
_HYDROPHOBIC_SET = set("AILMFWV")
_AROMATIC_SET = set("FWY")


def _net_charge_at_ph(counts: Dict[str, int], ph: float) -> float:
    """Computes net protein charge at a given pH via Henderson-Hasselbalch."""
    pos = 1.0 / (1.0 + 10.0 ** (ph - _PKA_POS["N_term"]))
    for aa in ("K", "R", "H"):
        c = counts.get(aa, 0)
        if c:
            pos += c / (1.0 + 10.0 ** (ph - _PKA_POS[aa]))

    neg = 1.0 / (1.0 + 10.0 ** (_PKA_NEG["C_term"] - ph))
    for aa in ("D", "E", "C", "Y"):
        c = counts.get(aa, 0)
        if c:
            neg += c / (1.0 + 10.0 ** (_PKA_NEG[aa] - ph))

    return float(pos - neg)


def compute_biophysical_properties(sequence: str) -> Dict[str, float]:
    """Computes standard biophysical and developability descriptors for a protein sequence.

    Args:
        sequence: 1-letter amino acid sequence string.

    Returns:
        Dictionary containing `length`, `molecular_weight_da`, `net_charge_ph74`,
        `isoelectric_point`, `gravy`, `aromaticity`, `cysteine_count`,
        `max_hydrophobic_stretch`, and `charge_density`.
    """
    seq = sequence.strip().upper()
    n = len(seq)
    if n == 0:
        return {
            "length": 0,
            "molecular_weight_da": 0.0,
            "net_charge_ph74": 0.0,
            "isoelectric_point": 7.0,
            "gravy": 0.0,
            "aromaticity": 0.0,
            "cysteine_count": 0,
            "max_hydrophobic_stretch": 0,
            "charge_density": 0.0,
        }

    counts: Dict[str, int] = {}
    for ch in seq:
        counts[ch] = counts.get(ch, 0) + 1

    mw = sum(_AA_MW.get(ch, 110.0) for ch in seq) - (n - 1) * _WATER_MW
    gravy = sum(_KYTE_DOOLITTLE.get(ch, 0.0) for ch in seq) / n
    aromaticity = sum(1 for ch in seq if ch in _AROMATIC_SET) / n
    cys_count = counts.get("C", 0)
    charge_74 = _net_charge_at_ph(counts, 7.4)

    # Bisection for isoelectric point pI in [0.0, 14.0]
    lo, hi = 0.0, 14.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if _net_charge_at_ph(counts, mid) > 0.0:
            lo = mid
        else:
            hi = mid
    pi = 0.5 * (lo + hi)

    max_stretch = 0
    cur = 0
    for ch in seq:
        if ch in _HYDROPHOBIC_SET:
            cur += 1
            if cur > max_stretch:
                max_stretch = cur
        else:
            cur = 0

    return {
        "length": n,
        "molecular_weight_da": float(mw),
        "net_charge_ph74": float(charge_74),
        "isoelectric_point": float(pi),
        "gravy": float(gravy),
        "aromaticity": float(aromaticity),
        "cysteine_count": int(cys_count),
        "max_hydrophobic_stretch": int(max_stretch),
        "charge_density": float(abs(charge_74) / n),
    }


def filter_developability(
    sequence: str,
    gravy_range: Tuple[float, float] = (-2.0, 0.5),
    pi_range: Tuple[float, float] = (4.0, 10.5),
    max_cysteines: Optional[int] = None,
    max_hydrophobic_stretch: int = 8,
    disallow_unknown: bool = True,
) -> Dict[str, Any]:
    """Evaluates a designed protein sequence against developability heuristics.

    Args:
        sequence: 1-letter amino acid string.
        gravy_range: Acceptable `(min, max)` Kyte-Doolittle GRAVY hydropathy.
        pi_range: Acceptable `(min, max)` isoelectric point range.
        max_cysteines: Optional upper bound on cysteine count (to avoid unwanted disulfides).
        max_hydrophobic_stretch: Maximum allowed consecutive hydrophobic residues.
        disallow_unknown: If `True`, rejects sequences containing `'X'`.

    Returns:
        Dictionary with `passed` (bool), `reasons` (list of failed criteria),
        and `properties` (from `compute_biophysical_properties`).
    """
    props = compute_biophysical_properties(sequence)
    reasons: List[str] = []

    if disallow_unknown and "X" in sequence.upper():
        reasons.append("contains_unknown_residue_X")
    if not (gravy_range[0] <= props["gravy"] <= gravy_range[1]):
        reasons.append(f"gravy_out_of_range({props['gravy']:.2f})")
    if not (pi_range[0] <= props["isoelectric_point"] <= pi_range[1]):
        reasons.append(f"pI_out_of_range({props['isoelectric_point']:.2f})")
    if max_cysteines is not None and props["cysteine_count"] > max_cysteines:
        reasons.append(f"too_many_cysteines({props['cysteine_count']})")
    if props["max_hydrophobic_stretch"] > max_hydrophobic_stretch:
        reasons.append(f"hydrophobic_stretch({props['max_hydrophobic_stretch']})")

    return {
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "properties": props,
    }


def compute_esm2_pll(
    sequence: str,
    model: Any,
    tokenizer: Optional[ESMTokenizer] = None,
    batch_size: int = 32,
) -> Dict[str, Any]:
    """Computes exact ESM-2 masked-marginal Pseudo-Log-Likelihood (PLL) and Pseudo-Perplexity.

    Masks each residue position `i = 1..L` one at a time in batches and sums
    `log P(x_i | x_{\\i})` under `ESM2ForMaskedLM`.

    Args:
        sequence: 1-letter protein sequence string.
        model: `ESM2ForMaskedLM` model instance.
        tokenizer: Optional `ESMTokenizer` (created automatically if `None`).
        batch_size: Number of masked copies to evaluate per forward pass.

    Returns:
        Dictionary with:
            - `pll`: Sum of per-residue masked log-probabilities (float).
            - `mean_pll`: Length-normalized average log-probability (float).
            - `pseudo_perplexity`: `exp(-mean_pll)` (float, lower is better).
            - `per_residue_log_probs`: float32 NumPy array of shape `[L]`.
    """
    if tokenizer is None:
        tokenizer = ESMTokenizer()

    seq = sequence.strip().upper()
    L = len(seq)
    if L == 0:
        raise ValueError("Cannot compute ESM-2 PLL on an empty sequence.")

    enc = tokenizer([seq], return_tensors="np")
    base_ids = enc["input_ids"][0].astype(np.int32)  # [L + 2]: <cls> ... <eos>
    base_mask = enc["attention_mask"][0].astype(np.int32)
    mask_token_id = int(tokenizer.mask_token_id)

    per_res_lp = np.zeros((L,), dtype=np.float32)

    for start in range(0, L, batch_size):
        end = min(L, start + batch_size)
        chunk_len = end - start
        batch_ids = np.repeat(base_ids[None, :], chunk_len, axis=0)
        batch_mask = np.repeat(base_mask[None, :], chunk_len, axis=0)

        for offset in range(chunk_len):
            pos = start + offset + 1  # +1 for <cls>
            batch_ids[offset, pos] = mask_token_id

        out = model(
            {
                "input_ids": ops.convert_to_tensor(batch_ids),
                "attention_mask": ops.convert_to_tensor(batch_mask),
            },
            training=False,
        )
        logits = out["logits"] if isinstance(out, dict) else out
        log_probs = ops.convert_to_numpy(ops.log_softmax(logits, axis=-1))

        for offset in range(chunk_len):
            pos = start + offset + 1
            true_tok = int(base_ids[pos])
            per_res_lp[start + offset] = float(log_probs[offset, pos, true_tok])

    pll = float(np.sum(per_res_lp))
    mean_pll = float(pll / L)
    pppl = float(np.exp(-mean_pll))

    return {
        "pll": pll,
        "mean_pll": mean_pll,
        "pseudo_perplexity": pppl,
        "per_residue_log_probs": per_res_lp,
    }


def _parse_mutation(mut_str: str) -> List[Tuple[str, int, str]]:
    """Parses mutation string like `'A12G'` or `'A12G:K25R'` into 0-based tuples."""
    parsed = []
    for part in mut_str.strip().split(":"):
        part = part.strip().upper()
        if len(part) < 3:
            raise ValueError(f"Invalid mutation specification: '{part}'")
        wt = part[0]
        mt = part[-1]
        pos_1based = int(part[1:-1])
        parsed.append((wt, pos_1based - 1, mt))
    return parsed


def score_mutations_esm2(
    wt_sequence: str,
    mutations: Sequence[str],
    model: Any,
    tokenizer: Optional[ESMTokenizer] = None,
    strategy: str = "masked_marginal",
) -> List[Dict[str, Any]]:
    """Zero-shot mutation fitness scoring with ESM-2 (`log P(mut) - log P(wt)`).

    Supports single-point (e.g. `"M1A"`) and multi-point (e.g. `"M1A:K5R"`)
    mutations using either `"wt_marginal"` (single forward pass) or
    `"masked_marginal"` (masks mutated sites, Meier et al. 2021).

    Args:
        wt_sequence: Wild-type 1-letter protein sequence.
        mutations: Sequence of 1-based mutation strings (e.g. `["A12G", "K5R:L8V"]`).
        model: `ESM2ForMaskedLM` model instance.
        tokenizer: Optional `ESMTokenizer`.
        strategy: `"masked_marginal"` or `"wt_marginal"`.

    Returns:
        List of dicts with `mutation`, `delta_log_prob` (higher = more favorable),
        and `mutated_sequence`.
    """
    if strategy not in ("masked_marginal", "wt_marginal"):
        raise ValueError(
            f"Unknown strategy '{strategy}'. Choose 'masked_marginal' or 'wt_marginal'."
        )
    if tokenizer is None:
        tokenizer = ESMTokenizer()

    wt_seq = wt_sequence.strip().upper()
    enc = tokenizer([wt_seq], return_tensors="np")
    base_ids = enc["input_ids"][0].astype(np.int32)
    base_mask = enc["attention_mask"][0].astype(np.int32)
    mask_token_id = int(tokenizer.mask_token_id)

    wt_log_probs_cache = None
    if strategy == "wt_marginal":
        out = model(
            {
                "input_ids": ops.convert_to_tensor(base_ids[None, :]),
                "attention_mask": ops.convert_to_tensor(base_mask[None, :]),
            },
            training=False,
        )
        logits = out["logits"] if isinstance(out, dict) else out
        wt_log_probs_cache = ops.convert_to_numpy(ops.log_softmax(logits, axis=-1))[0]

    results: List[Dict[str, Any]] = []
    for mut_str in mutations:
        sites = _parse_mutation(mut_str)
        seq_chars = list(wt_seq)
        for wt_aa, idx, mt_aa in sites:
            if not (0 <= idx < len(wt_seq)):
                raise IndexError(
                    f"Mutation position {idx + 1} out of range for sequence of length {len(wt_seq)}."
                )
            if wt_seq[idx] != wt_aa:
                raise ValueError(
                    f"Wild-type mismatch at position {idx + 1}: expected '{wt_aa}', found '{wt_seq[idx]}'."
                )
            seq_chars[idx] = mt_aa

        if strategy == "wt_marginal":
            lp = wt_log_probs_cache
        else:
            masked_ids = base_ids.copy()
            for _, idx, _ in sites:
                masked_ids[idx + 1] = mask_token_id
            out = model(
                {
                    "input_ids": ops.convert_to_tensor(masked_ids[None, :]),
                    "attention_mask": ops.convert_to_tensor(base_mask[None, :]),
                },
                training=False,
            )
            logits = out["logits"] if isinstance(out, dict) else out
            lp = ops.convert_to_numpy(ops.log_softmax(logits, axis=-1))[0]

        delta = 0.0
        tok_map = tokenizer.token_to_id
        for wt_aa, idx, mt_aa in sites:
            wt_tok = tok_map[wt_aa]
            mt_tok = tok_map[mt_aa]
            delta += float(lp[idx + 1, mt_tok] - lp[idx + 1, wt_tok])

        results.append(
            {
                "mutation": mut_str,
                "delta_log_prob": float(delta),
                "mutated_sequence": "".join(seq_chars),
            }
        )

    return results


def compute_pairwise_identity(seq_a: str, seq_b: str) -> float:
    """Computes sequence identity fraction between two equal-length sequences."""
    if len(seq_a) != len(seq_b):
        raise ValueError(
            f"Sequence lengths must match, got {len(seq_a)} and {len(seq_b)}."
        )
    if len(seq_a) == 0:
        return 0.0
    matches = sum(a == b for a, b in zip(seq_a.upper(), seq_b.upper()))
    return float(matches / len(seq_a))


def cluster_sequences_by_identity(
    sequences: Sequence[str],
    threshold: float = 0.8,
) -> List[List[int]]:
    """Greedy sequence clustering by pairwise identity (returns clusters of indices)."""
    clusters: List[List[int]] = []
    reps: List[str] = []
    for idx, seq in enumerate(sequences):
        placed = False
        for c_idx, rep in enumerate(reps):
            if len(seq) == len(rep) and compute_pairwise_identity(seq, rep) >= threshold:
                clusters[c_idx].append(idx)
                placed = True
                break
        if not placed:
            reps.append(seq)
            clusters.append([idx])
    return clusters


__all__ = [
    "compute_biophysical_properties",
    "filter_developability",
    "compute_esm2_pll",
    "score_mutations_esm2",
    "compute_pairwise_identity",
    "cluster_sequences_by_identity",
]
