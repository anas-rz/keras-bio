"""Diverse multi-model lead generation, evolutionary optimization, Pareto selection, and codon optimization.

Combines proposals from diverse foundation models (ESM-2, ProteinMPNN, ProGen2,
ProtT5) with surrogate-guided evolutionary search (crossover + mutation), exact
NSGA-II non-dominated Pareto sorting, diversity-constrained library selection,
and host-optimized DNA reverse translation.
"""

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from keras import ops
import numpy as np

from keras_bio.design.profiles import (
    ProteinEngineeringProfile,
    scan_sequence_liabilities,
)
from keras_bio.design.scoring import compute_biophysical_properties
from keras_bio.design.surrogate import FitnessSurrogateEnsemble, ObjectiveSpec
from keras_bio.protein.esm2.tokenizer import ESMTokenizer

_STANDARD_AAS = "ACDEFGHIKLMNPQRSTVWY"

# Top preferred codons for E. coli (K12) and Human (Homo sapiens) expression
_CODON_TABLE_ECOLI: Dict[str, List[str]] = {
    "A": ["GCG", "GCC", "GCA"], "R": ["CGT", "CGC", "CGG"],
    "N": ["AAC", "AAT"], "D": ["GAT", "GAC"],
    "C": ["TGC", "TGT"], "Q": ["CAG", "CAA"],
    "E": ["GAA", "GAG"], "G": ["GGC", "GGT", "GGG"],
    "H": ["CAT", "CAC"], "I": ["ATT", "ATC"],
    "L": ["CTG", "TTA", "TTG"], "K": ["AAA", "AAG"],
    "M": ["ATG"], "F": ["TTT", "TTC"],
    "P": ["CCG", "CCA", "CCT"], "S": ["AGC", "TCT", "TCC"],
    "T": ["ACC", "ACG", "ACT"], "W": ["TGG"],
    "Y": ["TAT", "TAC"], "V": ["GTG", "GTT", "GTC"],
}

_CODON_TABLE_HUMAN: Dict[str, List[str]] = {
    "A": ["GCC", "GCT", "GCA"], "R": ["CGG", "CGC", "AGA"],
    "N": ["AAC", "AAT"], "D": ["GAC", "GAT"],
    "C": ["TGC", "TGT"], "Q": ["CAG", "CAA"],
    "E": ["GAG", "GAA"], "G": ["GGC", "GGG", "GGA"],
    "H": ["CAC", "CAT"], "I": ["ATC", "ATT"],
    "L": ["CTG", "CTC", "TTG"], "K": ["AAG", "AAA"],
    "M": ["ATG"], "F": ["TTC", "TTT"],
    "P": ["CCC", "CCT", "CCA"], "S": ["AGC", "TCC", "TCT"],
    "T": ["ACC", "ACA", "ACT"], "W": ["TGG"],
    "Y": ["TAC", "TAT"], "V": ["GTG", "GTC", "GTT"],
}

_FORBIDDEN_RESTRICTION_SITES = ("GGTCTC", "GAGACC", "CGTCTC", "GAGACG", "GAATTC", "GGATCC")


def reverse_translate_to_dna(
    sequence: str,
    host: str = "ecoli",
    avoid_sites: Sequence[str] = _FORBIDDEN_RESTRICTION_SITES,
) -> str:
    """Host-optimized DNA reverse translation avoiding common Golden Gate / cloning sites.

    Args:
        sequence: 1-letter amino acid sequence string.
        host: Expression host (`"ecoli"` or `"human"`).
        avoid_sites: Restriction enzyme motifs to avoid via synonymous codon swapping.

    Returns:
        Coding DNA sequence string (`3 * len(sequence)` nt).
    """
    table = _CODON_TABLE_ECOLI if host.lower() == "ecoli" else _CODON_TABLE_HUMAN
    seq = sequence.strip().upper()
    codons = [table.get(aa, ["NNN"])[0] for aa in seq]

    # Greedy synonymous codon swap to remove forbidden restriction sites
    for _ in range(3):
        dna = "".join(codons)
        changed = False
        for site in avoid_sites:
            pos = dna.find(site)
            while pos != -1:
                aa_idx = pos // 3
                replaced = False
                for offset in (0, 1, 2):
                    idx = aa_idx + offset
                    if 0 <= idx < len(codons):
                        alts = table.get(seq[idx], [])
                        for alt in alts:
                            if alt != codons[idx]:
                                old = codons[idx]
                                codons[idx] = alt
                                candidate_dna = "".join(codons)
                                if site not in candidate_dna[max(0, pos - 6) : pos + len(site) + 6]:
                                    replaced = True
                                    changed = True
                                    break
                                codons[idx] = old
                    if replaced:
                        break
                dna = "".join(codons)
                pos = dna.find(site, pos + 1)
        if not changed:
            break

    return "".join(codons)


def _hamming_distance(a: str, b: str) -> int:
    if len(a) != len(b):
        return max(len(a), len(b))
    return sum(1 for x, y in zip(a, b) if x != y)


def _apply_mutations(wt: str, muts: Sequence[Tuple[int, str]]) -> str:
    chars = list(wt)
    for pos, aa in muts:
        chars[pos] = aa
    return "".join(chars)


def compute_pareto_ranks(
    objective_matrix: np.ndarray,
    directions: Sequence[str],
) -> np.ndarray:
    """Computes exact NSGA-II non-dominated Pareto front ranks (`0` = Pareto optimal).

    Args:
        objective_matrix: Array of shape `[N, M]` containing objective values.
        directions: Sequence of length `M` with `"maximize"` or `"minimize"`.

    Returns:
        Integer array of shape `[N]` with front index (`0, 1, 2, ...`).
    """
    vals = np.asarray(objective_matrix, dtype=np.float64).copy()
    n, m = vals.shape
    if n == 0:
        return np.zeros((0,), dtype=np.int32)

    # Convert all objectives to maximization
    for j, d in enumerate(directions):
        if d == "minimize":
            vals[:, j] = -vals[:, j]

    ranks = np.full((n,), -1, dtype=np.int32)
    remaining = set(range(n))
    current_rank = 0

    while remaining:
        rem_list = sorted(remaining)
        sub = vals[rem_list]  # [R, M]
        # i is dominated by k iff all(sub[k] >= sub[i]) and any(sub[k] > sub[i])
        ge = sub[:, None, :] >= sub[None, :, :]  # [R, R, M]: k >= i
        gt = sub[:, None, :] > sub[None, :, :]
        dominates = np.all(ge, axis=-1) & np.any(gt, axis=-1)  # [R, R]
        dominated_by_any = np.any(dominates, axis=0)

        front = [rem_list[i] for i in range(len(rem_list)) if not dominated_by_any[i]]
        if not front:
            front = rem_list
        for idx in front:
            ranks[idx] = current_rank
            remaining.remove(idx)
        current_rank += 1

    return ranks


def _esm2_position_proposals(
    profile: ProteinEngineeringProfile,
    esm2_mlm_model: Any,
    num_candidates: int,
    rng: np.random.Generator,
    max_scan_positions: int = 32,
) -> List[Tuple[str, str]]:
    """Uses ESM-2 wild-type marginal probabilities to propose high-fitness single & multi mutants."""
    wt = profile.wildtype_sequence
    tok = ESMTokenizer()
    omit_set = set(profile.omit_aas.upper())
    allowed_aas = [aa for aa in _STANDARD_AAS if aa not in omit_set]
    allowed_ids = [tok.token_to_id[aa] for aa in allowed_aas]

    enc = tok([wt], return_tensors="np")
    out = esm2_mlm_model(
        {
            "input_ids": ops.convert_to_tensor(enc["input_ids"]),
            "attention_mask": ops.convert_to_tensor(enc["attention_mask"]),
        },
        training=False,
    )
    logits = out["logits"] if isinstance(out, dict) else out
    lp = ops.convert_to_numpy(ops.log_softmax(logits, axis=-1))[0]  # [L+2, V]

    scan_pos = list(profile.mutable_positions)
    if len(scan_pos) > max_scan_positions:
        # Prioritize focus positions, then subsample evenly
        focus = [p for p in profile.focus_positions if p in set(scan_pos)]
        rest = [p for p in scan_pos if p not in set(focus)]
        rng.shuffle(rest)
        scan_pos = (focus + rest)[:max_scan_positions]

    # Rank beneficial single-site substitutions by log P(mut) - log P(wt)
    ranked_subs: List[Tuple[float, int, str]] = []
    for pos in scan_pos:
        wt_aa = wt[pos]
        wt_lp = float(lp[pos + 1, tok.token_to_id.get(wt_aa, tok.unk_token_id)])
        for aa, tid in zip(allowed_aas, allowed_ids):
            if aa == wt_aa:
                continue
            delta = float(lp[pos + 1, tid]) - wt_lp
            ranked_subs.append((delta, pos, aa))

    ranked_subs.sort(key=lambda x: x[0], reverse=True)
    top_subs = ranked_subs[: max(20, num_candidates * 2)]

    proposals: List[Tuple[str, str]] = []
    seen = {wt}

    # 1. Top single mutants (if min_mutations <= 1)
    if profile.min_mutations <= 1:
        for _, pos, aa in top_subs[: max(1, num_candidates // 2)]:
            cand = _apply_mutations(wt, [(pos, aa)])
            if cand not in seen:
                seen.add(cand)
                proposals.append((cand, "esm2_single"))

    # 2. Combinatorial multi-mutants (2..max_mutations) combining top ESM-2 substitutions
    attempts = 0
    while len(proposals) < num_candidates and attempts < num_candidates * 10 and top_subs:
        attempts += 1
        k_lo = max(profile.min_mutations, 2 if profile.max_mutations >= 2 else 1)
        k_hi = min(profile.max_mutations, len(scan_pos))
        if k_lo > k_hi:
            k_lo = k_hi
        k = int(rng.integers(k_lo, k_hi + 1))

        chosen_pos = set()
        muts: List[Tuple[int, str]] = []
        pool = top_subs[: min(len(top_subs), 40)]
        order = rng.permutation(len(pool))
        for idx in order:
            _, pos, aa = pool[int(idx)]
            if pos not in chosen_pos:
                chosen_pos.add(pos)
                muts.append((pos, aa))
                if len(muts) == k:
                    break
        if len(muts) >= profile.min_mutations:
            cand = _apply_mutations(wt, muts)
            if cand not in seen:
                seen.add(cand)
                proposals.append((cand, "esm2_combinatorial"))

    return proposals


def _mpnn_structure_proposals(
    profile: ProteinEngineeringProfile,
    mpnn_model: Any,
    num_candidates: int,
    rng: np.random.Generator,
) -> List[Tuple[str, str]]:
    """Uses ProteinMPNN conditioned on `profile.target_pdb` to propose structure-stabilizing variants."""
    if profile.target_pdb is None:
        return []

    wt = profile.wildtype_sequence
    n = len(wt)
    mutable_set = set(profile.mutable_positions)
    fixed_all = [i for i in range(n) if i not in mutable_set]

    n_draws = max(2, min(num_candidates // 2, 8))
    des = mpnn_model.design_from_pdb(
        profile.target_pdb,
        chain_id=profile.chain_id,
        num_samples=n_draws,
        temperature=0.2,
        fixed_positions=fixed_all,
        omit_aas=profile.omit_aas,
        seed=int(rng.integers(0, 100000)),
    )

    proposals: List[Tuple[str, str]] = []
    seen = {wt}

    for full_seq in des["sequences"]:
        if len(full_seq) != n:
            continue
        diffs = [(i, full_seq[i]) for i in range(n) if full_seq[i] != wt[i] and i in mutable_set]
        if not diffs:
            continue
        # If ProteinMPNN mutated more positions than max_mutations, subsample subsets of its mutations
        if len(diffs) <= profile.max_mutations and len(diffs) >= profile.min_mutations:
            cand = _apply_mutations(wt, diffs)
            if cand not in seen:
                seen.add(cand)
                proposals.append((cand, "protein_mpnn"))
        else:
            for _ in range(3):
                k_hi = min(profile.max_mutations, len(diffs))
                k_lo = min(profile.min_mutations, k_hi)
                k = int(rng.integers(k_lo, k_hi + 1))
                sub_idx = rng.choice(len(diffs), size=k, replace=False)
                sub_muts = [diffs[int(j)] for j in sub_idx]
                cand = _apply_mutations(wt, sub_muts)
                if cand not in seen:
                    seen.add(cand)
                    proposals.append((cand, "protein_mpnn_subset"))
                if len(proposals) >= num_candidates:
                    break
        if len(proposals) >= num_candidates:
            break

    return proposals


def _progen2_proposals(
    profile: ProteinEngineeringProfile,
    progen2_model: Any,
    num_candidates: int,
    rng: np.random.Generator,
) -> List[Tuple[str, str]]:
    """Uses ProGen2 causal log-likelihoods to propose & filter evolutionary mutations."""
    wt = profile.wildtype_sequence
    omit_set = set(profile.omit_aas.upper())
    allowed_aas = [aa for aa in _STANDARD_AAS if aa not in omit_set]

    # Generate random profile-compliant candidates and keep the lowest-perplexity ones under ProGen2
    raw_pool: List[str] = []
    seen = {wt}
    target_pool = max(num_candidates * 2, 8)
    attempts = 0
    while len(raw_pool) < target_pool and attempts < target_pool * 10:
        attempts += 1
        k_hi = min(profile.max_mutations, len(profile.mutable_positions))
        k_lo = min(profile.min_mutations, k_hi)
        k = int(rng.integers(k_lo, k_hi + 1))
        positions = rng.choice(profile.mutable_positions, size=k, replace=False)
        muts = []
        for pos in positions:
            p = int(pos)
            choices = [a for a in allowed_aas if a != wt[p]]
            if choices:
                muts.append((p, choices[int(rng.integers(0, len(choices)))]))
        if muts:
            cand = _apply_mutations(wt, muts)
            if cand not in seen:
                seen.add(cand)
                raw_pool.append(cand)

    scored = []
    for seq in raw_pool:
        sc = progen2_model.score_sequence(seq)
        scored.append((sc["mean_nll"], seq))
    scored.sort(key=lambda x: x[0])
    return [(seq, "progen2_ranked") for _, seq in scored[:num_candidates]]


def _random_mutagenesis_proposals(
    profile: ProteinEngineeringProfile,
    num_candidates: int,
    rng: np.random.Generator,
    seed_sequences: Optional[Sequence[str]] = None,
) -> List[Tuple[str, str]]:
    """Generates profile-compliant random & recombination mutant proposals."""
    wt = profile.wildtype_sequence
    omit_set = set(profile.omit_aas.upper())
    allowed_aas = [aa for aa in _STANDARD_AAS if aa not in omit_set]
    parents = list(seed_sequences) if seed_sequences else [wt]

    proposals: List[Tuple[str, str]] = []
    seen = {wt}
    attempts = 0
    while len(proposals) < num_candidates and attempts < num_candidates * 15:
        attempts += 1
        # 40% crossover when multiple parents exist
        if len(parents) >= 2 and float(rng.random()) < 0.4:
            p1, p2 = rng.choice(len(parents), size=2, replace=False)
            s1, s2 = parents[int(p1)], parents[int(p2)]
            child = list(wt)
            for pos in profile.mutable_positions:
                child[pos] = s1[pos] if float(rng.random()) < 0.5 else s2[pos]
            cand = "".join(child)
            source = "recombination"
        else:
            parent = parents[int(rng.integers(0, len(parents)))]
            child = list(parent)
            n_step = int(rng.integers(1, min(3, max(2, profile.max_mutations)) + 1))
            k = min(n_step, len(profile.mutable_positions))
            positions = rng.choice(profile.mutable_positions, size=k, replace=False)
            for pos in positions:
                p = int(pos)
                choices = [a for a in allowed_aas if a != child[p]]
                if choices:
                    child[p] = choices[int(rng.integers(0, len(choices)))]
            cand = "".join(child)
            source = "mutagenesis"

        # Enforce mutation budget relative to WT
        diffs = [(i, cand[i]) for i in range(len(wt)) if cand[i] != wt[i]]
        if len(diffs) > profile.max_mutations:
            keep_idx = rng.choice(len(diffs), size=profile.max_mutations, replace=False)
            cand = _apply_mutations(wt, [diffs[int(j)] for j in keep_idx])
        elif len(diffs) < profile.min_mutations:
            continue

        if cand not in seen and profile.validate_variant(cand)["valid"]:
            seen.add(cand)
            proposals.append((cand, source))

    return proposals


def propose_candidates_multi_model(
    profile: ProteinEngineeringProfile,
    pool_size: int = 64,
    esm2_mlm_model: Optional[Any] = None,
    mpnn_model: Optional[Any] = None,
    progen2_model: Optional[Any] = None,
    seed_sequences: Optional[Sequence[str]] = None,
    seed: Optional[int] = None,
) -> List[Dict[str, str]]:
    """Generates a diverse pool of profile-compliant candidates across multiple model families."""
    rng = np.random.default_rng(seed)
    all_props: List[Tuple[str, str]] = []

    active_models = sum(
        1
        for m in (
            esm2_mlm_model,
            mpnn_model if profile.target_pdb is not None else None,
            progen2_model,
        )
        if m is not None
    )
    per_model = max(6, pool_size // max(active_models + 1, 1))

    if esm2_mlm_model is not None:
        all_props.extend(_esm2_position_proposals(profile, esm2_mlm_model, per_model, rng))
    if mpnn_model is not None and profile.target_pdb is not None:
        all_props.extend(_mpnn_structure_proposals(profile, mpnn_model, per_model, rng))
    if progen2_model is not None:
        all_props.extend(_progen2_proposals(profile, progen2_model, min(per_model, 16), rng))

    remaining = max(8, pool_size - len(all_props))
    all_props.extend(
        _random_mutagenesis_proposals(
            profile, remaining, rng, seed_sequences=seed_sequences
        )
    )

    # Deduplicate and validate strictly against profile constraints
    dedup: List[Dict[str, str]] = []
    seen = {profile.wildtype_sequence}
    for seq, source in all_props:
        if seq in seen:
            continue
        if profile.validate_variant(seq)["valid"]:
            seen.add(seq)
            dedup.append({"sequence": seq, "source": source})
    return dedup


def evolutionary_optimize_sequences(
    profile: ProteinEngineeringProfile,
    surrogate: FitnessSurrogateEnsemble,
    seed_sequences: Sequence[str],
    num_generations: int = 5,
    population_size: int = 32,
    strategy: str = "ucb",
    beta: float = 1.5,
    seed: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Surrogate-guided evolutionary search (recombination + mutation) discovering epistatic leads."""
    rng = np.random.default_rng(seed)
    wt = profile.wildtype_sequence

    # Initialize population with valid seeds + random mutants
    pop_map: Dict[str, str] = {}
    for s in seed_sequences:
        if s != wt and profile.validate_variant(s)["valid"]:
            pop_map[s] = "seed"
    if len(pop_map) < population_size:
        for seq, src in _random_mutagenesis_proposals(
            profile, population_size - len(pop_map), rng, seed_sequences=list(pop_map.keys()) or [wt]
        ):
            pop_map.setdefault(seq, src)

    evaluated: Dict[str, Dict[str, Any]] = {}

    for _gen in range(num_generations):
        to_score = [s for s in pop_map if s not in evaluated]
        if to_score:
            acq_out = surrogate.compute_acquisition(
                to_score, strategy=strategy, beta=beta, seed=int(rng.integers(0, 100000))
            )
            for i, s in enumerate(to_score):
                evaluated[s] = {
                    "sequence": s,
                    "source": pop_map[s],
                    "acquisition": float(acq_out["acquisition"][i]),
                    "pred_mean": {k: float(v[i]) for k, v in acq_out["mean"].items()},
                    "pred_std": {k: float(v[i]) for k, v in acq_out["std"].items()},
                }

        # Select top half elites as parents for next generation
        ranked = sorted(evaluated.values(), key=lambda x: x["acquisition"], reverse=True)
        elites = [r["sequence"] for r in ranked[: max(4, population_size // 2)]]

        # Mutate & recombine elites
        children = _random_mutagenesis_proposals(
            profile, population_size, rng, seed_sequences=elites
        )
        for seq, src in children:
            pop_map.setdefault(seq, f"evo_{src}")

    # Score any remaining un-evaluated children
    remaining = [s for s in pop_map if s not in evaluated]
    if remaining:
        acq_out = surrogate.compute_acquisition(
            remaining, strategy=strategy, beta=beta, seed=int(rng.integers(0, 100000))
        )
        for i, s in enumerate(remaining):
            evaluated[s] = {
                "sequence": s,
                "source": pop_map[s],
                "acquisition": float(acq_out["acquisition"][i]),
                "pred_mean": {k: float(v[i]) for k, v in acq_out["mean"].items()},
                "pred_std": {k: float(v[i]) for k, v in acq_out["std"].items()},
            }

    return sorted(evaluated.values(), key=lambda x: x["acquisition"], reverse=True)


def select_pareto_diverse_library(
    candidates: Sequence[Dict[str, Any]],
    objectives: Sequence[ObjectiveSpec],
    library_size: int = 24,
    min_hamming_distance: int = 1,
    exploration_fraction: float = 0.25,
    max_liability_severity: Optional[float] = None,
    exclude_sequences: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """Selects a balanced, diverse, Pareto-ranked screening library (Cradle-style).

    Balances exploitation (Pareto front + top acquisition score) with exploration
    (high epistemic uncertainty / diverse sequence neighborhoods) while enforcing
    minimum pairwise Hamming distance and chemical liability caps.
    """
    exclude_set = set(exclude_sequences) if exclude_sequences is not None else set()

    pool: List[Dict[str, Any]] = []
    for c in candidates:
        seq = c["sequence"]
        if seq in exclude_set:
            continue
        if max_liability_severity is not None:
            sev = c.get("liability_severity")
            if sev is None:
                sev = scan_sequence_liabilities(seq)["severity_score"]
            if sev > max_liability_severity:
                continue
        pool.append(dict(c))

    if not pool:
        return []

    # Compute Pareto ranks over multi-objective predicted means (or zero-shot sub-scores)
    if objectives and all("pred_mean" in c for c in pool):
        obj_mat = np.array(
            [[c["pred_mean"][o.name] for o in objectives] for c in pool],
            dtype=np.float64,
        )
        dirs = [o.direction for o in objectives]
        p_ranks = compute_pareto_ranks(obj_mat, dirs)
        for c, pr in zip(pool, p_ranks):
            c["pareto_rank"] = int(pr)
    else:
        for c in pool:
            c.setdefault("pareto_rank", 0)

    # Exploit ordering: Pareto front first, then acquisition / composite score descending
    exploit_order = sorted(
        pool,
        key=lambda c: (c["pareto_rank"], -float(c.get("acquisition", c.get("score", 0.0)))),
    )

    # Explore ordering: highest average normalized epistemic uncertainty first
    def _uncertainty(c: Dict[str, Any]) -> float:
        if "pred_std" in c and c["pred_std"]:
            return float(np.mean(list(c["pred_std"].values())))
        return float(c.get("acquisition", c.get("score", 0.0)))

    explore_order = sorted(pool, key=_uncertainty, reverse=True)

    n_explore = int(round(library_size * float(exploration_fraction)))
    n_exploit = max(1, library_size - n_explore)

    selected: List[Dict[str, Any]] = []
    selected_seqs: List[str] = []

    def _try_add(cand: Dict[str, Any], bucket: str) -> bool:
        seq = cand["sequence"]
        if seq in selected_seqs:
            return False
        if min_hamming_distance > 0:
            for existing in selected_seqs:
                if _hamming_distance(seq, existing) < min_hamming_distance:
                    return False
        cand["selection_bucket"] = bucket
        selected.append(cand)
        selected_seqs.append(seq)
        return True

    for c in exploit_order:
        if len(selected) >= n_exploit:
            break
        _try_add(c, "exploit_pareto")

    for c in explore_order:
        if len(selected) >= library_size:
            break
        _try_add(c, "explore_uncertain")

    # Backfill from exploit order if exploration didn't fill all slots
    if len(selected) < library_size:
        for c in exploit_order:
            if len(selected) >= library_size:
                break
            _try_add(c, "exploit_backfill")

    return selected


__all__ = [
    "reverse_translate_to_dna",
    "compute_pareto_ranks",
    "propose_candidates_multi_model",
    "evolutionary_optimize_sequences",
    "select_pareto_diverse_library",
]
