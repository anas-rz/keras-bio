"""Protein-class engineering profiles, 3D active-site shell detection, and liability scanners.

Supports tailored engineering workflows across diverse protein families:
- Enzymes (`EnzymeProfile`): catalytic residue locking + 3D active-site shell targeting
  for activity, selectivity, thermostability, or solubility engineering.
- Antibodies / Nanobodies (`AntibodyProfile`): CDR loop targeting, conserved disulfide
  preservation, and antibody chemical/immunogenicity liability scanning.
- Protein Binders (`BinderProfile`): multi-chain interface contact detection & paratope design.
- General / Industrial Proteins (`GeneralProteinProfile`): surface vs. buried core
  classification for solubility, expression, and stability optimization.
"""

from dataclasses import asdict, dataclass, field
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from keras_bio.structure.io import (
    extract_backbone_coords,
    parse_pdb_chains,
    pdb_to_protein,
    protein_to_sequence,
)

# Chemical & biophysical liability motifs
_DEAMIDATION_MOTIFS = ("NG", "NS", "NT", "NH")
_ISOMERIZATION_MOTIFS = ("DG", "DS", "DT", "DD")
_CLEAVAGE_MOTIFS = ("DP",)
_NGLYCO_PATTERN = re.compile(r"N[^P][ST]")
_HYDROPHOBIC_SET = set("AILMFWV")
_POSITIVE_SET = set("KRH")


def scan_sequence_liabilities(
    sequence: str,
    focus_positions: Optional[Sequence[int]] = None,
    penalize_unpaired_cys: bool = True,
    max_hydrophobic_run: int = 6,
    polybasic_window: int = 6,
    polybasic_threshold: int = 4,
) -> Dict[str, Any]:
    """Scans a protein sequence for chemical, structural, and developability liabilities.

    Detects:
    - Asn deamidation (`NG`, `NS`, `NT`, `NH`)
    - Asp isomerization (`DG`, `DS`, `DT`, `DD`)
    - N-linked glycosylation sequons (`N[^P][ST]`)
    - Acid-labile cleavage (`DP`)
    - Oxidation-prone Met/Trp (`M`, `W`) in `focus_positions` (e.g. CDRs or active-site loops)
    - Unpaired cysteines (odd cysteine count)
    - Hydrophobic aggregation stretches & polybasic polyreactivity patches

    Args:
        sequence: 1-letter amino acid sequence string.
        focus_positions: Optional 0-based indices (e.g. CDRs or active-site shell) where
            oxidation liabilities (`M`, `W`) are flagged.
        penalize_unpaired_cys: Flag odd cysteine counts as unpaired disulfide risk.
        max_hydrophobic_run: Minimum consecutive hydrophobic residues to flag.
        polybasic_window: Sliding window length for positive charge patch detection.
        polybasic_threshold: Minimum `K/R/H` residues in window to flag polyreactivity.

    Returns:
        Dictionary containing `liabilities` (list of hit dicts), `counts` (per-category),
        `total_liabilities`, `severity_score` (lower is better), and `is_clean`.
    """
    seq = sequence.strip().upper()
    n = len(seq)
    focus_set = set(focus_positions) if focus_positions is not None else None
    hits: List[Dict[str, Any]] = []

    # 2-mer chemical liabilities
    for i in range(max(0, n - 1)):
        dimer = seq[i : i + 2]
        if dimer in _DEAMIDATION_MOTIFS:
            sev = 2.0 if dimer in ("NG", "NS") else 1.0
            hits.append(
                {"type": "deamidation", "position": i, "motif": dimer, "severity": sev}
            )
        if dimer in _ISOMERIZATION_MOTIFS:
            sev = 2.0 if dimer in ("DG", "DS") else 1.0
            hits.append(
                {"type": "isomerization", "position": i, "motif": dimer, "severity": sev}
            )
        if dimer in _CLEAVAGE_MOTIFS:
            hits.append(
                {"type": "cleavage", "position": i, "motif": dimer, "severity": 1.0}
            )

    # N-linked glycosylation sequons N-X-S/T (X != P)
    for m in _NGLYCO_PATTERN.finditer(seq):
        hits.append(
            {
                "type": "n_glycosylation",
                "position": m.start(),
                "motif": m.group(0),
                "severity": 2.5,
            }
        )

    # Oxidation hotspots in focus regions (CDRs / active-site pocket)
    if focus_set is not None:
        for i in sorted(focus_set):
            if 0 <= i < n and seq[i] in ("M", "W"):
                hits.append(
                    {
                        "type": "oxidation",
                        "position": i,
                        "motif": seq[i],
                        "severity": 1.0 if seq[i] == "M" else 0.75,
                    }
                )

    # Unpaired cysteines
    cys_positions = [i for i, ch in enumerate(seq) if ch == "C"]
    if penalize_unpaired_cys and (len(cys_positions) % 2 == 1):
        hits.append(
            {
                "type": "unpaired_cysteine",
                "position": cys_positions[-1],
                "motif": "C",
                "severity": 3.0,
            }
        )

    # Consecutive hydrophobic stretch
    run_start = -1
    run_len = 0
    for i, ch in enumerate(seq):
        if ch in _HYDROPHOBIC_SET:
            if run_len == 0:
                run_start = i
            run_len += 1
        else:
            if run_len >= max_hydrophobic_run:
                hits.append(
                    {
                        "type": "hydrophobic_patch",
                        "position": run_start,
                        "motif": seq[run_start : run_start + run_len],
                        "severity": 1.5,
                    }
                )
            run_len = 0
    if run_len >= max_hydrophobic_run:
        hits.append(
            {
                "type": "hydrophobic_patch",
                "position": run_start,
                "motif": seq[run_start : run_start + run_len],
                "severity": 1.5,
            }
        )

    # Polybasic patch (polyreactivity / non-specific binding risk)
    if n >= polybasic_window:
        i = 0
        while i <= n - polybasic_window:
            window = seq[i : i + polybasic_window]
            if sum(1 for ch in window if ch in _POSITIVE_SET) >= polybasic_threshold:
                hits.append(
                    {
                        "type": "polybasic_patch",
                        "position": i,
                        "motif": window,
                        "severity": 1.5,
                    }
                )
                i += polybasic_window
            else:
                i += 1

    counts: Dict[str, int] = {}
    severity_total = 0.0
    for h in hits:
        counts[h["type"]] = counts.get(h["type"], 0) + 1
        severity_total += float(h["severity"])

    return {
        "liabilities": hits,
        "counts": counts,
        "total_liabilities": len(hits),
        "severity_score": float(severity_total),
        "is_clean": len(hits) == 0,
    }


def find_shell_residues(
    backbone_coords: np.ndarray,
    anchor_positions: Sequence[int],
    inner_radius: float = 7.0,
    outer_radius: float = 12.0,
    mask: Optional[np.ndarray] = None,
) -> Dict[str, List[int]]:
    """Partitions residues into 3D concentric shells around anchor (e.g. catalytic) sites.

    Args:
        backbone_coords: `[L, 4, 3]` (`[N, CA, C, O]`) or `[L, 3]` (`CA`) coordinates.
        anchor_positions: 0-based indices of catalytic / active-site anchor residues.
        inner_radius: Distance cutoff in Angstroms for first-shell residues.
        outer_radius: Distance cutoff in Angstroms for second-shell residues.
        mask: Optional `[L]` validity mask.

    Returns:
        Dictionary with 0-based sorted index lists: `anchor`, `first_shell`,
        `second_shell`, and `distal`.
    """
    arr = np.asarray(backbone_coords, dtype=np.float32)
    ca = arr[:, 1, :] if arr.ndim == 3 else arr
    n = ca.shape[0]
    anchor_set = {int(i) for i in anchor_positions if 0 <= int(i) < n}
    if not anchor_set:
        raise ValueError("`anchor_positions` must contain at least one valid 0-based index.")

    valid = np.ones((n,), dtype=bool) if mask is None else (np.asarray(mask) > 0.5)
    anchor_list = sorted(anchor_set)
    anchor_ca = ca[anchor_list]  # [M, 3]

    # Minimum distance from each residue CA to any anchor CA
    diff = ca[:, None, :] - anchor_ca[None, :, :]  # [L, M, 3]
    min_dist = np.min(np.sqrt(np.sum(diff ** 2, axis=-1)), axis=-1)

    first_shell: List[int] = []
    second_shell: List[int] = []
    distal: List[int] = []

    for i in range(n):
        if i in anchor_set or not valid[i]:
            continue
        d = float(min_dist[i])
        if d <= inner_radius:
            first_shell.append(i)
        elif d <= outer_radius:
            second_shell.append(i)
        else:
            distal.append(i)

    return {
        "anchor": anchor_list,
        "first_shell": first_shell,
        "second_shell": second_shell,
        "distal": distal,
    }


def classify_buried_surface_residues(
    backbone_coords: np.ndarray,
    radius: float = 10.0,
    buried_neighbor_threshold: int = 16,
    mask: Optional[np.ndarray] = None,
) -> Dict[str, List[int]]:
    """Classifies residues as buried core vs. solvent-exposed surface via C-alpha neighbor density.

    Args:
        backbone_coords: `[L, 4, 3]` or `[L, 3]` coordinates.
        radius: Neighbor sphere radius in Angstroms (default `10.0`).
        buried_neighbor_threshold: C-alpha neighbor count cutoff separating buried vs surface.
        mask: Optional `[L]` validity mask.

    Returns:
        Dictionary with `buried`, `surface`, and `neighbor_counts`.
    """
    arr = np.asarray(backbone_coords, dtype=np.float32)
    ca = arr[:, 1, :] if arr.ndim == 3 else arr
    n = ca.shape[0]
    valid = np.ones((n,), dtype=bool) if mask is None else (np.asarray(mask) > 0.5)

    diff = ca[:, None, :] - ca[None, :, :]
    dist = np.sqrt(np.sum(diff ** 2, axis=-1))
    valid_2d = valid[:, None] & valid[None, :]
    neighbors = np.sum((dist <= radius) & (dist > 1e-4) & valid_2d, axis=-1)

    buried = [i for i in range(n) if valid[i] and neighbors[i] >= buried_neighbor_threshold]
    surface = [i for i in range(n) if valid[i] and neighbors[i] < buried_neighbor_threshold]
    return {
        "buried": buried,
        "surface": surface,
        "neighbor_counts": neighbors.astype(np.int32).tolist(),
    }


@dataclass
class ProteinEngineeringProfile:
    """Base protein engineering specification defining constraints, mutable sites, and goals.

    Args:
        name: Human-readable protein/campaign name.
        protein_type: One of `"enzyme"`, `"antibody"`, `"binder"`, `"general"`.
        wildtype_sequence: Starting 1-letter wild-type amino acid sequence.
        engineering_goal: Target engineering focus (e.g. `"activity"`, `"thermostability"`,
            `"solubility"`, `"affinity"`, `"developability"`, `"all"`).
        fixed_positions: 0-based residue indices hard-locked to wild-type.
        mutable_positions: 0-based residue indices permitted for mutagenesis.
        focus_positions: 0-based positions of special interest (e.g. CDRs or active-site shell)
            used for liability checks and prioritized proposals.
        omit_aas: Amino acids globally disallowed in designed mutations (e.g. `"XC"`).
        min_mutations: Minimum mutations per designed variant (for mutant libraries).
        max_mutations: Maximum mutations per designed variant.
        target_pdb: Optional PDB string or file path for structure-aware models.
        chain_id: Optional target chain ID in `target_pdb`.
        metadata: Optional domain-specific metadata (e.g. shell breakdown, CDR spans).
    """

    name: str
    protein_type: str
    wildtype_sequence: str
    engineering_goal: str = "all"
    fixed_positions: List[int] = field(default_factory=list)
    mutable_positions: List[int] = field(default_factory=list)
    focus_positions: List[int] = field(default_factory=list)
    omit_aas: str = "X"
    min_mutations: int = 1
    max_mutations: int = 6
    target_pdb: Optional[str] = None
    chain_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.wildtype_sequence = self.wildtype_sequence.strip().upper()
        n = len(self.wildtype_sequence)
        fixed_set = {i for i in self.fixed_positions if 0 <= i < n}
        self.fixed_positions = sorted(fixed_set)
        if not self.mutable_positions:
            self.mutable_positions = [i for i in range(n) if i not in fixed_set]
        else:
            self.mutable_positions = sorted(
                {i for i in self.mutable_positions if 0 <= i < n and i not in fixed_set}
            )

    def validate_variant(self, sequence: str) -> Dict[str, Any]:
        """Checks whether a candidate variant respects all profile constraints and scans liabilities."""
        seq = sequence.strip().upper()
        wt = self.wildtype_sequence
        violations: List[str] = []

        if len(seq) != len(wt):
            violations.append(f"length_mismatch({len(seq)}!={len(wt)})")
            return {
                "valid": False,
                "violations": violations,
                "num_mutations": -1,
                "mutations": [],
                "liabilities": scan_sequence_liabilities(seq),
            }

        mutations: List[str] = []
        fixed_set = set(self.fixed_positions)
        mutable_set = set(self.mutable_positions)
        omit_set = set(self.omit_aas.upper())

        for i, (w, m) in enumerate(zip(wt, seq)):
            if w != m:
                mutations.append(f"{w}{i + 1}{m}")
                if i in fixed_set:
                    violations.append(f"fixed_position_mutated({w}{i + 1}{m})")
                elif i not in mutable_set:
                    violations.append(f"non_mutable_position({w}{i + 1}{m})")
                if m in omit_set:
                    violations.append(f"disallowed_aa({w}{i + 1}{m})")

        n_mut = len(mutations)
        if n_mut < self.min_mutations:
            violations.append(f"too_few_mutations({n_mut}<{self.min_mutations})")
        if n_mut > self.max_mutations:
            violations.append(f"too_many_mutations({n_mut}>{self.max_mutations})")

        liab = scan_sequence_liabilities(
            seq,
            focus_positions=self.focus_positions or None,
            penalize_unpaired_cys=(self.protein_type in ("antibody", "binder", "general")),
        )
        return {
            "valid": len(violations) == 0,
            "violations": violations,
            "num_mutations": n_mut,
            "mutations": mutations,
            "liabilities": liab,
        }

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class EnzymeProfile(ProteinEngineeringProfile):
    """Specialized engineering profile for enzymes with catalytic-site protection and 3D shells."""

    @classmethod
    def from_pdb(
        cls,
        pdb_str_or_path: str,
        catalytic_residues_1based: Sequence[int],
        name: str = "enzyme_campaign",
        chain_id: Optional[str] = None,
        engineering_goal: str = "activity",
        inner_radius: float = 8.0,
        outer_radius: float = 13.0,
        min_mutations: int = 1,
        max_mutations: int = 5,
        omit_aas: str = "XC",
    ) -> "EnzymeProfile":
        """Builds an enzyme profile directly from a crystal/AlphaFold/ESMFold PDB structure.

        Automatically locks catalytic residues (`catalytic_residues_1based`) and selects
        the appropriate 3D mutagenesis region based on `engineering_goal`:
        - `"activity"` / `"selectivity"`: first-shell + second-shell pocket around catalytic site.
        - `"thermostability"`: second-shell + buried distal core (avoids disrupting catalysis).
        - `"solubility"` / `"expression"`: distal solvent-exposed surface residues.
        - `"all"`: all non-catalytic residues.
        """
        prot = pdb_to_protein(pdb_str_or_path, chain_id=chain_id)
        wt_seq = protein_to_sequence(prot)
        bb, mask = extract_backbone_coords(prot)

        # Map 1-based PDB residue numbers (or 1-based positional indices) to 0-based array indices
        res_num_to_idx = {int(r): i for i, r in enumerate(prot.residue_index)}
        cat_0based: List[int] = []
        for r1 in catalytic_residues_1based:
            if int(r1) in res_num_to_idx:
                cat_0based.append(res_num_to_idx[int(r1)])
            elif 1 <= int(r1) <= len(wt_seq):
                cat_0based.append(int(r1) - 1)

        shells = find_shell_residues(
            bb, cat_0based, inner_radius=inner_radius, outer_radius=outer_radius, mask=mask
        )
        exposure = classify_buried_surface_residues(bb, mask=mask)

        goal = engineering_goal.lower()
        if goal in ("activity", "selectivity"):
            mutable = sorted(set(shells["first_shell"] + shells["second_shell"]))
            focus = shells["first_shell"]
        elif goal == "thermostability":
            # Lock catalytic + immediate first shell, mutate second shell & distal
            mutable = sorted(set(shells["second_shell"] + shells["distal"]))
            focus = shells["first_shell"]
        elif goal in ("solubility", "expression"):
            surface_set = set(exposure["surface"])
            mutable = sorted(i for i in shells["distal"] if i in surface_set)
            if not mutable:
                mutable = shells["distal"]
            focus = mutable
        else:
            mutable = [i for i in range(len(wt_seq)) if i not in set(cat_0based)]
            focus = shells["first_shell"]

        fixed = sorted(set(cat_0based))
        return cls(
            name=name,
            protein_type="enzyme",
            wildtype_sequence=wt_seq,
            engineering_goal=goal,
            fixed_positions=fixed,
            mutable_positions=mutable,
            focus_positions=focus,
            omit_aas=omit_aas,
            min_mutations=min_mutations,
            max_mutations=max_mutations,
            target_pdb=pdb_str_or_path,
            chain_id=prot.chain_tag,
            metadata={
                "catalytic_0based": fixed,
                "shells": shells,
                "exposure": {"buried": exposure["buried"], "surface": exposure["surface"]},
            },
        )


class AntibodyProfile(ProteinEngineeringProfile):
    """Specialized profile for antibodies/nanobodies (VH/VL/VHH) with CDR targeting."""

    @classmethod
    def from_cdrs(
        cls,
        wildtype_sequence: str,
        cdr_ranges_0based: Sequence[Tuple[int, int]],
        name: str = "antibody_campaign",
        engineering_goal: str = "affinity",
        preserve_disulfides: bool = True,
        min_mutations: int = 1,
        max_mutations: int = 6,
        omit_aas: str = "XC",
        target_pdb: Optional[str] = None,
    ) -> "AntibodyProfile":
        """Builds an antibody/nanobody engineering profile from CDR loop index spans.

        - `"affinity"` / `"specificity"`: locks framework & conserved Cys; mutates CDR loops.
        - `"developability"`: focuses on liability positions & CDRs while locking Cys.
        - `"humanization"`: locks CDR loops; mutates framework residues.
        """
        seq = wildtype_sequence.strip().upper()
        n = len(seq)
        cdr_positions: List[int] = []
        for start, end in cdr_ranges_0based:
            cdr_positions.extend(range(max(0, start), min(n, end)))
        cdr_set = set(cdr_positions)
        framework_positions = [i for i in range(n) if i not in cdr_set]

        cys_positions = [i for i, ch in enumerate(seq) if ch == "C"] if preserve_disulfides else []
        goal = engineering_goal.lower()

        if goal == "humanization":
            fixed = sorted(cdr_set | set(cys_positions))
            mutable = [i for i in framework_positions if i not in set(cys_positions)]
        else:
            fixed = sorted(set(framework_positions) | set(cys_positions))
            mutable = [i for i in sorted(cdr_set) if i not in set(cys_positions)]

        return cls(
            name=name,
            protein_type="antibody",
            wildtype_sequence=seq,
            engineering_goal=goal,
            fixed_positions=fixed,
            mutable_positions=mutable,
            focus_positions=sorted(cdr_set),
            omit_aas=omit_aas,
            min_mutations=min_mutations,
            max_mutations=max_mutations,
            target_pdb=target_pdb,
            metadata={"cdr_ranges_0based": [list(r) for r in cdr_ranges_0based]},
        )


class BinderProfile(ProteinEngineeringProfile):
    """Specialized profile for de novo or affinity-matured protein binders."""

    @classmethod
    def from_complex_pdb(
        cls,
        complex_pdb: str,
        target_chain: str = "A",
        binder_chain: str = "B",
        name: str = "binder_campaign",
        interface_cutoff: float = 8.0,
        interface_only: bool = False,
        min_mutations: int = 1,
        max_mutations: int = 8,
        omit_aas: str = "XC",
    ) -> "BinderProfile":
        """Builds a binder engineering profile from a target+binder complex PDB."""
        chains = parse_pdb_chains(complex_pdb)
        if target_chain not in chains or binder_chain not in chains:
            raise KeyError(
                f"Expected chains '{target_chain}' and '{binder_chain}', found {list(chains.keys())}."
            )
        target_prot = chains[target_chain]
        binder_prot = chains[binder_chain]
        target_bb, _ = extract_backbone_coords(target_prot)
        binder_bb, _ = extract_backbone_coords(binder_prot)
        binder_seq = protein_to_sequence(binder_prot)

        # Find binder residues within interface_cutoff of any target CA
        diff = binder_bb[:, 1, :][:, None, :] - target_bb[:, 1, :][None, :, :]
        min_d = np.min(np.sqrt(np.sum(diff ** 2, axis=-1)), axis=-1)
        interface_pos = [int(i) for i in range(len(binder_seq)) if min_d[i] <= interface_cutoff]

        if interface_only and interface_pos:
            mutable = interface_pos
            fixed = [i for i in range(len(binder_seq)) if i not in set(interface_pos)]
        else:
            mutable = list(range(len(binder_seq)))
            fixed = []

        return cls(
            name=name,
            protein_type="binder",
            wildtype_sequence=binder_seq,
            engineering_goal="affinity",
            fixed_positions=fixed,
            mutable_positions=mutable,
            focus_positions=interface_pos,
            omit_aas=omit_aas,
            min_mutations=min_mutations,
            max_mutations=max_mutations,
            target_pdb=complex_pdb,
            chain_id=binder_chain,
            metadata={
                "target_chain": target_chain,
                "binder_chain": binder_chain,
                "target_sequence": protein_to_sequence(target_prot),
                "interface_positions": interface_pos,
            },
        )


class GeneralProteinProfile(ProteinEngineeringProfile):
    """Engineering profile for general industrial/therapeutic proteins (stability, solubility, expression)."""

    @classmethod
    def from_pdb(
        cls,
        pdb_str_or_path: str,
        name: str = "protein_campaign",
        chain_id: Optional[str] = None,
        engineering_goal: str = "thermostability",
        fixed_positions: Optional[Sequence[int]] = None,
        min_mutations: int = 1,
        max_mutations: int = 6,
        omit_aas: str = "XC",
    ) -> "GeneralProteinProfile":
        prot = pdb_to_protein(pdb_str_or_path, chain_id=chain_id)
        wt_seq = protein_to_sequence(prot)
        bb, mask = extract_backbone_coords(prot)
        exposure = classify_buried_surface_residues(bb, mask=mask)
        fixed_set = set(fixed_positions) if fixed_positions is not None else set()

        goal = engineering_goal.lower()
        if goal in ("solubility", "expression"):
            mutable = [i for i in exposure["surface"] if i not in fixed_set]
        elif goal == "core_stability":
            mutable = [i for i in exposure["buried"] if i not in fixed_set]
        else:
            mutable = [i for i in range(len(wt_seq)) if i not in fixed_set]

        return cls(
            name=name,
            protein_type="general",
            wildtype_sequence=wt_seq,
            engineering_goal=goal,
            fixed_positions=sorted(fixed_set),
            mutable_positions=mutable,
            focus_positions=mutable,
            omit_aas=omit_aas,
            min_mutations=min_mutations,
            max_mutations=max_mutations,
            target_pdb=pdb_str_or_path,
            chain_id=prot.chain_tag,
            metadata={"exposure": {"buried": exposure["buried"], "surface": exposure["surface"]}},
        )

    @classmethod
    def from_sequence(
        cls,
        wildtype_sequence: str,
        name: str = "protein_campaign",
        engineering_goal: str = "all",
        fixed_positions: Optional[Sequence[int]] = None,
        min_mutations: int = 1,
        max_mutations: int = 6,
        omit_aas: str = "X",
    ) -> "GeneralProteinProfile":
        return cls(
            name=name,
            protein_type="general",
            wildtype_sequence=wildtype_sequence,
            engineering_goal=engineering_goal,
            fixed_positions=list(fixed_positions) if fixed_positions else [],
            omit_aas=omit_aas,
            min_mutations=min_mutations,
            max_mutations=max_mutations,
        )


__all__ = [
    "scan_sequence_liabilities",
    "find_shell_residues",
    "classify_buried_surface_residues",
    "ProteinEngineeringProfile",
    "EnzymeProfile",
    "AntibodyProfile",
    "BinderProfile",
    "GeneralProteinProfile",
]
