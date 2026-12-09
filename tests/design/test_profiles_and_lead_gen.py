"""Unit tests for protein-class profiles, 3D shells, liability scanning, Pareto sorting, and codon optimization."""

import os
import urllib.request

import numpy as np
import pytest

from keras_bio.design.lead_gen import (
    compute_pareto_ranks,
    reverse_translate_to_dna,
    select_pareto_diverse_library,
)
from keras_bio.design.profiles import (
    AntibodyProfile,
    BinderProfile,
    EnzymeProfile,
    GeneralProteinProfile,
    classify_buried_surface_residues,
    find_shell_residues,
    scan_sequence_liabilities,
)
from keras_bio.design.surrogate import ObjectiveSpec

_CODON_TO_AA = {
    "GCG": "A", "GCC": "A", "GCA": "A", "GCT": "A",
    "CGT": "R", "CGC": "R", "CGG": "R", "AGA": "R",
    "AAC": "N", "AAT": "N", "GAT": "D", "GAC": "D",
    "TGC": "C", "TGT": "C", "CAG": "Q", "CAA": "Q",
    "GAA": "E", "GAG": "E", "GGC": "G", "GGT": "G", "GGG": "G", "GGA": "G",
    "CAT": "H", "CAC": "H", "ATT": "I", "ATC": "I",
    "CTG": "L", "TTA": "L", "TTG": "L", "CTC": "L",
    "AAA": "K", "AAG": "K", "ATG": "M", "TTT": "F", "TTC": "F",
    "CCG": "P", "CCA": "P", "CCT": "P", "CCC": "P",
    "AGC": "S", "TCT": "S", "TCC": "S", "ACC": "T", "ACG": "T", "ACT": "T", "ACA": "T",
    "TGG": "W", "TAT": "Y", "TAC": "Y", "GTG": "V", "GTT": "V", "GTC": "V",
}


def _get_pdb_cached(pdb_id: str) -> str:
    cache_dir = os.path.expanduser("~/.keras/keras_bio/pdb_cache")
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"{pdb_id}.pdb")
    if not os.path.isfile(path):
        urllib.request.urlretrieve(f"https://files.rcsb.org/download/{pdb_id}.pdb", path)
    return path


def test_liability_scanner_all_motifs():
    # Construct sequence containing NG (deamidation), DG (isomerization), NAS (N-glyco),
    # DP (cleavage), unpaired C, M in focus region, hydrophobic stretch, and polybasic patch
    seq = "ANGDGNASTDPCAIIILMFWVKRKRKR"
    res = scan_sequence_liabilities(seq, focus_positions=[15])
    cats = res["counts"]
    assert cats.get("deamidation", 0) >= 1
    assert cats.get("isomerization", 0) >= 1
    assert cats.get("n_glycosylation", 0) >= 1
    assert cats.get("cleavage", 0) >= 1
    assert cats.get("unpaired_cysteine", 0) == 1
    assert cats.get("hydrophobic_patch", 0) >= 1
    assert cats.get("polybasic_patch", 0) >= 1
    assert res["severity_score"] > 5.0
    assert res["is_clean"] is False

    clean = scan_sequence_liabilities("AEQALKELAKELQAEK")
    assert clean["is_clean"] is True
    assert clean["severity_score"] == 0.0


def test_enzyme_profile_on_real_t4_lysozyme_2lzm():
    try:
        pdb_path = _get_pdb_cached("2LZM")
    except Exception as exc:
        pytest.skip(f"Skipping network-dependent 2LZM PDB test: {exc}")

    # T4 Lysozyme catalytic dyad: Glu11 (1-based) and Asp20 (1-based)
    act_prof = EnzymeProfile.from_pdb(
        pdb_path,
        catalytic_residues_1based=[11, 20],
        engineering_goal="activity",
        inner_radius=8.0,
        outer_radius=13.0,
    )
    assert act_prof.protein_type == "enzyme"
    assert 10 in act_prof.fixed_positions  # Glu11 (0-based 10)
    assert 19 in act_prof.fixed_positions  # Asp20 (0-based 19)
    assert act_prof.wildtype_sequence[10] == "E"
    assert act_prof.wildtype_sequence[19] == "D"
    assert len(act_prof.metadata["shells"]["first_shell"]) > 5
    assert 10 not in act_prof.mutable_positions
    assert 19 not in act_prof.mutable_positions

    # Mutating catalytic Glu11 must fail validation!
    bad = list(act_prof.wildtype_sequence)
    bad[10] = "A"
    v_bad = act_prof.validate_variant("".join(bad))
    assert v_bad["valid"] is False
    assert any("fixed_position_mutated" in msg for msg in v_bad["violations"])

    # Mutating a first-shell residue to Ala must pass!
    shell_pos = act_prof.mutable_positions[0]
    good = list(act_prof.wildtype_sequence)
    good[shell_pos] = "A" if good[shell_pos] != "A" else "V"
    v_good = act_prof.validate_variant("".join(good))
    assert v_good["valid"] is True
    assert v_good["num_mutations"] == 1

    # Solubility goal targets distal surface residues (disjoint from first shell)
    sol_prof = EnzymeProfile.from_pdb(
        pdb_path,
        catalytic_residues_1based=[11, 20],
        engineering_goal="solubility",
    )
    assert set(sol_prof.mutable_positions).isdisjoint(set(act_prof.metadata["shells"]["first_shell"]))
    assert len(sol_prof.mutable_positions) > 10


def test_antibody_binder_and_general_profiles():
    # Synthetic VHH nanobody with 2 conserved Cys and 3 CDR loops
    vhh = "EVQLVESGGGLVQAGGSLRLSCAASGRTFSSYAMGWFRQAPGKEREFVAAISWSGGSTYYADSVKGRFTISRDNAKNTVYLQMNSLKPEDTAVYYCAADRGGYWGQGTQVTVSS"
    ab = AntibodyProfile.from_cdrs(
        vhh,
        cdr_ranges_0based=[(25, 33), (50, 58), (96, 104)],
        engineering_goal="affinity",
        preserve_disulfides=True,
    )
    assert ab.protein_type == "antibody"
    # Conserved cysteines locked
    for i, ch in enumerate(vhh):
        if ch == "C":
            assert i in ab.fixed_positions
    # All mutable positions lie inside CDRs
    assert all(p in set(ab.focus_positions) for p in ab.mutable_positions)

    # Humanization locks CDRs and mutates framework
    ab_hum = AntibodyProfile.from_cdrs(
        vhh,
        cdr_ranges_0based=[(25, 33), (50, 58), (96, 104)],
        engineering_goal="humanization",
    )
    assert set(ab_hum.mutable_positions).isdisjoint(set(ab_hum.focus_positions))

    # Multi-chain BinderProfile
    def _complex_pdb():
        lines = []
        idx = 1
        for cid, x0 in [("A", 0.0), ("B", 5.5)]:
            for i in range(6):
                z = i * 3.8
                for an, dx, dy in [("N", -0.5, 0.0), ("CA", 0.0, 0.0), ("C", 0.5, 0.0), ("O", 0.8, 0.8)]:
                    lines.append(
                        f"ATOM  {idx:>5}  {an:<3} ALA {cid}{i+1:>4}    "
                        f"{x0+dx:>8.3f}{dy:>8.3f}{z:>8.3f}  1.00 90.00           {an[0]:>2}"
                    )
                    idx += 1
            lines.append("TER")
        lines.append("END")
        return "\n".join(lines) + "\n"

    bp = BinderProfile.from_complex_pdb(_complex_pdb(), target_chain="A", binder_chain="B", interface_only=True)
    assert bp.protein_type == "binder"
    assert len(bp.focus_positions) == 6
    assert len(bp.mutable_positions) == 6

    gp = GeneralProteinProfile.from_sequence("MKTIIALSYIFCLVFA", fixed_positions=[0])
    assert gp.fixed_positions == [0]
    assert 0 not in gp.mutable_positions


def test_pareto_ranks_and_diverse_library_selection():
    # 2 objectives: both maximize
    # 0: (10, 2) -> front 0
    # 1: (2, 10) -> front 0
    # 2: (6, 6)  -> front 0
    # 3: (5, 5)  -> dominated by 2 -> front 1
    # 4: (1, 1)  -> dominated by all -> front 2
    mat = np.array([[10, 2], [2, 10], [6, 6], [5, 5], [1, 1]], dtype=np.float32)
    ranks = compute_pareto_ranks(mat, ["maximize", "maximize"])
    assert list(ranks) == [0, 0, 0, 1, 2]

    objs = [ObjectiveSpec("act", "maximize"), ObjectiveSpec("tm", "maximize")]
    pool = [
        {"sequence": "AAAAAA", "pred_mean": {"act": 10.0, "tm": 2.0}, "pred_std": {"act": 0.2, "tm": 0.2}, "acquisition": 3.0},
        {"sequence": "AAAAAG", "pred_mean": {"act": 9.9, "tm": 2.0}, "pred_std": {"act": 0.2, "tm": 0.2}, "acquisition": 2.9},  # Hamming 1 from AAAAAA
        {"sequence": "GGGGGG", "pred_mean": {"act": 2.0, "tm": 10.0}, "pred_std": {"act": 0.3, "tm": 0.3}, "acquisition": 2.8},
        {"sequence": "VVVVVV", "pred_mean": {"act": 5.0, "tm": 5.0}, "pred_std": {"act": 2.5, "tm": 2.5}, "acquisition": 1.5},  # High uncertainty explore
    ]
    sel = select_pareto_diverse_library(
        pool,
        objectives=objs,
        library_size=3,
        min_hamming_distance=2,
        exploration_fraction=0.34,
    )
    seqs = [c["sequence"] for c in sel]
    assert len(seqs) == 3
    # AAAAAG should be skipped due to min_hamming_distance=2 from AAAAAA
    assert "AAAAAG" not in seqs
    assert "AAAAAA" in seqs
    assert "VVVVVV" in seqs  # selected in exploration bucket


def test_codon_reverse_translation_and_restriction_avoidance():
    # 'GL' can yield GGTCTC (BsaI) if naive; ensure avoided and back-translation matches
    seq = "MKTVRQERLKGLREFGSL"
    for host in ("ecoli", "human"):
        dna = reverse_translate_to_dna(seq, host=host)
        assert len(dna) == 3 * len(seq)
        for site in ("GGTCTC", "GAGACC", "GAATTC", "GGATCC"):
            assert site not in dna
        # Verify exact amino acid translation
        translated = "".join(_CODON_TO_AA[dna[i : i + 3]] for i in range(0, len(dna), 3))
        assert translated == seq
