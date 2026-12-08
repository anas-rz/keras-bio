"""Unit, parity, and real-protein tests for Step 3 scoring, filters, and samplers."""

import os
import urllib.request

from keras import ops
import numpy as np
import pytest

from keras_bio.design.samplers import esm2_gibbs_sample, hallucinate_protein
from keras_bio.design.scoring import (
    cluster_sequences_by_identity,
    compute_biophysical_properties,
    compute_esm2_pll,
    compute_pairwise_identity,
    filter_developability,
    score_mutations_esm2,
)
from keras_bio.protein.esm2 import (
    ESM2Config,
    ESM2ForMaskedLM,
    load_esm2_from_hf,
)
from keras_bio.structure.esmfold import ESMFoldConfig, ESMFoldModel
from keras_bio.structure.io import load_pdb, protein_to_sequence


def test_biophysical_properties_and_developability_filters():
    # Real Crambin (1CRN) sequence
    crambin = "TTCCPSIVARSNFNVCRLPGTPEAICATYTGCIIIPGATCPGDYAN"
    props = compute_biophysical_properties(crambin)
    assert props["length"] == 46
    assert 4500.0 < props["molecular_weight_da"] < 5000.0
    assert props["cysteine_count"] == 6
    assert 4.0 < props["isoelectric_point"] < 7.5

    ok = filter_developability(crambin, max_cysteines=6)
    assert ok["passed"] is True

    fail_cys = filter_developability(crambin, max_cysteines=2)
    assert fail_cys["passed"] is False
    assert any("cysteine" in r for r in fail_cys["reasons"])

    fail_hydro = filter_developability("IIIIIIIIIIII", max_hydrophobic_stretch=5)
    assert fail_hydro["passed"] is False
    assert any("hydrophobic_stretch" in r for r in fail_hydro["reasons"])


def test_sequence_identity_and_clustering():
    seqs = ["ACDEFGHIKL", "ACDEFGHIKM", "WWWWWWWWWW"]
    assert compute_pairwise_identity(seqs[0], seqs[1]) == pytest.approx(0.9)
    clusters = cluster_sequences_by_identity(seqs, threshold=0.8)
    assert clusters == [[0, 1], [2]]


def test_esm2_pll_mutations_and_gibbs_tiny():
    cfg = ESM2Config(
        vocab_size=33,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
    )
    model = ESM2ForMaskedLM(cfg)
    seq = "MKTVRQERLK"

    pll_res = compute_esm2_pll(seq, model, batch_size=4)
    assert pll_res["per_residue_log_probs"].shape == (len(seq),)
    assert pll_res["pll"] < 0.0
    assert pll_res["pseudo_perplexity"] >= 1.0

    mut_masked = score_mutations_esm2(seq, ["M1A", "M1A:K2R"], model, strategy="masked_marginal")
    mut_wt = score_mutations_esm2(seq, ["M1A", "M1A:K2R"], model, strategy="wt_marginal")
    assert len(mut_masked) == 2
    assert len(mut_wt) == 2
    assert mut_masked[0]["mutated_sequence"] == "AKTVRQERLK"
    assert mut_masked[1]["mutated_sequence"] == "ARTVRQERLK"

    # Gibbs diversification with fixed prefix
    gibbs = esm2_gibbs_sample(
        seq,
        model,
        num_steps=4,
        num_samples=2,
        fixed_positions=[0, 1, 2],
        omit_aas="C",
        seed=42,
    )
    assert len(gibbs["sequences"]) == 2
    for s in gibbs["sequences"]:
        assert len(s) == len(seq)
        assert s[:3] == seq[:3]
        assert "C" not in s[3:]

    # De novo generation from integer length
    denovo = esm2_gibbs_sample(8, model, num_steps=8, num_samples=1, seed=7)
    assert len(denovo["sequences"][0]) == 8


def test_esmfold_mcmc_hallucination_tiny():
    cfg = ESMFoldConfig.from_preset("esmfold_tiny")
    model = ESMFoldModel(cfg)

    res = hallucinate_protein(
        "MLKN",
        model,
        num_steps=2,
        num_recycles=0,
        fixed_positions=[0],
        seed=42,
    )
    assert len(res["best_sequence"]) == 4
    assert res["best_sequence"][0] == "M"
    assert "ATOM" in res["best_pdb"]
    assert len(res["trajectory"]) == 3


def test_esm2_pll_exact_parity_pretrained_on_real_1crn():
    """Verifies exact ESM-2 PLL parity (< 1e-4) against HF PyTorch on real 1CRN protein."""
    try:
        import torch
        from transformers import AutoTokenizer, EsmForMaskedLM as HFEsmForMaskedLM

        cache_dir = os.path.expanduser("~/.keras/keras_bio/pdb_cache")
        os.makedirs(cache_dir, exist_ok=True)
        pdb_path = os.path.join(cache_dir, "1CRN.pdb")
        if not os.path.isfile(pdb_path):
            urllib.request.urlretrieve("https://files.rcsb.org/download/1CRN.pdb", pdb_path)

        hf_id = "facebook/esm2_t6_8M_UR50D"
        pt_model = HFEsmForMaskedLM.from_pretrained(hf_id).eval()
        pt_tok = AutoTokenizer.from_pretrained(hf_id)
        k_model = load_esm2_from_hf(ESM2ForMaskedLM, hf_id)
    except Exception as exc:
        pytest.skip(f"Skipping network-dependent ESM-2 pretrained parity test: {exc}")

    prot = load_pdb(pdb_path)
    seq = protein_to_sequence(prot)[:16]  # 16-residue N-terminal segment for fast CI

    k_pll = compute_esm2_pll(seq, k_model, batch_size=8)

    enc = pt_tok(seq, return_tensors="pt")
    base_ids = enc["input_ids"][0]
    pt_per_res = []
    with torch.no_grad():
        for i in range(len(seq)):
            m = base_ids.clone()
            m[i + 1] = pt_tok.mask_token_id
            logits = pt_model(m.unsqueeze(0)).logits
            lp = torch.log_softmax(logits[0, i + 1], dim=-1)
            pt_per_res.append(lp[base_ids[i + 1]].item())
    pt_per_res = np.array(pt_per_res, dtype=np.float32)

    max_diff = float(np.max(np.abs(pt_per_res - k_pll["per_residue_log_probs"])))
    assert max_diff < 1e-4, f"ESM-2 PLL max diff too large: {max_diff}"
