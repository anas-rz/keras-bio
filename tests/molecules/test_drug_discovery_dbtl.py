"""Tests for small-molecule multi-round DBTL drug discovery workflow."""

import csv
import os
import tempfile

import numpy as np

from keras_bio.molecules.chemberta import ChemBERTaConfig, ChemBERTaForMaskedLM
from keras_bio.molecules.discovery import (
    DrugCampaignConfig,
    DrugDiscoveryCampaign,
    DrugDiscoveryProfile,
    DrugObjectiveSpec,
    MultiModalMoleculeFeaturizer,
    propose_analog_candidates,
)
from keras_bio.molecules.featurizer import compute_molecular_properties
from keras_bio.molecules.gnn import MPNNConfig, MPNNModel
from keras_bio.molecules.molformer import MolFormerConfig, MolFormerForMaskedLM


def test_drug_discovery_profiles_and_guardrails():
    oral = DrugDiscoveryProfile.oral_drug()
    cns = DrugDiscoveryProfile.cns_drug()
    frag = DrugDiscoveryProfile.fragment_hit()

    assert oral.evaluate("CC(=O)Oc1ccccc1C(=O)O")["passes"]  # Aspirin
    assert oral.evaluate("CC(C)Cc1ccc(C(C)C(=O)O)cc1")["passes"]  # Ibuprofen
    assert not oral.evaluate("c1ccc([N+](=O)[O-])cc1")["passes"]  # Nitro alert rejected
    assert not oral.evaluate("C(((")["passes"]  # Invalid SMILES rejected

    # Fragment hit rejects large drug (Imatinib MW ~494 > 300)
    imatinib = "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1"
    assert not frag.evaluate(imatinib)["passes"]
    # CNS profile has stricter TPSA <= 90 and MW <= 420
    assert cns.max_tpsa == 90.0
    assert cns.evaluate("CC(=O)Nc1ccc(O)cc1")["passes"]  # Paracetamol


def test_multimodal_featurizer_and_multi_round_drug_dbtl_campaign():
    """End-to-end Round 0 (zero-shot) -> CSV assay ingestion -> Round 1 (active learning) -> export."""
    # Lightweight multi-model stack: ChemBERTa + MolFormer + 2D MPNN + Morgan FP + descriptors
    cb_cfg = ChemBERTaConfig(
        vocab_size=600,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        intermediate_size=64,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
    )
    cb_mlm = ChemBERTaForMaskedLM(cb_cfg)

    mf_cfg = MolFormerConfig(
        vocab_size=2362,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        intermediate_size=32,
        num_random_features=8,
        deterministic_eval=True,
        hidden_dropout_prob=0.0,
        embedding_dropout_prob=0.0,
    )
    mf_mlm = MolFormerForMaskedLM(mf_cfg)
    mpnn = MPNNModel(MPNNConfig(hidden_dim=24, num_layers=2, num_tasks=1))

    featurizer = MultiModalMoleculeFeaturizer(
        chemberta_model=cb_mlm,
        molformer_model=mf_mlm,
        mpnn_model=mpnn,
        use_morgan_fp=True,
        fp_bits=64,
        use_descriptors=True,
    )
    feats = featurizer.featurize(["CC(=O)Oc1ccccc1C(=O)O", "CC(C)Cc1ccc(C(C)C(=O)O)cc1"])
    # 11 descriptors + 64 fp + 32 chemberta + 32 molformer + 48 mpnn(mean_max) = 187
    assert feats.shape == (2, 187)
    assert np.all(np.isfinite(feats))

    leads = [
        "CC(=O)Oc1ccccc1C(=O)O",         # Aspirin
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1",    # Ibuprofen
        "CC(=O)Nc1ccc(O)cc1",            # Paracetamol
    ]
    objectives = [
        DrugObjectiveSpec(name="potency_pIC50", direction="maximize", weight=1.5),
        DrugObjectiveSpec(name="solubility_logS", direction="maximize", weight=1.0),
    ]
    profile = DrugDiscoveryProfile.oral_drug(min_qed=0.35)
    cfg = DrugCampaignConfig(
        campaign_name="KinaseLeadOpt",
        library_size=8,
        ensemble_size=3,
        surrogate_hidden_dim=32,
        surrogate_epochs=25,
        evolution_generations=2,
        candidate_pool_size=40,
        seed=7,
    )

    campaign = DrugDiscoveryCampaign(
        lead_smiles=leads,
        objectives=objectives,
        profile=profile,
        config=cfg,
        featurizer=featurizer,
        chemberta_mlm=cb_mlm,
        molformer_mlm=mf_mlm,
    )

    # Round 0: Zero-Shot multi-model lead generation
    r0 = campaign.run_round()
    assert r0["mode"] == "zero_shot"
    assert len(r0["selected"]) == 8
    assert r0["selected"][0]["well_id"] == "A01"
    for item in r0["selected"]:
        assert item["properties"]["passes_ro5"]
        assert item["properties"]["num_alerts"] == 0

    # Simulate wet-lab SAR assay measurements and ingest via CSV
    def _synthetic_sar(smi: str):
        p = compute_molecular_properties(smi)
        # Reward fluorinated / aromatic drug-like molecules with moderate logP
        potency = 6.0 + 0.8 * p["qed"] + 0.35 * ("F" in smi) - 0.15 * abs(p["clogp"] - 2.5)
        solubility = -1.5 - 0.55 * p["clogp"] + 0.01 * p["tpsa"]
        return float(potency), float(solubility)

    with tempfile.TemporaryDirectory() as tmpdir:
        assay_csv = os.path.join(tmpdir, "round0_assays.csv")
        tested_smiles = list(dict.fromkeys(leads + [c["smiles"] for c in r0["selected"]]))
        with open(assay_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=["smiles", "potency_pIC50", "solubility_logS"]
            )
            writer.writeheader()
            for smi in tested_smiles:
                pot, sol = _synthetic_sar(smi)
                writer.writerow(
                    {"smiles": smi, "potency_pIC50": pot, "solubility_logS": sol}
                )

        n_loaded = campaign.load_assay_csv(assay_csv)
        assert n_loaded == len(tested_smiles)

        # Round 1: Active Learning + Evolutionary Pareto Selection
        r1 = campaign.run_round()
        assert r1["mode"] == "active_learning"
        assert r1["surrogate_cv"] is not None
        assert "potency_pIC50" in r1["surrogate_cv"]
        assert "solubility_logS" in r1["surrogate_cv"]
        assert len(r1["selected"]) >= 4
        for item in r1["selected"]:
            assert item["smiles"] not in set(tested_smiles)
            assert "predicted_mean" in item and "predicted_std" in item
            assert item["predicted_std"]["potency_pIC50"] >= 0.0

        # Export synthesis-ready 96-well plate
        exported = campaign.export_round(r1, os.path.join(tmpdir, "round1_plate"))
        assert os.path.exists(exported["library_csv"])
        assert os.path.exists(exported["library_smi"])
        assert os.path.exists(exported["round_summary_json"])
