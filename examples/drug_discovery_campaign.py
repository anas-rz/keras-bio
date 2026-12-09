"""End-to-end small-molecule 3D/2D GNN + multi-round DBTL drug discovery quickstart.

Works across TensorFlow, PyTorch, and JAX (`KERAS_BACKEND=tensorflow|torch|jax`):
1. 3D E(3)-Equivariant EGNN & SchNet on a real 3D ethanol conformer
2. Multi-modal featurizer fusing ChemBERTa + MolFormer + 2D MPNN + Morgan FP + descriptors
3. Round 0 zero-shot multi-model analog generation with Lipinski/PAINS guardrails
4. Simulated wet-lab SAR assay ingestion -> Round 1 active-learning Pareto lead optimization
5. Export of synthesis-ready 96-well plate CSV / SMI / JSON
"""

import tempfile

import keras
from keras import ops
import numpy as np

from keras_bio.molecules import (
    ChemBERTaConfig,
    ChemBERTaForMaskedLM,
    DrugCampaignConfig,
    DrugDiscoveryCampaign,
    DrugDiscoveryProfile,
    DrugObjectiveSpec,
    EGNNConfig,
    EGNNModel,
    MPNNConfig,
    MPNNModel,
    MolFormerConfig,
    MolFormerForMaskedLM,
    MultiModalMoleculeFeaturizer,
    SchNetConfig,
    SchNetModel,
    collate_molecular_graphs,
    compute_molecular_properties,
    parse_xyz,
)

ETHANOL_XYZ = """9
Ethanol 3D
C   -0.0012   1.0858   0.0080
C   -0.0020  -0.4218   0.0020
O    1.3450  -0.8891  -0.0030
H   -0.5110   1.4631   0.8960
H   -0.5110   1.4631  -0.8800
H    1.0180   1.4710   0.0080
H   -0.5250  -0.8020   0.8870
H   -0.5250  -0.8020  -0.8830
H    1.3510  -1.8520  -0.0020
"""


def main():
    print(f"Running Keras with backend: {keras.backend.backend()}")

    print("\n--- 1. 3D Equivariant GNNs (EGNN & SchNet) ---")
    eth = parse_xyz(ETHANOL_XYZ)
    batch_3d = collate_molecular_graphs([eth])
    egnn = EGNNModel(EGNNConfig(hidden_dim=32, num_layers=2, num_tasks=1))
    schnet = SchNetModel(SchNetConfig(hidden_dim=32, num_filters=32, num_interactions=2))
    egnn_out = egnn(batch_3d, training=False)
    schnet_out = schnet(batch_3d, training=False)
    print(
        "EGNN predictions shape:",
        tuple(egnn_out["predictions"].shape),
        "| updated coords shape:",
        tuple(egnn_out["coords"].shape),
    )
    print("SchNet predictions shape:", tuple(schnet_out["predictions"].shape))

    print("\n--- 2. Multi-Modal Small-Molecule DBTL Lead Optimization ---")
    cb_mlm = ChemBERTaForMaskedLM(
        ChemBERTaConfig(
            vocab_size=600,
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            intermediate_size=64,
            hidden_dropout_prob=0.0,
            attention_probs_dropout_prob=0.0,
        )
    )
    mf_mlm = MolFormerForMaskedLM(
        MolFormerConfig(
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
    )
    mpnn = MPNNModel(MPNNConfig(hidden_dim=24, num_layers=2, num_tasks=1))

    featurizer = MultiModalMoleculeFeaturizer(
        chemberta_model=cb_mlm,
        molformer_model=mf_mlm,
        mpnn_model=mpnn,
        fp_bits=64,
    )
    leads = [
        "CC(=O)Oc1ccccc1C(=O)O",        # Aspirin
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1",   # Ibuprofen
        "CC(=O)Nc1ccc(O)cc1",           # Paracetamol
    ]
    objectives = [
        DrugObjectiveSpec(name="potency_pIC50", direction="maximize", weight=1.5),
        DrugObjectiveSpec(name="solubility_logS", direction="maximize", weight=1.0),
    ]
    campaign = DrugDiscoveryCampaign(
        lead_smiles=leads,
        objectives=objectives,
        profile=DrugDiscoveryProfile.oral_drug(),
        config=DrugCampaignConfig(
            campaign_name="DemoDrugOpt",
            library_size=6,
            ensemble_size=3,
            surrogate_hidden_dim=32,
            surrogate_epochs=20,
            evolution_generations=2,
            candidate_pool_size=32,
        ),
        featurizer=featurizer,
        chemberta_mlm=cb_mlm,
        molformer_mlm=mf_mlm,
    )

    r0 = campaign.run_round()
    print(f"Round 0 ({r0['mode']}): selected {len(r0['selected'])} analogs")
    for item in r0["selected"][:3]:
        p = item["properties"]
        print(
            f"  {item['well_id']} {item['compound_id']}: {item['smiles']} "
            f"(source={item['source']}, MW={p['mw']:.1f}, QED={p['qed']:.2f})"
        )

    # Simulate wet-lab SAR assay results
    tested = list(dict.fromkeys(leads + [c["smiles"] for c in r0["selected"]]))
    pot_vals, sol_vals = [], []
    for smi in tested:
        p = compute_molecular_properties(smi)
        pot_vals.append(6.2 + 0.7 * p["qed"] + 0.3 * ("F" in smi))
        sol_vals.append(-1.4 - 0.5 * p["clogp"] + 0.01 * p["tpsa"])
    campaign.add_assay_results(
        tested, {"potency_pIC50": pot_vals, "solubility_logS": sol_vals}
    )

    r1 = campaign.run_round()
    print(f"\nRound 1 ({r1['mode']}): selected {len(r1['selected'])} analogs")
    for item in r1["selected"][:3]:
        pm, ps = item["predicted_mean"], item["predicted_std"]
        print(
            f"  {item['well_id']} {item['compound_id']}: {item['smiles']} "
            f"pIC50={pm['potency_pIC50']:.2f}+/-{ps['potency_pIC50']:.2f} "
            f"logS={pm['solubility_logS']:.2f}+/-{ps['solubility_logS']:.2f}"
        )

    with tempfile.TemporaryDirectory() as tmpdir:
        exported = campaign.export_round(r1, tmpdir)
        print("\nExported synthesis plate files:", list(exported.keys()))

    print("Small-molecule 3D/2D GNN & DBTL campaign completed successfully!")


if __name__ == "__main__":
    main()
