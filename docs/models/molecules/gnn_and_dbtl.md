# 3D/2D Molecular GNNs & Drug Discovery DBTL

`keras_bio.molecules` combines **3D $E(3)$-equivariant and 2D graph neural networks** (`EGNNModel`, `SchNetModel`, `MPNNModel`), zero-dependency **molecular graph/3D conformer I/O & medicinal-chemistry descriptors** (SMILES, XYZ, V2000 SDF, QED, Lipinski Ro5, PAINS alerts, Morgan fingerprints), and a **multi-round small-molecule DBTL lead-optimization engine** (`DrugDiscoveryCampaign`).

!!! info "Exact Symmetry & Multi-Backend Guarantees"
    All GNN layers and DBTL surrogates run natively on **TensorFlow**, **PyTorch**, and **JAX**:
    - `EGNNModel`: verified **$E(3)$-invariant** scalar predictions/embeddings and **$E(3)$-equivariant** coordinate updates (`< 1e-4` under arbitrary 3D rotations, reflections, and translations) + atom permutation invariance.
    - `SchNetModel`: verified **$E(3)$-invariant** continuous-filter convolutions with Behler-Parrinello cosine cutoff.
    - `MPNNModel`: edge-conditioned 2D graph encoder operating directly on SMILES without requiring RDKit.

## Interactive Workflow: 3D/2D GNNs &amp; Drug Discovery DBTL

```mermaid
flowchart LR
    IN["SMILES · V2000 SDF · XYZ"] --> FEAT["Zero-Dep Featurizer<br/>Atom Z · Bonds · 3D Coords"]
    FEAT --> GNN["3D/2D Graph Encoders<br/>EGNN (E(3)-Equivariant)<br/>SchNet (Continuous Filter) · MPNN"]
    GNN --> MC["MedChem Screening<br/>QED · Lipinski Ro5 · PAINS"]
    MC --> DBTL["DrugDiscoveryCampaign<br/>Ensemble Surrogate → Pareto +<br/>Tanimoto Diverse Lead Library"]
```

---

## 3D Equivariant & 2D Graph Models

```python
from keras import ops
from keras_bio.molecules import (
    EGNNConfig,
    EGNNModel,
    MPNNConfig,
    MPNNModel,
    SchNetConfig,
    SchNetModel,
    collate_molecular_graphs,
    parse_xyz,
)

# 1. 2D MPNN directly on SMILES (no 3D coordinates or RDKit required)
mpnn = MPNNModel(MPNNConfig(hidden_dim=64, num_layers=3, num_tasks=1))
embeddings = ops.convert_to_numpy(
    mpnn.embed_smiles(["CCO", "CC(=O)Oc1ccccc1C(=O)O"], normalize=True)
)
print("2D MPNN graph embeddings:", embeddings.shape)

# 2. 3D E(3)-Equivariant EGNN & SchNet on 3D conformers (XYZ or V2000 SDF)
ethanol_xyz = """3
Water
O  0.0000  0.0000  0.1173
H  0.0000  0.7572 -0.4692
H  0.0000 -0.7572 -0.4692
"""
batch_3d = collate_molecular_graphs([parse_xyz(ethanol_xyz)])

egnn = EGNNModel(EGNNConfig(hidden_dim=64, num_layers=3, update_coords=True))
egnn_out = egnn(batch_3d, training=False)
print("EGNN invariant pred:", egnn_out["predictions"].shape, "equivariant coords:", egnn_out["coords"].shape)

schnet = SchNetModel(SchNetConfig(hidden_dim=64, num_filters=64, num_interactions=3))
schnet_out = schnet(batch_3d, training=False)
print("SchNet invariant pred:", schnet_out["predictions"].shape)
```

---

## Small-Molecule Multi-Round DBTL Campaign

Fuse **ChemBERTa**, **MolFormer**, **2D MPNN**, **Morgan circular fingerprints**, and **medicinal chemistry descriptors** in an active-learning multi-objective lead optimization loop with Lipinski Ro5 / Veber / PAINS guardrails, NSGA-II Pareto selection, Tanimoto diversity enforcement, and 96-well plate export:

```python
from keras_bio.molecules import (
    DrugCampaignConfig,
    DrugDiscoveryCampaign,
    DrugDiscoveryProfile,
    DrugObjectiveSpec,
    MPNNConfig,
    MPNNModel,
    MultiModalMoleculeFeaturizer,
    compute_molecular_properties,
)

# Fuse 2D MPNN + Morgan FP + physicochemical descriptors (optionally add ChemBERTa & MolFormer)
featurizer = MultiModalMoleculeFeaturizer(
    mpnn_model=MPNNModel(MPNNConfig(hidden_dim=32, num_layers=2)),
    fp_bits=128,
)

campaign = DrugDiscoveryCampaign(
    lead_smiles=["CC(=O)Oc1ccccc1C(=O)O", "CC(C)Cc1ccc(C(C)C(=O)O)cc1"],
    objectives=[
        DrugObjectiveSpec(name="potency_pIC50", direction="maximize", weight=1.5),
        DrugObjectiveSpec(name="solubility_logS", direction="maximize", weight=1.0),
    ],
    profile=DrugDiscoveryProfile.oral_drug(),
    config=DrugCampaignConfig(library_size=8, ensemble_size=3, surrogate_epochs=25),
    featurizer=featurizer,
)

# Round 0: Zero-Shot diverse analog library
round0 = campaign.run_round()
print("Round 0 analogs:", [c["smiles"] for c in round0["selected"][:3]])

# Ingest wet-lab SAR measurements (or call campaign.load_assay_csv("assays.csv"))
tested = [c["smiles"] for c in round0["selected"]]
campaign.add_assay_results(
    tested,
    {
        "potency_pIC50": [6.5 + 0.5 * compute_molecular_properties(s)["qed"] for s in tested],
        "solubility_logS": [-1.5 - 0.4 * compute_molecular_properties(s)["clogp"] for s in tested],
    },
)

# Round 1: Active-learning surrogate ensemble + evolutionary Pareto plate selection
round1 = campaign.run_round()
print("Round 1 top analog:", round1["selected"][0]["smiles"], round1["selected"][0]["predicted_mean"])
```

---

## Next steps

- Run this page as a notebook with the **Open in Colab** button at the top.
- Pair with pretrained [ChemBERTa](chemberta.md) and [MolFormer](molformer.md) backbones inside `MultiModalMoleculeFeaturizer`.
- See the [Molecules API Reference](../../api/molecules.md) for all classes and utilities.
