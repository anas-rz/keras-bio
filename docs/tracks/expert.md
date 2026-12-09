<span class="track-badge track-expert">Expert Track · Production &amp; Research</span>

# Expert Track: Closed-Loop DBTL Campaigns, 3D Equivariant GNNs & Custom Porting

This track covers advanced production BioML workflows in `keras-bio`:

1. **Cradle-Style Multi-Round Wet-Lab DBTL Protein Engineering** (`ProteinEngineeringCampaign`).
2. **3D $E(3)$-Equivariant Molecular GNNs & Small-Molecule Drug Discovery DBTL** (`EGNNModel`, `SchNetModel`, `DrugDiscoveryCampaign`).
3. **End-to-End De Novo Design Orchestration** (`SE3FrameDiffusion` → `ProteinMPNN`/`LigandMPNN` → `ESMFold` self-consistency validation).
4. **Multi-Backend Performance Tuning (JAX XLA / PyTorch / TF)** and **Porting New PyTorch Models** with strict parity tests.

---

## 1. Closed-Loop Multi-Round Protein Engineering (`ProteinEngineeringCampaign`)

Real wet-lab engineering optimizes **multiple competing objectives** simultaneously (e.g., catalytic activity ↑, thermostability ↑, expression ↑, sequence liabilities ↓) under a fixed synthesis budget per round:

```mermaid
flowchart LR
    P["Target Profile<br/>EnzymeProfile / AntibodyProfile<br/>(Catalytic locks + 3D shells)"] --> G["Multi-Model Proposal<br/>LigandMPNN + ESM-2 Gibbs<br/>+ Evolutionary Crossover"]
    G --> S["Uncertainty-Aware Surrogate<br/>FitnessSurrogateEnsemble<br/>(ESM-2 + ProtT5 + Biophysical)"]
    S --> A["Multi-Objective Acquisition<br/>EI / UCB + Pareto Front<br/>+ Diversity Clustering"]
    A --> L["Wet-Lab Synthesis<br/>Codon-Optimized DNA<br/>reverse_translate_to_dna()"]
    L -->|Assay Measurements| S
```

```python
from keras_bio.design import (
    CampaignConfig,
    EnzymeProfile,
    ObjectiveSpec,
    ProteinEngineeringCampaign,
)
from keras_bio.design.ligand_mpnn import LigandMPNNModel
from keras_bio.protein.esm2 import ESM2ForMaskedLM, ESMTokenizer

# 1. Define biological constraints automatically from 3D crystal structure
profile = EnzymeProfile.from_pdb(
    "2LZM.pdb",
    catalytic_residues_1based=[11, 20],  # Lock Glu11 / Asp20 catalytic dyad
    engineering_goal="activity",
)

# 2. Configure multi-objective DBTL campaign (Cradle-style workflow)
campaign = ProteinEngineeringCampaign(
    profile=profile,
    objectives=[
        ObjectiveSpec(name="kcat_km", direction="maximize", weight=1.0),
        ObjectiveSpec(name="tm_celsius", direction="maximize", weight=0.6),
    ],
    esm2_model=ESM2ForMaskedLM(pretrained=True),
    esm2_tokenizer=ESMTokenizer(),
    inverse_folding_model=LigandMPNNModel(pretrained=True),
    config=CampaignConfig(
        batch_size=24,
        min_sequence_identity_diversity=0.85,
        acquisition="ucb",
        codon_host="e_coli",
    ),
)

# 3. Round 1 (zero-shot proposal) -> ingest assay measurements -> Round 2 (surrogate-guided)
round1 = campaign.propose_round(round_index=1)
# After wet-lab assays return:
# campaign.record_measurements(round1["sequences"], {"kcat_km": [...], "tm_celsius": [...]})
# round2 = campaign.propose_round(round_index=2)
print("Proposed DNA oligos ready for synthesis:", len(round1["dna_sequences"]))
```

---

## 2. 3D $E(3)$-Equivariant Molecular GNNs & Small-Molecule DBTL

For 3D conformer scoring, quantum chemistry, and hit-to-lead medicinal chemistry, `keras_bio.molecules` combines **$E(3)$-equivariant `EGNNModel`**, **continuous-filter `SchNetModel`**, **2D `MPNNModel`**, zero-dependency **XYZ / V2000 SDF parsers**, **QED / Lipinski Ro5 / PAINS medicinal-chemistry filters**, and **`DrugDiscoveryCampaign`**:

```mermaid
flowchart LR
    SDF["3D Conformers / Libraries<br/>XYZ · V2000 SDF · SMILES"] --> GNN["3D/2D Encoders<br/>EGNN (E(3)-equivariant)<br/>SchNet · MPNN · MolFormer"]
    GNN --> FILT["MedChem Filters<br/>QED · Lipinski Ro5 · PAINS"]
    FILT --> SUR["Ensemble Surrogate<br/>Potency · LogP · Clearance"]
    SUR --> PAR["Pareto + Tanimoto Diversity<br/>Hit-to-Lead Selection"]
```

```python
import numpy as np
from keras import ops
from keras_bio.molecules import (
    DrugDiscoveryCampaign,
    EGNNConfig,
    EGNNModel,
    compute_qed,
    screen_pains,
)

# 1. Exact E(3)-equivariant 3D molecular property & force/coordinate prediction
egnn = EGNNModel(EGNNConfig(hidden_dim=64, num_layers=4, num_rbf=16, output_dim=1))
batch = {
    "atom_types": np.array([[6, 6, 8, 7, 1, 1]], dtype=np.int32),
    "coords": np.random.default_rng(0).standard_normal((1, 6, 3)).astype(np.float32),
    "node_mask": np.ones((1, 6), dtype=np.float32),
}
out = egnn(batch, training=False)
# Property prediction is invariant to any 3D rotation/translation; updated coords are equivariant!
print("Invariant property:", ops.convert_to_numpy(out["graph_output"]).shape)
print("Equivariant coords:", ops.convert_to_numpy(out["coords"]).shape)
```

---

## 3. End-to-End De Novo Design Pipeline (`SE(3)` Diffusion → Inverse Folding → Forward Folding)

Generate completely novel backbones with motif scaffolding, design sequences, and verify self-consistency (`scRMSD < 2.0 Å`, `pLDDT > 80`) in one orchestrator:

```python
from keras_bio.design import (
    FrameDiffusionConfig,
    PipelineConfig,
    ProteinDesignPipeline,
    ProteinMPNNModel,
    SE3FrameDiffusionModel,
)
from keras_bio.structure.esmfold import ESMFoldConfig, ESMFoldModel

pipe = ProteinDesignPipeline(
    backbone_model=SE3FrameDiffusionModel(FrameDiffusionConfig.from_preset("framediff_base")),
    inverse_folding_model=ProteinMPNNModel(pretrained=True),
    folding_model=ESMFoldModel(ESMFoldConfig.from_preset("esmfold_tiny")),
)
result = pipe.run(
    PipelineConfig(
        mode="de_novo",
        length=80,
        num_backbones=4,
        num_sequences=4,
        num_diffusion_steps=50,
        output_dir="denovo_designs/",
    )
)
```

---

## 4. Multi-Backend Scaling & Porting Custom Checkpoints

- **JAX / XLA TPU Scaling**: Set `KERAS_BACKEND=jax`, wrap forward/training steps with `jax.jit` or Keras's `jit_compile=True`, and use `keras.distribution.DataParallel` / `ModelParallel` for multi-GPU/TPU sharding.
- **Porting New PyTorch Models into `keras-bio`**:
  1. Implement pure `keras.ops` layers & config (zero `torch` imports at module top level).
  2. Inherit `(KerasBioHubMixin, keras.Model)` and set `CONFIG_CLASS` and `DEFAULT_PRETRAINED_PRESET`.
  3. Write a lazy `convert.py` mapper and assert `< 1e-4` float32 parity against the official PyTorch checkpoint across TensorFlow, PyTorch, and JAX.
  4. Publish native `.weights.h5` to Hugging Face via `model.push_to_hub("your-org/your-model")` so users never need to convert weights again.

See the [Weight Porting Guide](../guides/weights_conversion.md) and [Hub & LoRA Guide](../guides/hub_and_lora.md) for complete recipes.
