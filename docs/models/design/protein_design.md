# End-to-End Protein Design Pipeline

`keras-bio` provides a complete, multi-backend **end-to-end protein design suite** in `keras_bio.design` and `keras_bio.structure`:

1. **Structure I/O & Geometry Metrics** (`keras_bio.structure.io`, `keras_bio.structure.metrics`): Zero-dependency **PDB and mmCIF (`.cif`)** parsing/writing, non-polymer ligand/cofactor/metal (`HETATM`) extraction, Kabsch alignment, `scRMSD`, `TM-score`, steric clash detection, Ramachandran secondary structure estimation, and multi-chain interface metrics (`iPAE`, `interface_contacts`).
2. **De Novo Backbone Generation** (`keras_bio.design.frame_diffusion`): FrameDiff-style `SE3FrameDiffusionModel` over $SE(3)$ rigid frames supporting unconditional generation and motif scaffolding (`fixed_mask`).
3. **Inverse Folding (Backbone & Atomic-Context)** (`keras_bio.design.protein_mpnn`, `keras_bio.design.ligand_mpnn`):
    - `ProteinMPNNModel` with official pretrained `v_48_020` / `s_48_020` PyTorch weight porting for single-chain and multi-chain binder design.
    - `LigandMPNNModel` with official pretrained `dauparas/LigandMPNN` (`ligandmpnn_v_32_010_25`) PyTorch weight porting (exact float32 parity `< 1.5e-5` on RCSB `3HTB.cif`) for enzyme–substrate, cofactor, nucleotide, and metalloenzyme design directly from `.cif` or `.pdb`.
4. **Sequence-Only Generation & Evolution** (`keras_bio.protein.progen2`, `keras_bio.design.samplers`): `ProGen2ForCausalLM`, `esm2_gibbs_sample`, and ESMFold MCMC `hallucinate_protein`.
5. **Forward-Folding Validation & Ranking** (`keras_bio.design.validation`, `keras_bio.design.scoring`): `validate_designed_sequences`, `validate_complex_binders`, `compute_esm2_pll`, `score_mutations_esm2`, `filter_developability`, and `select_diverse_candidates`.
6. **Unified Orchestrator** (`keras_bio.design.pipeline`): `ProteinDesignPipeline` + `PipelineConfig`.

## Interactive Workflow: De Novo, Ligand-Aware &amp; DBTL Protein Design

```mermaid
flowchart TB
    START{"Design Mode"} -->|De Novo / Scaffolding| DIFF["SE(3) Frame Diffusion<br/>Generate Novel 3D Backbones"]
    START -->|Fixed Enzyme / Complex| IO["Zero-Dep mmCIF / PDB Parser<br/>Backbone + HETATM Ligands/Metals"]

    DIFF --> IF["Inverse Folding<br/>ProteinMPNN · LigandMPNN<br/>(Periodic Table + Spherical Frame Features)"]
    IO --> IF

    IF --> SCORE["Developability &amp; Fitness Scoring<br/>ESM-2 PLL · ProGen2 · Liability Scanner"]
    SCORE --> FOLD["Forward Folding Validation<br/>ESMFold → scRMSD · pLDDT · iPAE"]
    FOLD --> DBTL["Closed-Loop DBTL Campaign<br/>Ensemble Surrogate → Pareto Diversity → DNA Oligos"]
```

---

## Unified Pipeline Orchestrator

=== "Fixed-Backbone Design"

    ```python
    from keras_bio.design import (
        PipelineConfig,
        ProteinDesignPipeline,
        load_protein_mpnn_from_pt,
    )
    from keras_bio.structure.esmfold import ESMFoldConfig, ESMFoldModel

    mpnn = load_protein_mpnn_from_pt("v_48_020")
    esmfold = ESMFoldModel(ESMFoldConfig.from_preset("esmfold_tiny"))

    pipe = ProteinDesignPipeline(
        inverse_folding_model=mpnn,
        folding_model=esmfold,
    )
    result = pipe.run(
        PipelineConfig(
            mode="fixed_backbone",
            target_pdb="target.pdb",
            num_sequences=8,
            temperature=0.1,
            require_developability=True,
            output_dir="designs_out/",
        )
    )
    ```

=== "De Novo Backbone + Sequence"

    ```python
    from keras_bio.design import (
        FrameDiffusionConfig,
        PipelineConfig,
        ProteinDesignPipeline,
        SE3FrameDiffusionModel,
        load_protein_mpnn_from_pt,
    )
    from keras_bio.structure.esmfold import ESMFoldConfig, ESMFoldModel

    pipe = ProteinDesignPipeline(
        backbone_model=SE3FrameDiffusionModel(FrameDiffusionConfig.from_preset("framediff_base")),
        inverse_folding_model=load_protein_mpnn_from_pt("v_48_020"),
        folding_model=ESMFoldModel(ESMFoldConfig.from_preset("esmfold_tiny")),
    )
    result = pipe.run(
        PipelineConfig(
            mode="de_novo",
            length=80,
            num_backbones=4,
            num_sequences=4,
            num_diffusion_steps=50,
            output_dir="denovo_out/",
        )
    )
    ```

=== "Multi-Chain Binder Design"

    ```python
    from keras_bio.design import (
        PipelineConfig,
        ProteinDesignPipeline,
        load_protein_mpnn_from_pt,
    )
    from keras_bio.structure.esmfold import ESMFoldConfig, ESMFoldModel

    pipe = ProteinDesignPipeline(
        inverse_folding_model=load_protein_mpnn_from_pt("v_48_020"),
        folding_model=ESMFoldModel(ESMFoldConfig.from_preset("esmfold_tiny")),
    )
    result = pipe.run(
        PipelineConfig(
            mode="binder",
            target_pdb="complex_AB.pdb",
            target_chain="A",
            binder_chain="B",
            num_sequences=8,
            output_dir="binder_out/",
        )
    )
    ```

---

## Atomic-Context Enzyme & Ligand Design (`LigandMPNNModel`)

When designing enzyme active sites, metal-binding pockets, or small-molecule biosensors, `LigandMPNNModel` conditions every residue on both its 3D protein neighborhood and its $M=25$ nearest non-protein ligand/cofactor/metal atoms using periodic-table atomic encodings and spherical local-frame orientation features:

```python
from keras_bio.design.ligand_mpnn import LigandMPNNModel

# Load official pretrained dauparas/LigandMPNN weights (2.62M params)
model = LigandMPNNModel.from_pt("ligandmpnn_v_32_010_25")

# Design sequences directly from an mmCIF (or PDB) enzyme-ligand complex
# Automatically extracts backbone chains AND HETATM ligands/metals (excluding HOH/H)
res = model.design_from_structure(
    "3HTB.cif",          # T4 Lysozyme bound to JZ4 / PO4 / BME
    fixed_positions=[10, 19],
    num_samples=4,
    temperature=0.1,
    seed=42,
)
print("Ligands detected:", res["ligand_res_names"], f"({res['num_ligand_atoms']} atoms)")
print("Best design recovery:", f"{max(res['sequence_recovery']):.1%}")
```

---

## Multi-Round DBTL Protein Engineering Campaigns (Enzymes, Antibodies & General Proteins)

For iterative wet-lab–in-the-loop optimization (Design → Build → Test → Learn), use `ProteinEngineeringCampaign` with protein-class profiles (`EnzymeProfile`, `AntibodyProfile`, `BinderProfile`, `GeneralProteinProfile`):

```python
from keras_bio.design import (
    CampaignConfig,
    EnzymeProfile,
    ObjectiveSpec,
    ProteinEngineeringCampaign,
    load_protein_mpnn_from_pt,
)
from keras_bio.protein.esm2 import ESM2ForMaskedLM, load_esm2_from_hf

# 1. Lock catalytic residues & detect 3D active-site shells automatically from PDB
profile = EnzymeProfile.from_pdb(
    "2LZM.pdb",
    catalytic_residues_1based=[11, 20],  # T4 Lysozyme Glu11 / Asp20
    engineering_goal="activity",
    max_mutations=4,
    omit_aas="XC",
)

# 2. Configure multi-objective campaign with diverse models
campaign = ProteinEngineeringCampaign(
    profile=profile,
    config=CampaignConfig(
        objectives=[
            ObjectiveSpec("catalytic_activity", "maximize"),
            ObjectiveSpec("thermostability", "maximize", threshold=62.0),
        ],
        library_size=24,
        acquisition_strategy="ucb",
        dna_host="ecoli",
    ),
    esm2_model=load_esm2_from_hf(ESM2ForMaskedLM, "facebook/esm2_t6_8M_UR50D"),
    mpnn_model=load_protein_mpnn_from_pt("v_48_020"),
)

# 3. Round 0: Zero-shot multi-model diverse lead generation
round0 = campaign.design_round(round_id=0)
campaign.export_round(round0, "round0_plate/")

# 4. Ingest wet-lab assay results & run Round 1 active-learning optimization
campaign.load_assay_csv("round0_wetlab_assays.csv", round_id=0)
round1 = campaign.design_round(round_id=1)
campaign.export_round(round1, "round1_plate/")
```
