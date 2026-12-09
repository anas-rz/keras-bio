# End-to-End Protein Design Pipeline

`keras-bio` provides a complete, multi-backend **end-to-end protein design suite** in `keras_bio.design` and `keras_bio.structure`:

1. **Structure I/O & Geometry Metrics** (`keras_bio.structure.io`, `keras_bio.structure.metrics`): Zero-dependency PDB parsing/writing, Kabsch alignment, `scRMSD`, `TM-score`, steric clash detection, Ramachandran secondary structure estimation, and multi-chain interface metrics (`iPAE`, `interface_contacts`).
2. **De Novo Backbone Generation** (`keras_bio.design.frame_diffusion`): FrameDiff-style `SE3FrameDiffusionModel` over $SE(3)$ rigid frames supporting unconditional generation and motif scaffolding (`fixed_mask`).
3. **Inverse Folding** (`keras_bio.design.protein_mpnn`): `ProteinMPNNModel` with official pretrained `v_48_020` / `s_48_020` PyTorch weight porting, single-chain and multi-chain binder design.
4. **Sequence-Only Generation & Evolution** (`keras_bio.protein.progen2`, `keras_bio.design.samplers`): `ProGen2ForCausalLM`, `esm2_gibbs_sample`, and ESMFold MCMC `hallucinate_protein`.
5. **Forward-Folding Validation & Ranking** (`keras_bio.design.validation`, `keras_bio.design.scoring`): `validate_designed_sequences`, `validate_complex_binders`, `compute_esm2_pll`, `score_mutations_esm2`, `filter_developability`, and `select_diverse_candidates`.
6. **Unified Orchestrator** (`keras_bio.design.pipeline`): `ProteinDesignPipeline` + `PipelineConfig`.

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
