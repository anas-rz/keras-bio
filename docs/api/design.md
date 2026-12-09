# Protein Design API Reference

## Pipeline Orchestrator

::: keras_bio.design.pipeline.PipelineConfig
    options:
      show_root_heading: true

::: keras_bio.design.pipeline.ProteinDesignPipeline
    options:
      show_root_heading: true

---

## Inverse Folding (ProteinMPNN & LigandMPNN)

::: keras_bio.design.protein_mpnn.config.ProteinMPNNConfig
    options:
      show_root_heading: true

::: keras_bio.design.protein_mpnn.modeling.ProteinMPNNModel
    options:
      show_root_heading: true

::: keras_bio.design.ligand_mpnn.config.LigandMPNNConfig
    options:
      show_root_heading: true

::: keras_bio.design.ligand_mpnn.modeling.LigandMPNNModel
    options:
      show_root_heading: true

::: keras_bio.design.ligand_mpnn.convert.load_ligand_mpnn_from_pt
    options:
      show_root_heading: true

---

## De Novo Backbone Generation (SE(3) Frame Diffusion)

::: keras_bio.design.frame_diffusion.config.FrameDiffusionConfig
    options:
      show_root_heading: true

::: keras_bio.design.frame_diffusion.modeling.SE3FrameDiffusionModel
    options:
      show_root_heading: true

---

## Scoring, Validation & Samplers

::: keras_bio.design.scoring.compute_esm2_pll
    options:
      show_root_heading: true

::: keras_bio.design.scoring.score_mutations_esm2
    options:
      show_root_heading: true

::: keras_bio.design.scoring.filter_developability
    options:
      show_root_heading: true

::: keras_bio.design.validation.validate_designed_sequences
    options:
      show_root_heading: true

::: keras_bio.design.validation.validate_complex_binders
    options:
      show_root_heading: true

---

## Multi-Round DBTL Campaigns, Profiles & Surrogates

::: keras_bio.design.profiles.EnzymeProfile
    options:
      show_root_heading: true

::: keras_bio.design.profiles.AntibodyProfile
    options:
      show_root_heading: true

::: keras_bio.design.profiles.scan_sequence_liabilities
    options:
      show_root_heading: true

::: keras_bio.design.surrogate.FitnessSurrogateEnsemble
    options:
      show_root_heading: true

::: keras_bio.design.campaign.CampaignConfig
    options:
      show_root_heading: true

::: keras_bio.design.campaign.ProteinEngineeringCampaign
    options:
      show_root_heading: true
