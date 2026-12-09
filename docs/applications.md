# Real-World Applications of Keras-Bio

`keras-bio` unifies six major areas of computational biology behind one multi-backend Keras 3 API. Below is a comprehensive catalog of production and research applications you can build immediately — with the exact `keras-bio` modules and end-to-end workflow for each.

```mermaid
mindmap
  root((Keras-Bio<br/>Applications))
    Biologics &amp; Antibodies
      Affinity Maturation
      Humanization &amp; Liability Removal
      De Novo Binder Design
      Developability Filtering
    Industrial Enzymes
      Catalytic Pocket Redesign
      Metalloenzyme Engineering
      Thermostability Optimization
      Multi-Round DBTL Campaigns
    Small-Molecule Drugs
      ADMET &amp; Toxicity Screening
      Hit-to-Lead DBTL
      3D Conformer Scoring (E(3))
      Virtual Screening &amp; PAINS
    Genomics &amp; Gene Therapy
      Promoter &amp; Enhancer Design
      Splice-Site &amp; Variant Effect
      1M-bp Regulatory Modeling
    Single-Cell &amp; Target ID
      Cell-Type Annotation
      In Silico Gene Knockouts
      Perturbation Response Prediction
    Structural Biology
      Fast Sequence-to-3D Folding
      mmCIF &amp; PDB Complex Parsing
      Self-Consistency Validation
```

---

## 1. Biologics, Antibodies & Therapeutic Binders

| Application | Recommended Keras-Bio Stack | Key Capabilities |
| :--- | :--- | :--- |
| **Antibody Affinity Maturation** | `AntibodyProfile` + `ESM2ForMaskedLM` (LoRA) + `ProteinEngineeringCampaign` | Locks framework/conserved CDR anchors, proposes diverse CDR mutations, optimizes binding &amp; expression jointly |
| **Liability Removal &amp; Humanization** | `scan_sequence_liabilities` + `filter_developability` + `ESM2` PLL | Flags deamidation (`NG`/`NS`), isomerization (`DG`), oxidation, glycosylation (`N-X-S/T`), and unpaired Cys |
| **Multi-Chain Binder Design** | `SE3FrameDiffusionModel` → `ProteinMPNNModel` → `validate_complex_binders` | Designs novel binder backbones &amp; sequences against target chains with `iPAE`, `scRMSD`, and interface contact scoring |
| **Zero-Shot Mutation Scanning** | `score_mutations_esm2` + `ProtT5EncoderModel` | Ranks thousands of point mutations before running a single wet-lab assay |

```mermaid
flowchart LR
    T["Target Antigen (.cif/.pdb)"] --> D["Backbone / CDR Sampling<br/>SE3FrameDiffusion · ESM2 Gibbs"]
    D --> IF["Sequence Design<br/>ProteinMPNN (Multi-Chain)"]
    IF --> DEV["Developability &amp; Liability Scan<br/>scan_sequence_liabilities()"]
    DEV --> VAL["Forward Folding Validation<br/>ESMFold + iPAE + scRMSD"]
    VAL --> DNA["Codon-Optimized DNA<br/>reverse_translate_to_dna()"]
```

---

## 2. Industrial & Biocatalytic Enzyme Engineering

| Application | Recommended Keras-Bio Stack | Key Capabilities |
| :--- | :--- | :--- |
| **Substrate &amp; Cofactor Pocket Redesign** | `LigandMPNNModel` + `parse_structure_with_ligands` (`.cif`/`.pdb`) | Conditions residue probabilities on bound substrates (`ATP`, `NAD`, `JZ4`, etc.) and catalytic metals (`Zn²⁺`, `Mg²⁺`, `Fe²⁺`) |
| **Active-Site Shell Mutagenesis** | `EnzymeProfile.from_pdb` + `find_shell_residues` + `ESM2` + `LigandMPNN` | Locks catalytic triads (`Glu11`, `Asp20`, `His94/96/119`), automatically identifies 1st- and 2nd-shell residues (`< 6 Å` / `< 10 Å`) |
| **Thermostability &amp; Solubility Boost** | `ProteinMPNNModel("s_48_020")` + `ESM2` LoRA + `FitnessSurrogateEnsemble` | Designs high-expression soluble variants with uncertainty-aware multi-round wet-lab active learning |
| **Multi-Round Closed-Loop DBTL** | `ProteinEngineeringCampaign` + `Pareto` diversity selection | Balances $k_{\text{cat}}/K_m$, $T_m$, expression titer, and sequence diversity under fixed synthesis budgets |

---

## 3. Small-Molecule Drug Discovery & Medicinal Chemistry

| Application | Recommended Keras-Bio Stack | Key Capabilities |
| :--- | :--- | :--- |
| **ADMET &amp; Property Prediction** | `ChemBERTaForMultiTaskRegression` (`pretrained=True`) · `MolFormerForSequenceClassification` | Zero-shot 200-property prediction and rapid LoRA fine-tuning on BBBP, Tox21, Lipophilicity, BACE, hERG |
| **3D Conformer &amp; Quantum Property ML** | `EGNNModel` · `SchNetModel` · `parse_sdf` / `parse_xyz` | Exact $E(3)$-equivariant 3D coordinate &amp; invariant energy/affinity prediction directly from V2000 SDF / XYZ |
| **2D Molecular Graph Screening** | `MPNNModel` · `smiles_to_graph` | Message-passing neural networks over atom/bond graphs with zero mandatory RDKit dependency |
| **Hit-to-Lead DBTL Campaigns** | `DrugDiscoveryCampaign` + `compute_qed` + `check_lipinski_ro5` + `screen_pains` | Multi-objective Pareto optimization with medicinal-chemistry filtering and Tanimoto structural diversity |

---

## 4. Functional Genomics, Epigenetics & Gene Therapy

| Application | Recommended Keras-Bio Stack | Key Capabilities |
| :--- | :--- | :--- |
| **Long-Range Regulatory Genomics (up to 1M bp)** | `HyenaDNAModel` · `HyenaDNAForSequenceClassification` (`pretrained=True`) | Sub-quadratic FFT long convolutions at single-nucleotide resolution for enhancers, chromatin accessibility, and species classification |
| **Promoter, Splice-Site &amp; TFBS Prediction** | `DNABERTForSequenceClassification` · `DNABERTForTokenClassification` (`pretrained=True`) | Overlapping 3-mer to 6-mer representations for regulatory motif discovery and variant effect scoring |
| **Gene Therapy Cassette &amp; Codon Design** | `reverse_translate_to_dna` + `HyenaDNA` / `DNABERT` scoring | Generates host-optimized coding sequences (`e_coli`, `yeast`, `human`, `cho`) screened against cryptic splice/regulatory motifs |

---

## 5. Single-Cell Omics, Immunology & Target Discovery

| Application | Recommended Keras-Bio Stack | Key Capabilities |
| :--- | :--- | :--- |
| **Cell-Type Annotation &amp; Atlas Mapping** | `GeneformerForSequenceClassification` · `ScGPTForCellClassification` (`pretrained=True`) | Pretrained rank-value &amp; binned-expression embeddings achieving `0.975`–`0.998` PBMC T-cell clustering cosine similarity |
| ***In Silico* Gene Knockout &amp; Target ID** | `GeneformerModel.in_silico_perturbation` | Simulates deleting or overexpressing candidate therapeutic targets in specific diseased cell types before Perturb-seq |
| **Gene Expression Imputation &amp; Perturbation** | `ScGPTForExpressionPrediction` (`pretrained=True`) | Predicts masked gene expression profiles and transcriptional responses across 60k+ human genes |

---

## 6. Structural Biology, Biosensors & Academic Research

| Application | Recommended Keras-Bio Stack | Key Capabilities |
| :--- | :--- | :--- |
| **Fast MSA-Free 3D Folding** | `ESMFoldModel` + `save_pdb` / `save_mmcif` | Direct sequence-to-atom37 prediction with per-residue `pLDDT`, `pTM`, and `PAE` confidence outputs |
| **Format-Agnostic Structure Analytics** | `load_structure` · `parse_structure_with_ligands` · `keras_bio.structure.metrics` | Zero-dependency PDB &amp; mmCIF parsing/writing, Kabsch RMSD, TM-score, steric clash checks, Ramachandran angles, interface contacts |
| **Cross-Framework Research &amp; Benchmarking** | `KERAS_BACKEND=jax \| torch \| tensorflow` + `keras_bio.hub` | Run identical architectures &amp; weights across JAX TPUs, PyTorch GPUs, and TensorFlow serving with verified float32 parity |
