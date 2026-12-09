# Industry Comparison: How Keras-Bio Stacks Up

Choosing a BioML stack is a multi-year engineering decision. Most existing tools excel at **one** slice of biology or lock you into **one** framework or vendor. `keras-bio` was designed to unify the full biological modeling stack — from sequences and 3D structures to small molecules, single-cell omics, and wet-lab DBTL — behind a single, portable, Apache-2.0 Keras 3 API.

---

## The Contrast: Fragmented BioML vs. Unified Keras-Bio

```mermaid
flowchart LR
    subgraph OLD["Traditional Fragmented Stack (6+ Repos)"]
        R1["fair-esm (PyTorch)"]
        R2["LigandMPNN scripts (PyTorch)"]
        R3["DeepChem (TF/Torch/RDKit)"]
        R4["HyenaDNA (FlashAttn/CUDA)"]
        R5["scGPT / Geneformer (Custom Forks)"]
        R6["Custom glue scripts + glue envs"]
        R1 & R2 & R3 & R4 & R5 --> R6
    end

    subgraph NEW["Keras-Bio (One Unified Stack)"]
        KB["keras-bio<br/>14 Model Families · 21+ Native HF Weights<br/>Zero-Dep PDB/mmCIF/SDF · Native LoRA · Hub Push/Pull · DBTL"]
        KB --> B["JAX · PyTorch · TensorFlow"]
    end
```

---

## Feature-by-Feature Matrix vs. Adjacent Industry Products

| Capability | **Keras-Bio** | **HF Transformers + PEFT** | **NVIDIA BioNeMo** | **Fair-ESM / ESM3** | **DeepChem** | **Baker Lab Repos** *(Protein/LigandMPNN, RFdiffusion)* | **scvi-tools / scGPT** | **Cradle.bio** *(Commercial SaaS)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Multi-Backend (JAX + PyTorch + TF)** | **Yes (Native Keras 3)** | PyTorch only (TF deprecated) | PyTorch / NeMo + NVIDIA GPUs | PyTorch only | Partial (mixed legacy) | PyTorch only | PyTorch only | Closed SaaS |
| **Protein Sequence LMs** *(ESM-2, ProtT5, ProGen2)* | **Yes** | Yes | Yes | ESM only | Limited | No | No | Proprietary |
| **DNA Genomics** *(DNABERT, HyenaDNA 1M bp)* | **Yes** | Via `trust_remote_code` | Evo / Nucleotide Transformer | No | Limited | No | No | No |
| **3D Structure Folding** *(ESMFold)* | **Yes** | Yes | OpenFold / ESMFold | Yes | No | Via separate repos | No | Proprietary |
| **Backbone &amp; Ligand Design** *(ProteinMPNN, LigandMPNN, SE(3) Diff)* | **Yes (Native + mmCIF)** | No | Separate NIMs | ESM3 only | No | **Reference Origin** | No | Proprietary |
| **Small Molecules &amp; 3D GNNs** *(ChemBERTa, MolFormer, EGNN, SchNet)* | **Yes** | ChemBERTa / MolFormer only | MolMIM / MegaMolBART | No | **Yes** | No | No | No |
| **Single-Cell Omics** *(Geneformer, scGPT)* | **Yes** | Partial (custom forks) | Geneformer NIM | No | No | No | **Yes** | No |
| **Native Zero-Conversion Weights on Hub** | **Yes (`pretrained=True`)** | Yes | NGC containers | Yes | Partial | Manual `.pt` scripts | Manual downloads | N/A |
| **Built-In Multi-Backend LoRA + `push_to_hub`** | **Yes (1 line)** | Yes (PyTorch PEFT) | NeMo PEFT | No | No | No | No | No |
| **Zero-Dep PDB, mmCIF, HETATM, SDF, XYZ I/O** | **Yes** | No | No | Partial | Requires RDKit | Partial | No | Web UI |
| **Closed-Loop Multi-Round DBTL Campaigns** | **Yes (Protein + Drug)** | No | No | No | No | No | No | **Core Product** |
| **Verified Float32 Parity CI on 3 Backends** | **Yes** | N/A | N/A | N/A | No | N/A | N/A | N/A |
| **Open Source &amp; Self-Hostable (Apache-2.0)** | **Yes (100% Free)** | Yes | Partial (NIM licensing) | Mixed (ESM3 non-comm.) | Yes | Yes (MIT) | Yes | No (Enterprise SaaS) |

---

## Honest Guidance: When Should You Choose Keras-Bio vs. Alternatives?

### Choose **Keras-Bio** when you want:
- **One clean, modern codebase across modalities** — combining proteins, ligands, 3D structures, DNA, and single-cell data without managing 5 Conda environments.
- **True hardware &amp; framework freedom** — prototype on a MacBook/CPU, scale training on **JAX TPUs / XLA**, deploy on **PyTorch CUDA** or **TensorFlow Serving**, without rewriting model code.
- **Fast iteration with zero dependency pain** — `Model(pretrained=True)`, `model.enable_lora(rank=8)`, `model.push_to_hub("you/my-adapter", adapter_only=True)`, and native PDB/mmCIF/SDF parsing out of the box.
- **Open-source, inspectable closed-loop wet-lab workflows** — Cradle-style multi-round enzyme/antibody engineering and hit-to-lead drug discovery running on your own infrastructure with full IP ownership.

### Consider complementary tools alongside Keras-Bio when you need:
- **NVIDIA BioNeMo**: You are already standardized on enterprise NVIDIA DGX/NIM clusters and want managed Megatron-scale pretraining from scratch on hundreds of H100s.
- **Standalone Baker Lab / Boltz / AlphaFold 3 repos**: You need bleeding-edge research checkpoints on day 0 before they are ported and parity-verified into `keras-bio`.
- **RDKit / Biopython / Scanpy**: You need deep cheminformatics substructure manipulation, full crystallographic refinement, or large-scale AnnData preprocessing — all of which pair cleanly with `keras-bio`'s NumPy/Keras tensors.
- **Cradle.bio**: You want a turnkey managed web UI and SaaS platform with dedicated wet-lab customer success rather than an open-source Python engineering framework.
