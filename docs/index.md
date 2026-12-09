<div class="hero-container">
  <div class="hero-title">Keras-Bio</div>
  <div class="hero-subtitle">
    The unified, multi-backend operating system for <strong>BioML &amp; Protein AI</strong>.<br>
    Design enzymes, fold 3D structures, screen drug candidates, embed 1M-bp genomes, and model single-cell perturbations — with <strong>one clean Keras 3 API</strong> running on <strong>JAX, PyTorch, or TensorFlow</strong>.
  </div>
  <div class="hero-buttons">
    <a href="tracks/beginner/" class="btn-primary">Start Beginner Track (60s)</a>
    <a href="applications/" class="btn-secondary">Explore Applications</a>
    <a href="comparison/" class="btn-secondary">Compare vs. Industry</a>
    <a href="https://huggingface.co/anasrz" class="btn-secondary">Live Pretrained Hub</a>
  </div>
</div>

<div class="stat-strip">
  <div><strong>14</strong><span>model families (37 classes)</span></div>
  <div><strong>21+</strong><span>native HF weights live</span></div>
  <div><strong>&lt; 1e-4</strong><span>verified PyTorch parity</span></div>
  <div><strong>3</strong><span>backends, zero lock-in</span></div>
  <div><strong>0</strong><span>mandatory CUDA/PyTorch deps</span></div>
</div>

---

## Why BioML Teams Switch to Keras-Bio

If you have ever tried combining **ESM-2**, **LigandMPNN**, **ESMFold**, **ChemBERTa**, **HyenaDNA**, and **scGPT** in one research workflow, you already know the hidden tax of modern computational biology:

- **6 separate GitHub repos** with incompatible PyTorch, CUDA, Triton, FlashAttention, and NumPy pins.
- **Hours wasted converting weights** or debugging subtle numerical drift when moving models into production.
- **Complete framework lock-in** — your training code on PyTorch won't run on JAX TPUs or TensorFlow serving pipelines.
- **No path from model inference to wet-lab decisions** — you still have to hand-roll mmCIF/SDF parsers, LoRA fine-tuning, developability filters, surrogate ensembles, and Pareto lead selection.

<div class="value-box">
<strong>The Keras-Bio Value Equation</strong><br><br>
Every design choice in <code>keras-bio</code> maximizes your scientific outcome while crushing setup time and engineering friction to zero:
<ul>
  <li><strong>Dream Outcome:</strong> One cohesive multi-modal BioML stack spanning <strong>Proteins → DNA → 3D Structure → Enzyme/Ligand Design → Small Molecules → Single-Cell Omics</strong>, complete with closed-loop DBTL optimization.</li>
  <li><strong>Verified Certainty (Authority &amp; Proof):</strong> Every ported architecture is numerically tested in CI against the original peer-reviewed weights from <em>Meta AI, Baker Lab/IPD, Rostlab, IBM Research, DeepChem, Broad/Harvard, and Stanford</em> — down to <code>1.36e-5</code> on real RCSB crystal structures and <code>0.9976</code> PBMC clustering cosine similarity.</li>
  <li><strong>Zero Time Delay:</strong> Native backend-agnostic Keras 3 weights are already hosted at <code>huggingface.co/anasrz/keras-bio-*</code>. Pass <code>pretrained=True</code> and get real predictions in <strong>3 lines of code</strong>.</li>
  <li><strong>Zero Effort &amp; Zero Lock-In:</strong> Pure <code>keras</code> + <code>numpy</code> core. Built-in <code>enable_lora()</code>, <code>push_to_hub()</code>, PDB/mmCIF/SDF/XYZ I/O, and runnable Colab notebooks on every page — switch between <strong>JAX, PyTorch, and TensorFlow</strong> with one env variable.</li>
</ul>
</div>

---

## Interactive Architecture: The Full BioML Stack

```mermaid
flowchart TB
    subgraph INPUTS["Biological Modalities (Zero-Dep Parsers)"]
        P_IN["Protein Sequences<br/>FASTA / AA Strings"]
        S_IN["3D Structures &amp; Ligands<br/>PDB / mmCIF + HETATM"]
        D_IN["Genomic DNA<br/>Up to 1M bp"]
        M_IN["Small Molecules &amp; Drugs<br/>SMILES / SDF / XYZ"]
        C_IN["Single-Cell Omics<br/>Count Matrices / Rank Tokens"]
    end

    subgraph MODELS["14 Foundation Model Families (One Keras 3 API)"]
        P_MOD["ESM-2 · ProtT5 · ProGen2"]
        S_MOD["ESMFold · SE(3) FrameDiff<br/>ProteinMPNN · LigandMPNN"]
        D_MOD["DNABERT · HyenaDNA"]
        M_MOD["ChemBERTa · MolFormer<br/>EGNN · SchNet · MPNN"]
        C_MOD["Geneformer · scGPT"]
    end

    subgraph ADAPT["Hub, LoRA &amp; Closed-Loop Engineering"]
        HUB["Keras-Bio Hub (anasrz/keras-bio-*)<br/>pretrained=True · pull() · push_to_hub()"]
        LORA["Native Multi-Backend LoRA<br/>enable_lora() · merge_lora()"]
        DBTL["Closed-Loop DBTL Campaigns<br/>Ensemble Surrogates · Pareto Lead Selection"]
    end

    subgraph BACKENDS["Write Once, Run Everywhere"]
        B1["JAX / XLA / TPU"]
        B2["PyTorch / CUDA"]
        B3["TensorFlow / Serving"]
    end

    P_IN --> P_MOD
    S_IN --> S_MOD
    D_IN --> D_MOD
    M_IN --> M_MOD
    C_IN --> C_MOD

    P_MOD & S_MOD & D_MOD & M_MOD & C_MOD --> HUB
    HUB --> LORA --> DBTL
    DBTL --> B1 & B2 & B3
```

---

## Your First Biological Result in 3 Lines (< 60 Seconds)

No PyTorch conversion scripts. No broken custom CUDA ops. Pick your modality and run immediately on **JAX, PyTorch, or TensorFlow**:

=== "Enzyme & Ligand Design (LigandMPNN + mmCIF)"

    ```python
    from keras_bio.design.ligand_mpnn import LigandMPNNModel

    # Pulls native Keras 3 weights directly from anasrz/keras-bio-ligandmpnn-v-32-010-25
    model = LigandMPNNModel(pretrained=True)

    # Auto-extracts protein chains AND catalytic metals/substrates (ZN, ATP, JZ4) from .cif or .pdb
    result = model.design_from_structure("3HTB.cif", num_samples=4, temperature=0.1)
    print("Ligands:", result["ligand_res_names"], "| Best recovery:", f"{max(result['sequence_recovery']):.1%}")
    ```

=== "Protein LoRA Fine-Tuning & Push to Hub (ESM-2)"

    ```python
    from keras_bio.protein.esm2 import ESM2ForSequenceClassification

    # Pulls pretrained ESM-2 backbone from anasrz/keras-bio-esm2-t6-8m + fresh 2-class head
    model = ESM2ForSequenceClassification(num_labels=2, pretrained=True)
    model.enable_lora(rank=8, alpha=16, target_modules="attention", modules_to_save=("classifier",))
    # ... train with standard model.fit(...) on TF, PyTorch, or JAX ...
    model.push_to_hub("your-username/esm2-thermostability-lora", adapter_only=True)
    ```

=== "Small-Molecule Property Prediction (ChemBERTa / MolFormer)"

    ```python
    from keras_bio.molecules.chemberta import ChemBERTaForMultiTaskRegression, ChemBERTaTokenizer

    model = ChemBERTaForMultiTaskRegression(pretrained=True)  # anasrz/keras-bio-chemberta-77m-mtr
    tok = ChemBERTaTokenizer()
    preds = model(tok(["CC(=O)Oc1ccccc1C(=O)O", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"]), training=False)
    print("200 molecular property predictions shape:", preds["predictions"].shape)
    ```

=== "Single-Cell Perturbation & Embeddings (scGPT / Geneformer)"

    ```python
    from keras_bio.singlecell.scgpt import ScGPTForExpressionPrediction

    # Pulls 51M-param whole-human scGPT weights directly from anasrz/keras-bio-scgpt-human
    model = ScGPTForExpressionPrediction(pretrained=True)
    ```

=== "1M-bp Genomics (HyenaDNA)"

    ```python
    from keras_bio.dna.hyena import HyenaDNAModel, HyenaDNATokenizer

    model = HyenaDNAModel(pretrained=True)  # anasrz/keras-bio-hyenadna-tiny-1k
    embeddings = model.embed(["ACGTACGT" * 64], tokenizer=HyenaDNATokenizer(), pool="mean")
    ```

---

## Choose Your Learning Track (Start to Finish)

Whether you are writing your first biological ML script today or deploying closed-loop wet-lab campaigns across a 10-scientist biopharma team, follow the track built for your level:

<div class="grid-cards">
  <div class="card">
    <span class="track-badge track-beginner">Beginner Track</span>
    <h3>0 → First BioML Results</h3>
    <p>New to biological AI? Learn how proteins, DNA, molecules, and structures become tensors, install <code>keras-bio</code>, and run 4 real models in under 10 minutes.</p>
    <p style="margin-top:0.75rem"><a href="tracks/beginner/"><strong>Start Beginner Track →</strong></a></p>
  </div>
  <div class="card">
    <span class="track-badge track-intermediate">Intermediate Track</span>
    <h3>LoRA, Hub &amp; Structure Design</h3>
    <p>Fine-tune pretrained protein, DNA, drug, and single-cell models with multi-backend LoRA, share 2 MB adapters on Hugging Face, and design enzymes with LigandMPNN on real mmCIF crystal structures.</p>
    <p style="margin-top:0.75rem"><a href="tracks/intermediate/"><strong>Start Intermediate Track →</strong></a></p>
  </div>
  <div class="card">
    <span class="track-badge track-expert">Expert Track</span>
    <h3>Closed-Loop DBTL &amp; Custom BioML</h3>
    <p>Run Cradle-style multi-round enzyme/antibody campaigns, 3D E(3)-equivariant molecular GNNs + drug discovery DBTL, multi-backend XLA/JAX scaling, and custom PyTorch weight porting.</p>
    <p style="margin-top:0.75rem"><a href="tracks/expert/"><strong>Start Expert Track →</strong></a></p>
  </div>
</div>

---

## The Complete Stack: Everything Included (Apache-2.0)

| Pillar | What You Get Out of the Box | Eliminated Pain |
| :--- | :--- | :--- |
| **14 Model Families (37 Classes)** | ESM-2, ProtT5, ProGen2, DNABERT, HyenaDNA, ESMFold, SE(3) FrameDiff, ProteinMPNN, LigandMPNN, ChemBERTa, MolFormer, EGNN/SchNet/MPNN, Geneformer, scGPT | No more stitching 12 incompatible research repos |
| **21+ Live Native Hub Checkpoints** | Pre-converted, parity-verified `.weights.h5` hosted at `anasrz/keras-bio-*` | No downloading PyTorch or running conversion scripts |
| **Multi-Backend LoRA &amp; Hub API** | `pretrained=True`, `enable_lora()`, `merge_lora()`, `save_pretrained()`, `push_to_hub()` | No PEFT/CUDA version wars; push 2 MB adapters to your own HF repo |
| **Zero-Dep Bio I/O** | PDB &amp; mmCIF parsers/writers, HETATM ligand/metal extraction, V2000 SDF &amp; XYZ readers, pure-Python tokenizers | No mandatory Biopython, RDKit, or OpenBabel install blockers |
| **Closed-Loop DBTL Engines** | Cradle-style `ProteinEngineeringCampaign` (enzymes, antibodies, binders) + `DrugDiscoveryCampaign` (QED/Ro5/PAINS, Pareto diversity) | From raw model scores straight to wet-lab-ready candidate libraries |
| **3-Backend CI &amp; Parity Guarantee** | Every commit tested on TensorFlow, PyTorch, and JAX with strict numerical parity gates | Never guess whether a port matches the published paper |

---

## Verified Numerical Parity (Zero-Drift Guarantee)

Every single ported model is verified against its official upstream PyTorch checkpoint on real biological data (RCSB crystal structures, SMILES drugs, and human PBMC single-cell profiles):

| Domain | Model | Official Reference | Verified Max Abs. Diff (Float32) | Real Biological Sanity Check |
| :--- | :--- | :--- | :---: | :--- |
| **Protein** | [**ESM-2**](models/protein/esm2.md) | Meta AI (`facebook/esm2_*`) | `< 1e-4` (contacts `< 1e-4`) | Zero-shot mutation fitness &amp; PLL |
| **Protein** | [**ProtT5**](models/protein/prot_t5.md) | Rostlab (`prot_t5_xl_*`) | `< 1e-4` | Ungated &amp; gated-GELU T5 parity |
| **Protein** | [**ProGen2**](models/protein/progen2.md) | Salesforce (`progen2-*`) | `< 5e-4` | Autoregressive sequence generation |
| **DNA** | [**DNABERT**](models/dna/dnabert.md) | `zhihan1996/DNA_bert_*` | `< 1e-4` (pooler) / `< 5e-4` | Promoter &amp; splice-site k-mer MLM |
| **DNA** | [**HyenaDNA**](models/dna/hyenadna.md) | Stanford (`LongSafari/hyenadna-*`) | `< 1e-4` | Long-range FFT convolution up to 1M bp |
| **Structure** | [**ESMFold**](models/structure/esmfold.md) | Meta AI (`facebook/esmfold_v1`) | `< 1e-4` pLDDT / `< 0.15 Å` | Direct sequence → 3D PDB export |
| **Design** | [**ProteinMPNN**](models/design/protein_design.md) | Baker Lab (`dauparas/ProteinMPNN`) | `1.69e-5` | `> 40%` native recovery on `1CRN` &amp; `1UBQ` |
| **Design** | [**LigandMPNN**](models/design/protein_design.md) | Baker Lab (`dauparas/LigandMPNN`) | **`1.36e-5`** (`2.50e-6` enc.) | `58.3%` recovery &amp; `5.04`-nat pocket shift on `3HTB.cif` + Zn²⁺ on `1CA2.cif` |
| **Molecules** | [**ChemBERTa**](models/molecules/chemberta.md) | DeepChem (`ChemBERTa-77M-MLM/MTR`) | `7.63e-6` – `4.17e-5` | `> 0.99` MolWt Spearman on 200-task MTR |
| **Molecules** | [**MolFormer**](models/molecules/molformer.md) | IBM (`ibm/MoLFormer-XL-both-10pct`) | **`4.77e-6`** (hidden) | Linear attention + RoPE SMILES embeddings |
| **Molecules** | [**3D/2D GNNs**](models/molecules/gnn_and_dbtl.md) | E(3) EGNN, SchNet, MPNN | Exact $E(3)$ equivariance (`< 1e-5`) | Rotation/reflection invariance + Drug DBTL |
| **Single-Cell** | [**Geneformer**](models/singlecell/geneformer.md) | Broad/Harvard (`Geneformer-V1-10M`) | **`1.72e-5`** (hidden) | `0.975` PBMC T-cell cosine clustering + *in silico* KO |
| **Single-Cell** | [**scGPT**](models/singlecell/scgpt.md) | Wang Lab (`tdc/scGPT` 51M) | **`7.63e-6`** (hidden) | `0.9976` PBMC T-cell cosine clustering |

!!! success "The Parity Promise"
    If you find an input where a Keras-Bio model drifts from its official PyTorch checkpoint beyond float32 tolerance, we treat it as a priority-1 bug. [Open an issue](https://github.com/anas-rz/keras-bio/issues) with the sequence/structure and checkpoint ID.

---

## Ready to Go Deeper?

- **[Explore Real-World Applications →](applications.md)** — See concrete end-to-end recipes for antibody engineering, enzyme catalysis, hit-to-lead small molecules, gene therapy, and single-cell target discovery.
- **[See How Keras-Bio Compares →](comparison.md)** — Honest side-by-side comparison with BioNeMo, Hugging Face Transformers + PEFT, Fair-ESM, DeepChem, OpenFold/RFdiffusion, scvi-tools, and Cradle.bio.
- **[Hub, Pretrained Weights &amp; LoRA Guide →](guides/hub_and_lora.md)** — Pull from `anasrz/keras-bio-*`, fine-tune with LoRA, and push your own adapters in 5 lines.
