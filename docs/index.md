<div class="hero-container">
  <div class="hero-title">Keras-Bio</div>
  <div class="hero-subtitle">
    Fold proteins, embed genomes, and fine-tune biological foundation models in a few lines of Keras,
    on <strong>JAX</strong>, <strong>PyTorch</strong>, or <strong>TensorFlow</strong>.
    Numerically tested against the original models.
  </div>
  <div class="hero-buttons">
    <a href="getting-started/installation/" class="btn-primary">Get your first result in 60s</a>
    <a href="https://colab.research.google.com/github/anas-rz/keras-bio/blob/main/notebooks/index.ipynb" class="btn-secondary">Try it free in Colab</a>
    <a href="https://github.com/anas-rz/keras-bio" class="btn-secondary">GitHub</a>
  </div>
</div>

<div class="stat-strip">
  <div><strong>5</strong><span>model families</span></div>
  <div><strong>20+</strong><span>presets &amp; checkpoints</span></div>
  <div><strong>3</strong><span>backends, one API</span></div>
  <div><strong>119</strong><span>tests in CI</span></div>
</div>

## The problem Keras-Bio solves

The best biological foundation models were each released in a single framework with its own conventions. ESM-2 and ESMFold come in one codebase, ProtT5 in another, and DNABERT and HyenaDNA in others again. Combining them usually means juggling separate repos, conflicting dependencies, and lock-in to one backend.

**Keras-Bio puts all of them behind one consistent Keras 3 API**, so you write your code once and run it on the backend you already use.

<div class="grid-cards">
  <div class="card">
    <h3><span>🧬</span> DNA & Genomics</h3>
    <p>Single-nucleotide-resolution embeddings over contexts of up to <strong>1M bp</strong> with <strong>HyenaDNA</strong>, plus k-mer representations for promoters, splice sites, and TF binding with <strong>DNABERT</strong>.</p>
  </div>
  <div class="card">
    <h3><span>🧪</span> Protein Sequences</h3>
    <p>Per-protein and per-residue embeddings, contact maps, and fine-tuning heads with <strong>ESM-2</strong> (8M → 15B) and <strong>ProtT5</strong>.</p>
  </div>
  <div class="card">
    <h3><span>📐</span> 3D Protein Folding</h3>
    <p>Sequence to 3D atomic coordinates with <strong>ESMFold</strong>, no MSAs needed. pLDDT/pTM confidence and a PDB file in one call.</p>
  </div>
  <div class="card">
    <h3><span>⚡</span> Zero Lock-In</h3>
    <p>Run on <strong>JAX</strong> (TPU/XLA), <strong>PyTorch</strong> (CUDA), or <strong>TensorFlow</strong> (Serving/TFLite), switched with a single environment variable.</p>
  </div>
</div>

---

## Rapid Demonstration

Each snippet runs on a laptop CPU. Hit **Open in Colab** at the top of this page to run them yourself in a free notebook.

=== "3D Structure Folding"

    ```python
    from keras_bio.structure.esmfold import ESMFoldConfig, ESMFoldModel

    # Load a lightweight ESMFold model (use "esmfold_v1" for the full-size architecture)
    model = ESMFoldModel(ESMFoldConfig.from_preset("esmfold_tiny"))

    # Direct folding from amino acid sequences to PDB files
    result = model.infer("MLKNVQVQLV", num_recycles=3)

    print("Mean pLDDT confidence:", result["plddt"].mean())
    with open("folded_protein.pdb", "w") as f:
        f.write(result["pdbs"][0])
    ```

=== "Protein Embeddings (ESM-2)"

    ```python
    from keras_bio.protein.esm2 import ESM2Config, ESM2Model, ESMTokenizer

    tokenizer = ESMTokenizer()
    model = ESM2Model(ESM2Config.from_preset("esm2_t6_8M_UR50D"))

    sequences = ["MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG"]
    embeddings = model.embed(sequences, tokenizer=tokenizer, pool="mean")
    print("Embedding vector shape:", embeddings.shape)  # [1, 320]
    ```

=== "Genomic Long-Context (HyenaDNA)"

    ```python
    from keras_bio.dna.hyena import HyenaDNAConfig, HyenaDNAModel, HyenaDNATokenizer

    tokenizer = HyenaDNATokenizer()
    model = HyenaDNAModel(HyenaDNAConfig.from_preset("hyenadna_tiny_1k"))

    dna_seqs = ["ACTG" * 256]
    embeddings = model.embed(dna_seqs, tokenizer=tokenizer, pool="mean")
    print("Genomic embedding shape:", embeddings.shape)  # [1, 128]
    ```

!!! tip "Want the real pretrained weights?"
    Swap the config constructor for `Model.from_hf("org/checkpoint")`, e.g.
    `ESM2Model.from_hf("facebook/esm2_t6_8M_UR50D")`. Keras-Bio downloads the official
    checkpoint and converts it for you. Install the extras first: `pip install "keras-bio[torch,transformers]"`.

---

## Everything you get

All free and open source under **Apache-2.0**.

| You get | What it does for you |
| :--- | :--- |
| **5 foundation model families** | ESM-2, ESMFold, ProtT5, DNABERT, HyenaDNA |
| **One-line pretrained loading** | `from_hf(...)` converts official PyTorch weights automatically |
| **Task heads** | Sequence classification, token classification, masked LM, conditional generation |
| **Embedding API** | `.embed(seqs, tokenizer, pool=...)`: mean-pooled or per-token features for every sequence model |
| **Structure tooling** | ESMFold with IPA, confidence metrics, and [PDB export](guides/structure_pdb.md) |
| **Dependency-free tokenizers** | Protein, k-mer, and nucleotide tokenizers with no `transformers` required |
| **Native serialization** | `model.save("x.keras")` / `keras.saving.load_model(...)` on any backend |
| **Porting recipes** | The [weight-porting guide](guides/weights_conversion.md) for any compatible checkpoint |
| **Colab notebooks** | One runnable notebook for every page in these docs |

---

## Foundation Models Matrix

Each model reimplements a peer-reviewed architecture and loads the same checkpoints researchers already use from the Hugging Face Hub.

| Category | Model | Pretrained Checkpoints | Paper | Status |
| :--- | :--- | :--- | :--- | :---: |
| **Protein Sequences** | [**ProtT5**](models/protein/prot_t5.md) | `prot_t5_xl_half_uniref50-enc`, `prot_t5_xl_uniref50` | Elnaggar et al., *IEEE TPAMI* 2021 | Ready |
| **Protein Sequences** | [**ESM-2**](models/protein/esm2.md) | `esm2_t6_8M_UR50D`, `esm2_t12_35M_UR50D`, `esm2_t30_150M_UR50D`, `esm2_t33_650M_UR50D`, `esm2_t36_3B_UR50D`, `esm2_t48_15B_UR50D` | Lin et al., *Science* 2023 | Ready |
| **DNA Sequences** | [**DNABERT**](models/dna/dnabert.md) | `dnabert_3`, `dnabert_4`, `dnabert_5`, `dnabert_6` | Ji et al., *Bioinformatics* 2021 | Ready |
| **DNA Sequences** | [**HyenaDNA**](models/dna/hyenadna.md) | `hyenadna_tiny_1k`, `hyenadna_small_32k`, `hyenadna_medium_160k`, `hyenadna_medium_450k`, `hyenadna_large_1m` | Nguyen et al., *NeurIPS* 2023 | Ready |
| **3D Structures** | [**ESMFold**](models/structure/esmfold.md) | `esmfold_v1`, `esmfold_tiny` | Lin et al., *Science* 2023 | Ready |

---

## The parity guarantee

A port is only useful if it gives the **same answers** as the original. Every model has parity tests that run the official Hugging Face PyTorch model and the Keras-Bio model on the same input. **CI fails if the outputs drift** beyond these tolerances:

| Model | What is compared | Max abs. difference |
| :--- | :--- | :--- |
| ProtT5 | Encoder hidden states, full-model logits | `< 1e-4` |
| ESM-2 | Hidden states, contact maps (`< 1e-4`), MLM logits | `< 5e-4` |
| DNABERT | Hidden states, pooler output (`< 1e-4`), MLM logits | `< 5e-4` |
| HyenaDNA | Pretrained logits | `< 1e-4` |
| ESMFold | pLDDT, pTM (`< 1e-4`), distogram (`< 1e-3`), atom positions | `< 0.15 Å` |

!!! success "Our promise"
    If you find an output that doesn't match the reference model, we treat it as a bug.
    [Open an issue](https://github.com/anas-rz/keras-bio/issues) with the sequence and checkpoint, and it gets priority.

---

## Your path from here

Work through these in order; each step builds on the one before.

1. **[Install & pick a backend](getting-started/installation.md)** (2 minutes)
2. **Run your first model**: [ESMFold](models/structure/esmfold.md), [ESM-2](models/protein/esm2.md), or [HyenaDNA](models/dna/hyenadna.md)
3. **Load real weights** with `from_hf` and extract embeddings for your own sequences
4. **Fine-tune** a classification head with standard `model.fit(...)`
5. **Ship it**: save to `.keras`, or export via your backend of choice ([Multi-Backend Guide](getting-started/backends.md))

---

## Built in the open, shaped by its users

Keras-Bio is at **v0.1**, so the API is still taking shape. Feedback and contributions made now have the most influence on how it looks at 1.0.

- ⭐ [Star the repo](https://github.com/anas-rz/keras-bio) so other researchers can find it
- 🐛 [Report a bug or parity mismatch](https://github.com/anas-rz/keras-bio/issues)
- 🗳 Request the next model: **AlphaFold**, **ChemBERTa**, **MolFormer**, **Geneformer**, and **scGPT** are on the roadmap
- 🧩 Port a model yourself using the [weight-porting guide](guides/weights_conversion.md)
