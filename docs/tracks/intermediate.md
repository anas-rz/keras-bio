<span class="track-badge track-intermediate">Intermediate Track · 25 Minutes</span>

# Intermediate Track: LoRA Fine-Tuning, Hub Sharing & Ligand-Aware Enzyme Design

Now that you can run pretrained models out of the box, this guide takes you through the three highest-leverage workflows used daily by applied BioML engineers:

1. **Multi-Backend LoRA Fine-Tuning** on your own protein or molecular assay dataset.
2. **Publishing & Pulling 2 MB LoRA Adapters** on your own Hugging Face account.
3. **Atomic-Context Enzyme Design** directly on real RCSB **mmCIF** crystal structures with **LigandMPNN**.
4. **Single-Cell Transcriptomics & *In Silico* Gene Knockout** with **Geneformer** and **scGPT**.

---

## Workflow Map

```mermaid
flowchart TB
    HUB["Pull Pretrained Backbone<br/>anasrz/keras-bio-*"] --> TASK{"Choose Workflow"}

    TASK -->|Assay Data| LORA["1. Enable Native Keras 3 LoRA<br/>enable_lora(rank=8, modules_to_save=['classifier'])"]
    LORA --> FIT["2. Standard model.fit(...)<br/>(TF · PyTorch · JAX)"]
    FIT --> PUSH["3. Push 2 MB Adapter to Your HF Repo<br/>push_to_hub('you/my-lora', adapter_only=True)"]

    TASK -->|3D Enzyme Complex| CIF["1. Parse .cif / .pdb + HETATM Ligands<br/>parse_structure_with_ligands('3HTB.cif')"]
    CIF --> LMPNN["2. LigandMPNN Sequence Design<br/>design_from_structure(fixed_positions=...)"]
    LMPNN --> RANK["3. Filter Developability &amp; Rank with ESM-2 PLL"]

    TASK -->|Single-Cell Counts| SC["1. Rank-Encode Cells (Geneformer)<br/>or Expression-Encode (scGPT)"]
    SC --> KO["2. In Silico Gene Knockout &amp; Cell Clustering"]
```

---

## 1. LoRA Fine-Tuning & Pushing to Your Hugging Face Repo

Suppose you have a wet-lab dataset of 500 proteins labeled as thermostable (`1`) vs. unstable (`0`). Full fine-tuning risks overfitting and creates gigabyte checkpoints. With Keras-Bio's native LoRA, you train **< 1% of parameters** and push a **~2 MB adapter** directly to your own Hugging Face account:

```python
import keras
import numpy as np
from keras_bio.protein.esm2 import ESM2ForSequenceClassification, ESMTokenizer

# 1. Load pretrained ESM-2 35M backbone from anasrz/keras-bio-esm2-t12-35m + fresh 2-class head
model = ESM2ForSequenceClassification(num_labels=2, pretrained="esm2_t12_35m")

# 2. Freeze backbone weights & biases; enable LoRA on attention projections + keep classifier trainable
stats = model.enable_lora(
    rank=8,
    alpha=16.0,
    target_modules="attention",
    modules_to_save=("classifier",),
)
print(
    f"LoRA on {len(stats['matched_layers'])} layers | "
    f"Trainable: {stats['trainable_params']:,} / {stats['total_params']:,} ({stats['trainable_pct']:.2f}%)"
)

# 3. Tokenize your sequences & train on TensorFlow, PyTorch, or JAX
tokenizer = ESMTokenizer()
seqs = ["MKTVRQERLKSIVRILERSK", "ACDEFGHIKLMNPQRSTVWY", "MKTIIALSYIFCLVFADYK", "GGGGSGGGGSGGGGS"]
labels = np.array([1, 0, 1, 0], dtype=np.int32)
tokens = tokenizer(seqs, padding=True)

inp_ids = keras.Input(shape=(None,), dtype="int32", name="input_ids")
inp_mask = keras.Input(shape=(None,), dtype="int32", name="attention_mask")
train_model = keras.Model(
    {"input_ids": inp_ids, "attention_mask": inp_mask},
    model({"input_ids": inp_ids, "attention_mask": inp_mask})["logits"],
)
train_model.compile(
    optimizer=keras.optimizers.AdamW(learning_rate=3e-4, weight_decay=0.01),
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=["accuracy"],
)
train_model.fit(tokens, labels, batch_size=2, epochs=5)

# 4. Push ONLY the compact LoRA adapter + classifier head to YOUR Hugging Face repo
# (Run `huggingface-cli login` once first)
model.push_to_hub("your-username/esm2-35m-thermostability-lora", adapter_only=True)
```

Anyone on your team can now load your fine-tuned model in **one line** (Keras-Bio automatically fetches the base weights from `anasrz/keras-bio-esm2-t12-35m` and attaches your LoRA adapter):

```python
import keras_bio

# Works on TF, PyTorch, or JAX with zero extra configuration
model = keras_bio.pull("your-username/esm2-35m-thermostability-lora")

# Optional: fold LoRA into base kernels for zero-overhead serving
model.merge_lora()
```

---

## 2. Ligand-Aware Enzyme Design on Real mmCIF Structures (`LigandMPNN`)

Standard `ProteinMPNN` ignores substrates, cofactors, and catalytic metals. `LigandMPNNModel` reads `.cif` or `.pdb` files directly, automatically extracts non-polymer `HETATM` atoms (such as Zn²⁺, heme, ATP, or small-molecule substrates), locks your catalytic triad, and designs pocket-compatible sequences:

```python
from keras_bio.design.ligand_mpnn import LigandMPNNModel
from keras_bio.design.scoring import filter_developability

# Pulls official-parity native weights from anasrz/keras-bio-ligandmpnn-v-32-010-25
lmpnn = LigandMPNNModel(pretrained=True)

# Design directly on RCSB 3HTB.cif (T4 Lysozyme bound to JZ4 / PO4 / BME)
# Lock catalytic Glu11 & Asp20 (0-based indices 10, 19)
res = lmpnn.design_from_structure(
    "3HTB.cif",
    fixed_positions=[10, 19],
    num_samples=8,
    temperature=0.1,
    omit_AAs="CX",  # avoid unpaired cysteines & unknown tokens
    seed=42,
)
print("Detected ligands:", res["ligand_res_names"], f"({res['num_ligand_atoms']} atoms)")

# Screen designed candidates for solubility, charge, and sequence liabilities
passed = filter_developability(res["sequences"])
print(f"{len(passed)}/{len(res['sequences'])} candidates passed developability filters")
```

---

## 3. Single-Cell Perturbation & Gene Embeddings (`Geneformer` & `scGPT`)

Use pretrained single-cell foundation models to cluster cell types and simulate *in silico* gene knockouts before running Perturb-seq:

```python
import numpy as np
from keras_bio.singlecell.geneformer import GeneformerModel, GeneformerTokenizer

# Pulls 10M-param Geneformer V1 weights directly from anasrz/keras-bio-geneformer-v1-10m
gf = GeneformerModel(pretrained=True)
tok = GeneformerTokenizer.from_minimal_pbmc_vocab()

# Rank-value encode single-cell expression counts (cells x genes)
counts = np.random.poisson(lam=2.0, size=(4, len(tok.gene_names))).astype(np.float32)
cell_embs = gf.embed_cells(counts, tok.gene_names, tokenizer=tok)
print("Cell embeddings shape:", cell_embs.shape)

# Simulate an in-silico knockout of CD3D and measure cosine shift in cell state
ko_shift = gf.in_silico_perturbation(
    counts, tok.gene_names, tokenizer=tok, delete_genes=["CD3D"]
)
print("Mean knockout state shift:", float(np.mean(ko_shift["cosine_shifts"])))
```

---

## Ready for Production & Closed-Loop Campaigns?

In the **Expert Track**, you will combine multiple foundation models with uncertainty-aware surrogate ensembles, multi-objective Pareto selection, 3D $E(3)$-equivariant molecular GNNs, and custom PyTorch checkpoint porting.

**[Continue to the Expert Track →](expert.md)**
