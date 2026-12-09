<span class="track-badge track-beginner">Beginner Track · 10 Minutes</span>

# Beginner Track: From Zero to Your First BioML Results

New to biological machine learning? You don't need a PhD in structural biology, custom CUDA builds, or 5 different repos to get real results. By the end of this 4-step guide, you will embed a protein, score a mutation, predict 200 properties of a drug molecule, and fold a 3D structure — all in pure Keras 3.

---

## Mental Model: How Biology Becomes Tensors

Every biological object maps cleanly to a standard tensor representation in `keras-bio`:

```mermaid
flowchart LR
    A["Biology Input"] --> B["Zero-Dep Tokenizer / Parser"]
    B --> C["Keras 3 Foundation Model<br/>(TF · PyTorch · JAX)"]
    C --> D["Actionable Output"]

    subgraph EXAMPLES["What Flows Through"]
        E1["Protein 'MKTII...' → int32 tokens → ESM-2 → 320-D embedding / fitness score"]
        E2["DNA 'ACGT...' → single-nt / k-mer tokens → HyenaDNA → promoter probability"]
        E3["Drug SMILES 'CC(=O)O...' → BPE tokens → ChemBERTa → 200 ADMET properties"]
        E4["3D Complex (.cif / .pdb) → (N,CA,C,O) + HETATM → LigandMPNN → designed sequences"]
    end
```

---

## Step 1: Install & Pick Any Backend (60 Seconds)

```bash
pip install keras-bio
# Pick whichever backend you already use:
pip install "jax[cpu]"        # OR: pip install torch  |  OR: pip install tensorflow-cpu
```

Switch backends anytime with one environment variable (no code changes!):

```python
import os
os.environ["KERAS_BACKEND"] = "jax"  # or "torch" or "tensorflow"

import keras
import keras_bio
print("Active backend:", keras.backend.backend())
print("Available native pretrained models:", len(keras_bio.list_presets()))
```

---

## Step 2: Embed Your First Proteins & Score a Mutation (ESM-2)

Protein language models like **ESM-2** were trained on millions of evolutionary sequences. Without any extra training, their log-probabilities correlate with whether a mutation helps or breaks a protein.

```python
from keras_bio.protein.esm2 import ESM2ForMaskedLM, ESMTokenizer
from keras_bio.design.scoring import compute_esm2_pll, score_mutations_esm2

# Pulls native Keras 3 weights directly from anasrz/keras-bio-esm2-t6-8m (no PyTorch needed!)
model = ESM2ForMaskedLM(pretrained=True)
tokenizer = ESMTokenizer()

# 1. Extract fixed-length protein embeddings for clustering / ML
wt_seq = "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG"
emb = model.esm.embed([wt_seq], tokenizer=tokenizer, pool="mean")
print("Protein embedding shape:", emb.shape)  # (1, 320)

# 2. Score single-point mutations zero-shot (higher delta = more evolutionarily favorable)
scores = score_mutations_esm2(
    model,
    tokenizer,
    wt_sequence=wt_seq,
    mutations=["K2R", "V4I", "P22G"],  # 1-based WT-pos-Mutant notation
)
for mut, delta in scores.items():
    print(f"  {mut}: delta log-likelihood = {delta:+.3f}")
```

---

## Step 3: Predict 200 Molecular Properties for Drug Candidates (ChemBERTa)

Small molecules are written as **SMILES** strings (text graphs of atoms and bonds). `ChemBERTaForMultiTaskRegression` predicts 200 physicochemical properties in one forward pass:

```python
from keras import ops
from keras_bio.molecules.chemberta import (
    ChemBERTaForMultiTaskRegression,
    ChemBERTaTokenizer,
)

model = ChemBERTaForMultiTaskRegression(pretrained=True)  # anasrz/keras-bio-chemberta-77m-mtr
tokenizer = ChemBERTaTokenizer()

drugs = [
    "CC(=O)Oc1ccccc1C(=O)O",          # Aspirin
    "Cn1cnc2c1c(=O)n(C)c(=O)n2C",     # Caffeine
    "CC(C)Cc1ccc(C(C)C(=O)O)cc1",     # Ibuprofen
]
batch = tokenizer(drugs, padding=True)
preds = ops.convert_to_numpy(model(batch, training=False)["predictions"])
print("Predictions shape (molecules x properties):", preds.shape)  # (3, 200)
```

---

## Step 4: Embed DNA Sequences & Export a 3D Protein Structure

=== "Long-Context DNA (HyenaDNA)"

    ```python
    from keras_bio.dna.hyena import HyenaDNAModel, HyenaDNATokenizer

    dna_model = HyenaDNAModel(pretrained=True)  # anasrz/keras-bio-hyenadna-tiny-1k
    dna_tok = HyenaDNATokenizer()

    promoters = ["TATAAAAGGCCTGACGTACGTACGTAGCTAGCTAGCTA"]
    dna_emb = dna_model.embed(promoters, tokenizer=dna_tok, pool="mean")
    print("DNA embedding shape:", dna_emb.shape)
    ```

=== "3D Structure Folding & PDB/mmCIF Export (ESMFold)"

    ```python
    from keras_bio.structure.esmfold import ESMFoldConfig, ESMFoldModel
    from keras_bio.structure.io import save_mmcif, save_pdb

    # Use esmfold_tiny on CPU for a fast smoke test; esmfold_v1 on GPU for production
    folder = ESMFoldModel(ESMFoldConfig.from_preset("esmfold_tiny"))
    result = folder.infer("MKTVRQERLKSIVRILERSK", num_recycles=2)

    print("Mean pLDDT confidence:", float(result["plddt"].mean()))
    save_pdb(result["structures"][0], "my_first_protein.pdb")
    save_mmcif(result["structures"][0], "my_first_protein.cif")
    ```

---

## What You Just Accomplished

```mermaid
flowchart LR
    S1["Step 1<br/>Install + Pick Backend"] --> S2["Step 2<br/>Protein Embeddings &amp;<br/>Zero-Shot Mutations"]
    S2 --> S3["Step 3<br/>200 Drug Properties<br/>from SMILES"]
    S3 --> S4["Step 4<br/>DNA Embeddings &amp;<br/>3D Structure Export"]
    S4 --> NEXT["Next: Intermediate Track<br/>LoRA, Hub &amp; LigandMPNN"]
```

Ready to fine-tune models on your own wet-lab data and design real enzymes?

**[Continue to the Intermediate Track →](intermediate.md)**
