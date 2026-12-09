# MolFormer

**MoLFormer** (IBM Research) is a chemical language model pretrained on 1.1 billion SMILES molecules from PubChem and ZINC using **Rotary Position Embeddings (RoPE)** and **$O(N)$ Generalized Random Feature Linear Attention**.

!!! info "Paper & parity"
    **Paper:** Ross et al., "Large-Scale Chemical Language Representations Capture Molecular Structure and Properties", *Nature Machine Intelligence* 2022.  
    **Parity:** tested in CI against the official Hugging Face checkpoint (`ibm/MoLFormer-XL-both-10pct`, `deterministic_eval=True`) across TensorFlow, PyTorch, and JAX:
    - Tokenizer: exact token-ID match on the full 2,362-token SMILES regex vocabulary
    - Backbone hidden states & pooler output: within `1e-4` (measured `< 5e-6`)
    - Masked LM logits: within `2e-4` (measured `1.7e-5`)
    - Classification head (2-layer residual MLP): within `1e-5`

## Overview

- **Tokenization**: Zero-dependency `MolFormerTokenizer` reproducing IBM's exact 2,362-token Schwaller SMILES regex vocabulary (`<bos>`, `<eos>`, `<pad>`, `<mask>`, `<unk>`, multi-char atoms `Cl`/`Br`, stereochemistry `[C@H]`/`[C@@H]`, charges `[O-]`).
- **Architecture**: RoPE + orthogonal random feature map (`ReLU` kernel, 32 components/head) + $O(N)$ linear self-attention + Post-LN blocks + final LayerNorm + masked mean pooling (`masked_avg_pool1d`).
- **Models**: `MolFormerModel`, `MolFormerForMaskedLM`, and `MolFormerForSequenceClassification`.
- **Module**: `keras_bio.molecules.molformer`
- **Native Hub Pretrained**: `MolFormerForMaskedLM(pretrained=True)` (`anasrz/keras-bio-molformer-xl-both-10pct`)

## Architecture Diagram

```mermaid
flowchart LR
    SM["SMILES String"] --> TOK["MolFormerTokenizer<br/>2,362-Token Schwaller Regex"]
    TOK --> ENC["12× MoLFormer Layers<br/>RoPE + O(N) Orthogonal Random<br/>Feature Linear Attention"]
    ENC --> POOL["Masked Mean Pooling"]
    POOL --> HEAD["Molecular Embeddings / MLM /<br/>Residual MLP Classifier + LoRA"]
```

---

## Quickstart

```python
from keras import ops
from keras_bio.molecules.molformer import (
    MolFormerConfig,
    MolFormerModel,
    MolFormerTokenizer,
)

# 1. Tokenize SMILES strings (zero external dependencies)
tokenizer = MolFormerTokenizer()
smiles = [
    "CCO",                              # Ethanol
    "c1ccccc1",                         # Benzene
    "CC(=O)Oc1ccccc1C(=O)O",            # Aspirin
    "O=C(O)Cc1ccccc1Nc1c(Cl)cccc1Cl",   # Diclofenac
]

# 2. Build a MolFormer backbone (or load pretrained IBM weights via .from_hf)
config = MolFormerConfig.from_preset("molformer_xl_both_10pct")
model = MolFormerModel(config)

# 3. Extract L2-normalized molecular embeddings via O(N) linear attention
embeddings = ops.convert_to_numpy(
    model.embed(smiles, tokenizer=tokenizer, pooling="mean", normalize=True)
)
print("Embeddings shape:", embeddings.shape)
```

---

## Loading Pretrained IBM MoLFormer-XL Weights

Loads directly from Hugging Face `model.safetensors` without requiring `trust_remote_code=True` or PyTorch:

```python
from keras import ops
from keras_bio.molecules.molformer import (
    MolFormerForMaskedLM,
    MolFormerModel,
)

# Pretrained backbone embeddings
backbone = MolFormerModel.from_hf("ibm/MoLFormer-XL-both-10pct")
emb = ops.convert_to_numpy(
    backbone.embed(["c1ccccc1", "Cc1ccccc1", "CCCCCCCCCC"], normalize=True)
)
print("Benzene-Toluene cosine sim:", float(emb[0] @ emb[1]))
print("Benzene-Decane cosine sim:", float(emb[0] @ emb[2]))

# Masked SMILES infilling & pseudo-log-likelihood scoring
mlm = MolFormerForMaskedLM.from_hf("ibm/MoLFormer-XL-both-10pct")
print(mlm.predict_masked("CC(=<mask>)Oc1ccccc1C(=O)O", top_k=3))
print("Aspirin PLL:", mlm.score_smiles("CC(=O)Oc1ccccc1C(=O)O"))
```

---

## Molecular Property Classification

```python
from keras_bio.molecules.molformer import (
    MolFormerConfig,
    MolFormerForSequenceClassification,
    MolFormerTokenizer,
)

tokenizer = MolFormerTokenizer()
batch = tokenizer(["CCO", "CC(=O)Oc1ccccc1C(=O)O"], padding=True, return_tensors="np")

config = MolFormerConfig.from_preset("molformer_xl_both_10pct", num_labels=2)
classifier = MolFormerForSequenceClassification(config)
logits = classifier(batch, training=False)["logits"]
```

---

## Next steps

- Run this page as a notebook with the **Open in Colab** button at the top.
- Compare with [ChemBERTa](chemberta.md) (including its 199-task MTR physicochemical predictor).
- See the [Molecules API Reference](../../api/molecules.md) for full class signatures.
