# ChemBERTa

**ChemBERTa** (ChemBERTa-1 and ChemBERTa-2) is a RoBERTa-based chemical language model pretrained on up to 77 million PubChem SMILES strings for molecular representation learning, masked SMILES infilling, ADMET property classification, and 199-task physicochemical property regression (MTR).

!!! info "Papers & parity"
    **Papers:** Chithrananda et al., "ChemBERTa: Large-Scale Self-Supervised Pretraining for Molecular Property Prediction" (2020); Ahmad et al., "ChemBERTa-2: Towards Chemical Foundation Models" (2022).  
    **Parity:** tested in CI against official Hugging Face PyTorch checkpoints across TensorFlow, PyTorch, and JAX:
    - `DeepChem/ChemBERTa-77M-MLM`: hidden states within `1e-4`, MLM logits within `2e-4`
    - `DeepChem/ChemBERTa-77M-MTR`: 199-task regression predictions within `1e-4` (normalized)
    - `seyonec/ChemBERTa-zinc-base-v1`: pure-Python BPE tokenizer exact token-ID match and MLM logits within `1e-4`

## Overview

- **Tokenization**: Zero-dependency `ChemBERTaTokenizer` supporting:
  - `mode="smiles"` (default): atom/bracket SMILES regex tokenization (`Cl`, `Br`, `[C@H]`, `[O-]`, `>>`) with the built-in 591-token ChemBERTa-2 vocabulary.
  - `mode="hf_compat"`: exact compatibility with Hugging Face's `DeepChem/ChemBERTa-77M-*` tokenizer.
  - `mode="bpe"`: pure-Python byte-level BPE matching `seyonec/ChemBERTa-zinc-base-v1`.
- **Models**: `ChemBERTaModel`, `ChemBERTaForMaskedLM`, `ChemBERTaForSequenceClassification`, and `ChemBERTaForMultiTaskRegression`.
- **Module**: `keras_bio.molecules.chemberta`
- **Native Hub Pretrained**: `ChemBERTaForMaskedLM(pretrained=True)` (`anasrz/keras-bio-chemberta-77m-mlm`), `ChemBERTaForMultiTaskRegression(pretrained=True)` (`chemberta_77m_mtr`), `chemberta_zinc_base_v1`

## Architecture Diagram

```mermaid
flowchart LR
    SM["SMILES String<br/>'CC(=O)Oc1ccccc1C(=O)O'"] --> TOK["ChemBERTaTokenizer<br/>Regex / HF-Compat / Byte-BPE"]
    TOK --> ROB["RoBERTa Transformer Encoder<br/>Multi-Head Attention + GELU FFN"]
    ROB --> H1["MLM Head<br/>(SMILES Infilling)"]
    ROB --> H2["199-Task MTR Head<br/>(Physicochemical Properties)"]
    ROB --> H3["ADMET Classifier + LoRA"]
```

---

## Quickstart

```python
from keras import ops
from keras_bio.molecules.chemberta import (
    ChemBERTaConfig,
    ChemBERTaModel,
    ChemBERTaTokenizer,
)

# 1. Tokenize SMILES strings (zero external dependencies)
tokenizer = ChemBERTaTokenizer(mode="smiles")
smiles = [
    "CCO",                           # Ethanol
    "c1ccccc1",                      # Benzene
    "CC(=O)Oc1ccccc1C(=O)O",         # Aspirin
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",  # Caffeine
]

# 2. Build a ChemBERTa backbone (or load pretrained weights with .from_hf)
config = ChemBERTaConfig.from_preset("chemberta_77m_mlm")
model = ChemBERTaModel(config)

# 3. Extract L2-normalized molecular embeddings
embeddings = ops.convert_to_numpy(
    model.embed(smiles, tokenizer=tokenizer, pooling="mean", normalize=True)
)
print("Embeddings shape:", embeddings.shape)
```

---

## Loading Pretrained Checkpoints (MLM & 199-Task MTR)

```python
from keras_bio.molecules.chemberta import (
    ChemBERTaForMaskedLM,
    ChemBERTaForMultiTaskRegression,
    ChemBERTaTokenizer,
)

tok = ChemBERTaTokenizer(mode="hf_compat")

# Masked SMILES infilling & pseudo-log-likelihood scoring
mlm = ChemBERTaForMaskedLM.from_hf("DeepChem/ChemBERTa-77M-MLM")
print(mlm.predict_masked("CC(=[MASK])Oc1ccccc1C(=O)O", tokenizer=tok, top_k=3))
print("Aspirin PLL:", mlm.score_smiles("CC(=O)Oc1ccccc1C(=O)O", tokenizer=tok))

# Simultaneous prediction of 199 physicochemical properties (RDKit descriptors)
mtr = ChemBERTaForMultiTaskRegression.from_hf("DeepChem/ChemBERTa-77M-MTR")
properties = mtr.predict_properties(
    ["CC(=O)Oc1ccccc1C(=O)O", "CC(C)Cc1ccc(C(C)C(=O)O)cc1"],
    tokenizer=tok,
    denormalize=True,
)
print("Predicted property matrix:", properties.shape)
```

---

## Molecular Property Classification

```python
from keras_bio.molecules.chemberta import (
    ChemBERTaConfig,
    ChemBERTaForSequenceClassification,
    ChemBERTaTokenizer,
)

tokenizer = ChemBERTaTokenizer()
batch = tokenizer(["CCO", "CC(=O)Oc1ccccc1C(=O)O"], padding=True, return_tensors="np")

config = ChemBERTaConfig.from_preset("chemberta_77m_mlm", num_labels=2)
classifier = ChemBERTaForSequenceClassification(config)
logits = classifier(batch, training=False)["logits"]
```

---

## Next steps

- Run this page as a notebook with the **Open in Colab** button at the top.
- See the [Molecules API Reference](../../api/molecules.md) for all classes, presets, and weight converters.
- Found a mismatch with a reference checkpoint? [Report it](https://github.com/anas-rz/keras-bio/issues): parity bugs get priority.
