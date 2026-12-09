# ESM-2 (Evolutionary Scale Modeling)

**ESM-2** (Meta AI) is a state-of-the-art protein language model trained across millions of natural evolutionary protein sequences using masked language modeling.

!!! info "Paper & parity"
    **Paper:** Lin et al., "Evolutionary-scale prediction of atomic-level protein structure with a language model", *Science* 2023.  
    **Parity:** tested in CI against the official Hugging Face implementation: hidden states and contact maps within `1e-4`, MLM logits within `5e-4`.

## Overview

- **Architecture**: Bidirectional Transformer Encoder with Rotary Position Embeddings (RoPE) and learned residue-residue contact prediction heads using Average Product Correction (APC).
- **Available Presets**:
  - `esm2_t6_8M_UR50D` (6 layers, 320 dim)
  - `esm2_t12_35M_UR50D` (12 layers, 480 dim)
  - `esm2_t30_150M_UR50D` (30 layers, 640 dim)
  - `esm2_t33_650M_UR50D` (33 layers, 1280 dim)
  - `esm2_t36_3B_UR50D` (36 layers, 2560 dim)
  - `esm2_t48_15B_UR50D` (48 layers, 5120 dim)
- **Module**: `keras_bio.protein.esm2`
- **Native Hub Pretrained**: `ESM2ForMaskedLM(pretrained=True)` (`anasrz/keras-bio-esm2-t6-8m`, `esm2_t12_35m`, `esm2_t30_150m`, `esm2_t33_650m`)

## Architecture Diagram

```mermaid
flowchart LR
    SEQ["Amino Acid Sequence<br/>'MKTVRQ...'"] --> TOK["ESMTokenizer<br/>&lt;cls&gt; ... &lt;eos&gt;"]
    TOK --> EMB["Token Embedding"]
    EMB --> LAYERS["N× Pre-LN Transformer Layers<br/>Multi-Head Attention + RoPE"]
    LAYERS --> LN["Final LayerNorm"]
    LN --> H1["LM Head (MLM / Zero-Shot PLL)"]
    LN --> H2["Contact Head (Attention Maps + APC)"]
    LN --> H3["Sequence / Token Classifier + LoRA"]
```

---

## Quickstart

```python
from keras_bio.protein.esm2 import (
    ESM2Config,
    ESM2Model,
    ESMTokenizer,
)

tokenizer = ESMTokenizer()
sequences = ["MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG"]

config = ESM2Config.from_preset("esm2_t6_8M_UR50D")
model = ESM2Model(config)

# High-level embedding extraction
embeddings = model.embed(sequences, tokenizer=tokenizer, pool="mean")
```

---

## Contact Prediction

ESM-2 can predict residue-residue contacts directly from attention maps using the contact prediction head with Average Product Correction (APC):

```python
batch = tokenizer(sequences, return_tensors="np")
contact_map = model.predict_contacts(batch["input_ids"], attention_mask=batch["attention_mask"])
print("Predicted contact map shape:", contact_map.shape)  # [batch, seq_len, seq_len]
```

---

## Masked Language Modeling

```python
from keras_bio.protein.esm2 import ESM2ForMaskedLM

mlm_model = ESM2ForMaskedLM(config)
logits = mlm_model(batch["input_ids"])["logits"]
```

---

## Next steps

- Run this page as a notebook with the **Open in Colab** button at the top.
- Fold a structure with [ESMFold](../structure/esmfold.md), which uses ESM-2 as its backbone.
- Found a mismatch with the reference model? [Report it](https://github.com/anas-rz/keras-bio/issues): parity bugs get priority.
