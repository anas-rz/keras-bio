# HyenaDNA

**HyenaDNA** is a genomic foundation model that processes ultra-long DNA sequences at single-nucleotide resolution using subquadratic long convolutions via FFT.

!!! info "Paper & parity"
    **Paper:** Nguyen et al., "HyenaDNA: Long-Range Genomic Sequence Modeling at Single Nucleotide Resolution", *NeurIPS* 2023.  
    **Parity:** tested in CI against the official Hugging Face implementation: pretrained logits within `1e-4`.

## Overview

- **Tokenization**: Pure character-level single-nucleotide resolution (`A`, `C`, `G`, `T`, `N`).
- **Core Mechanism**: Hyena recurrence with implicit long convolution filters parametrized by MLPs, sine activations, and exponential window modulations. Convolutions are evaluated in $O(L \log L)$ time via the Convolution Theorem and Fast Fourier Transforms (`ops.rfft` / `ops.irfft`).
- **Context Length**: Scales from 1k up to 1M base pairs.
- **Module**: `keras_bio.dna.hyena`
- **Native Hub Pretrained**: `HyenaDNAModel(pretrained=True)` (`anasrz/keras-bio-hyenadna-tiny-1k`, `hyenadna_small_32k`)

## Architecture Diagram

```mermaid
flowchart LR
    DNA["Ultra-Long DNA<br/>(1k → 1M Base Pairs)"] --> TOK["Single-Nucleotide Tokenizer<br/>A · C · G · T · N"]
    TOK --> PROJ["Short Depthwise Conv1D<br/>(v, x1, x2 Projections)"]
    PROJ --> FFT["Implicit Long Filter MLP<br/>+ O(L log L) FFT Convolution"]
    FFT --> GATE["Multiplicative Data Gating<br/>+ Residual MLP"]
    GATE --> OUT["Single-Nucleotide Embeddings<br/>/ Causal LM / Sequence Classifier"]
```

---

## Quickstart

```python
from keras_bio.dna.hyena import (
    HyenaDNAConfig,
    HyenaDNAModel,
    HyenaDNATokenizer,
)

# 1. Single-nucleotide tokenizer
tokenizer = HyenaDNATokenizer()
dna_seqs = ["ACTG" * 32, "GATC" * 16]

# 2. Initialize Model
config = HyenaDNAConfig.from_preset("hyenadna_tiny_1k")
model = HyenaDNAModel(config)

# 3. Extract embeddings
embeddings = model.embed(dna_seqs, tokenizer=tokenizer, pool="mean")

# 4. Tokenize for direct model calls
batch = tokenizer(dna_seqs, padding=True, return_tensors="np")
```

---

## Causal Generation & Classification

```python
from keras_bio.dna.hyena import (
    HyenaDNAForCausalLM,
    HyenaDNAForSequenceClassification,
)

# Causal next-token prediction
lm_model = HyenaDNAForCausalLM(config)
logits = lm_model(batch["input_ids"])["logits"]

# Chromatin profile or enhancer classification
classifier = HyenaDNAForSequenceClassification(config, num_labels=2)
preds = classifier(batch["input_ids"])["logits"]
```

---

## Next steps

- Run this page as a notebook with the **Open in Colab** button at the top.
- Compare against k-mer representations with [DNABERT](dnabert.md).
- Found a mismatch with the reference model? [Report it](https://github.com/anas-rz/keras-bio/issues): parity bugs get priority.
