# DNABERT

**DNABERT** is a foundation model tailored for genomic DNA sequences that uses overlapping $k$-mer tokenization and bidirectional Transformer encoders.

!!! info "Paper & parity"
    **Paper:** Ji et al., "DNABERT: pre-trained Bidirectional Encoder Representations from Transformers model for DNA-language in genome", *Bioinformatics* 2021.  
    **Parity:** tested in CI against the official Hugging Face implementation: hidden states and pooler output within `1e-4`, MLM logits within `5e-4`.

## Overview

- **Tokenization**: Overlapping $k$-mers ($k=3, 4, 5, 6$) translating nucleotide strings (e.g. `ATCG...`) into $k$-mer tokens.
- **Tasks**: Promoter detection, transcription factor binding site (TFBS) identification, splice site prediction, and masked genomic language modeling.
- **Module**: `keras_bio.dna.dnabert`
- **Native Hub Pretrained**: `DNABERTForMaskedLM(pretrained=True)` (`anasrz/keras-bio-dnabert-6`, `dnabert_3`)

## Architecture Diagram

```mermaid
flowchart LR
    DNA["DNA Sequence<br/>'ATCGATCG...'"] --> KMER["Sliding k-mer Tokenizer<br/>(k=3..6 Overlapping Tokens)"]
    KMER --> EMB["Word + Position + Type Embeddings"]
    EMB --> ENC["12× Bidirectional BERT Blocks<br/>Multi-Head Self-Attention + GELU FFN"]
    ENC --> HEADS["Promoter / Splice / TFBS Classifier<br/>or Masked k-mer LM Head"]
```

---

## Quickstart

```python
from keras_bio.dna.dnabert import (
    DNABERTConfig,
    DNABERTModel,
    DNABERTTokenizer,
)

# 1. Initialize 6-mer genomic tokenizer
tokenizer = DNABERTTokenizer(kmer=6)
sequences = [
    "ATCGATCGATCGATCGATCGATCG",
    "GCTAGCTAGCTAGCTA",
]

# 2. Tokenize DNA sequences
batch = tokenizer(sequences, padding=True, return_tensors="np")

# 3. Model instantiation
config = DNABERTConfig.from_preset("dnabert_6")
model = DNABERTModel(config)

# 4. Extract sequence representations
embeddings = model.embed(sequences, tokenizer=tokenizer, pool="mean")
```

---

## Classification Heads

```python
from keras_bio.dna.dnabert import DNABERTForSequenceClassification

classifier = DNABERTForSequenceClassification(config, num_labels=2)
logits = classifier(batch["input_ids"], attention_mask=batch["attention_mask"])
```

---

## Next steps

- Run this page as a notebook with the **Open in Colab** button at the top.
- Need longer context at single-nucleotide resolution? Try [HyenaDNA](hyenadna.md).
- Found a mismatch with the reference model? [Report it](https://github.com/anas-rz/keras-bio/issues): parity bugs get priority.
