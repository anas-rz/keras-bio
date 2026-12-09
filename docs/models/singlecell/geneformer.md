# Geneformer

**Geneformer** is a single-cell transcriptomics foundation model pretrained on up to 104 million human single-cell RNA-seq profiles using **median-normalized rank-value gene encoding** for cell-state embedding, cell-type annotation, gene dosage sensitivity prediction, and *in silico* perturbation therapy discovery.

!!! info "Paper & parity"
    **Paper:** Theodoris et al., "Transfer learning enables predictions in network biology", *Nature* 2023.  
    **Parity:** tested in CI against the official Hugging Face checkpoint (`ctheodoris/Geneformer`, `Geneformer-V1-10M`) across TensorFlow, PyTorch, and JAX:
    - Hidden states: within `1e-4` (measured `1.7e-5`)
    - Masked gene logits (25,426 genes): within `2e-4` (measured `6.2e-5`)
    - Sequence & token classification heads: within `1e-5`

## Overview

- **Rank-Value Encoding (`GeneformerTokenizer`)**: Normalizes each cell to 10,000 total counts, scales each gene by its corpus-wide non-zero median expression (preventing housekeeping genes from drowning out cell-type regulators), and ranks expressed genes in descending order. Supports both **V1** (30M corpus, 2048 context) and **V2** (104M corpus, 4096 context with `<cls>`/`<eos>`).
- **Models**: `GeneformerModel` (with `.embed_cells(...)` and `.in_silico_perturbation(...)`), `GeneformerForMaskedLM`, `GeneformerForSequenceClassification`, and `GeneformerForTokenClassification`.
- **Module**: `keras_bio.singlecell.geneformer`
- **Native Hub Pretrained**: `GeneformerForMaskedLM(pretrained=True)` (`anasrz/keras-bio-geneformer-v1-10m`)

## Architecture Diagram

```mermaid
flowchart LR
    CNT["scRNA-seq Count Matrix<br/>(Cells × Genes)"] --> NORM["Library Norm (10k) ÷<br/>Corpus Gene Medians"]
    NORM --> RANK["Descending Rank-Value<br/>Gene Token Sequence"]
    RANK --> BERT["6–20× BERT Encoder<br/>(25,426 Gene Vocab)"]
    BERT --> OUT1["Cell-State Embeddings<br/>&amp; Cell-Type Classifier"]
    BERT --> OUT2["In Silico Gene Knockout<br/>(Delete / Shift Gene Rank)"]
```

---

## Quickstart

```python
import numpy as np
from keras import ops
from keras_bio.singlecell.geneformer import (
    GeneformerConfig,
    GeneformerModel,
    GeneformerTokenizer,
)

# 1. Rank-value encode single-cell RNA-seq counts
genes = ["CD3D", "CD3E", "IL7R", "MS4A1", "CD79A", "LYZ", "CD14", "GAPDH"]
medians = {g: (50.0 if g == "GAPDH" else 2.0) for g in genes}
counts = np.array(
    [
        [90, 85, 70,  0,  0,   0,  0, 120],  # T cell
        [ 0,  0,  0, 95, 90,   0,  0, 110],  # B cell
        [ 0,  0,  0,  0,  0, 140, 80, 115],  # Monocyte
    ],
    dtype=np.float32,
)

tokenizer = GeneformerTokenizer.from_gene_list(genes, gene_medians=medians, max_length=32)
batch = tokenizer(counts, genes, padding=True)

# 2. Extract penultimate-layer cell embeddings
config = GeneformerConfig(vocab_size=tokenizer.vocab_size, hidden_size=64, num_hidden_layers=2, num_attention_heads=4, intermediate_size=128)
model = GeneformerModel(config)
cell_emb = ops.convert_to_numpy(
    model.embed_cells(batch, layer_index=-2, pooling="mean", normalize=True)
)
print("Cell embeddings shape:", cell_emb.shape)

# 3. In-silico gene knockout perturbation
cells = [tokenizer.encode_cell(counts[i], genes) for i in range(3)]
pert = model.in_silico_perturbation(cells, tokenizer=tokenizer, delete_genes=["CD3D", "CD3E"])
print("Cosine shifts [T, B, Mono]:", pert["cosine_shift"])
```

---

## Loading Pretrained Official Checkpoints

Loads directly from `ctheodoris/Geneformer` `model.safetensors` without requiring PyTorch:

```python
from keras_bio.singlecell.geneformer import (
    GeneformerForMaskedLM,
    GeneformerTokenizer,
)

# Official Geneformer V1 (10M params, 30M cells, Ensembl + HGNC symbols)
tokenizer = GeneformerTokenizer.from_pretrained("ctheodoris/Geneformer", model_version="V1")
model = GeneformerForMaskedLM.from_hf("ctheodoris/Geneformer", subfolder="Geneformer-V1-10M")

# Or V2 (104M / 316M params, 104M cells, 4096 context)
# tokenizer_v2 = GeneformerTokenizer.from_pretrained("ctheodoris/Geneformer", model_version="V2")
# model_v2 = GeneformerForMaskedLM.from_hf("ctheodoris/Geneformer", subfolder="Geneformer-V2-104M")
```

---

## Next steps

- Run this page as a notebook with the **Open in Colab** button at the top.
- See the [Single-Cell API Reference](../../api/singlecell.md) for all classes, presets, and perturbation methods.
