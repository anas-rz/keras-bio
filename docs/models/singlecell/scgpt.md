# scGPT

**scGPT** is a generative single-cell foundation model pretrained on 33 million human cells (60,697 genes) using **joint gene-identity and continuous/binned expression embeddings** for cell representation learning, masked gene expression imputation, batch integration, perturbation prediction, and cell-type annotation.

!!! info "Paper & parity"
    **Paper:** Cui et al., "scGPT: toward building a foundation model for single-cell multi-omics using generative AI", *Nature Methods* 2024.  
    **Parity:** tested in CI against the official 51M-parameter `scGPT_human` checkpoint (`tdc/scGPT` / `bowang-lab/scGPT`) across TensorFlow, PyTorch, and JAX:
    - Hidden states (12 layers, 512d): within `1e-4` (measured `7.6e-6`)
    - Expression decoder predictions: within `1e-4` (measured `1.9e-5`)
    - Supports both `tdc/scGPT` (`in_proj_weight`) and original `bowang-lab/scGPT` (`Wqkv.weight`) checkpoint formats

## Overview

- **Binned Expression Tokenization (`ScGPTTokenizer`)**: Library-size normalizes (`1e4`), applies `log1p`, quantile-bins non-zero expression values into `n_bins=51` bins (`0..50`, `mask=-1`, `pad=-2`), and prepends `<cls>`.
- **Models**: `ScGPTModel` (with `.embed_cells(...)` and optional `ScGPTBatchEncoder`), `ScGPTForExpressionPrediction` (`ExprDecoder` + optional `zero_probs` + `MVCDecoder` + `.impute_masked_expression(...)`), and `ScGPTForCellClassification` (`ClsDecoder`).
- **Module**: `keras_bio.singlecell.scgpt`
- **Native Hub Pretrained**: `ScGPTForExpressionPrediction(pretrained=True)` (`anasrz/keras-bio-scgpt-human`)

## Architecture Diagram

```mermaid
flowchart LR
    CNT["scRNA-seq Counts"] --> BIN["log1p + Quantile Binning<br/>(51 Expression Bins + &lt;cls&gt;)"]
    BIN --> SUM["Gene ID Embedding +<br/>Continuous Value Encoder<br/>(+ Optional Batch Embedding)"]
    SUM --> TR["12× Transformer Encoder<br/>(512d · 60,697 Genes)"]
    TR --> EDEC["ExprDecoder + MVCDecoder<br/>(Masked Expression Imputation)"]
    TR --> CDEC["ClsDecoder<br/>(Cell-Type Classification)"]
```

---

## Quickstart

```python
import numpy as np
from keras import ops
from keras_bio.singlecell.scgpt import (
    ScGPTConfig,
    ScGPTForExpressionPrediction,
    ScGPTTokenizer,
)

genes = ["CD3D", "CD3E", "IL7R", "MS4A1", "CD79A", "LYZ", "CD14", "GAPDH"]
counts = np.array(
    [
        [90, 85, 70,  0,  0,   0,  0, 120],  # T cell
        [ 0,  0,  0, 95, 90,   0,  0, 110],  # B cell
        [ 0,  0,  0,  0,  0, 140, 80, 115],  # Monocyte
    ],
    dtype=np.float32,
)

# 1. Quantile-bin single-cell counts
tokenizer = ScGPTTokenizer.from_gene_list(genes, n_bins=51, max_length=32)
batch = tokenizer(counts, genes, include_zero_genes=False, append_cls=True)

# 2. Build scGPT (or load official 51M scGPT_human weights via .from_hf)
config = ScGPTConfig(
    vocab_size=tokenizer.vocab_size,
    hidden_size=64,
    intermediate_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    pad_token_id=tokenizer.pad_token_id,
    cls_token_id=tokenizer.cls_token_id,
    eoc_token_id=tokenizer.eoc_token_id,
)
model = ScGPTForExpressionPrediction(config)
cell_emb = ops.convert_to_numpy(model.scgpt.embed_cells(batch, normalize=True))
print("Cell embeddings shape:", cell_emb.shape)
```

---

## Loading Pretrained 51M `scGPT_human` Weights

Loads directly from Hugging Face `model.safetensors` without requiring PyTorch:

```python
from keras import ops
from keras_bio.singlecell.scgpt import (
    ScGPTForExpressionPrediction,
    ScGPTTokenizer,
)

tokenizer = ScGPTTokenizer.from_pretrained("kaichenxu/cape_scgpt")
model = ScGPTForExpressionPrediction.from_hf("tdc/scGPT")

# Extract L2-normalized CLS cell embeddings and per-gene expression predictions
out = model(batch, training=False)
cell_emb = ops.convert_to_numpy(model.scgpt.embed_cells(batch, normalize=True))
```

---

## Next steps

- Run this page as a notebook with the **Open in Colab** button at the top.
- Compare rank-value encoding in [Geneformer](geneformer.md) vs binned expression encoding in scGPT.
- See the [Single-Cell API Reference](../../api/singlecell.md) for all classes and decoders.
