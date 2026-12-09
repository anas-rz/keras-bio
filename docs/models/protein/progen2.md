# ProGen2

**ProGen2** is an autoregressive causal protein language model (GPT-J–style parallel Transformer with partial Rotary Position Embeddings) for *de novo* sequence generation and evolutionary likelihood scoring.

## Overview

- **Architecture**: Parallel attention + MLP Transformer blocks, partial RoPE (`rotary_dim`), `gelu_new` activation, and 32-token character vocabulary with N-to-C (`1`) and C-to-N (`2`) terminus markers.
- **Presets**: `progen2_small` (151M), `progen2_medium` (764M), `progen2_base`, `progen2_large` (2.7B), `progen2_xlarge` (6.4B), `progen2_tiny`.
- **Module**: `keras_bio.protein.progen2`
- **Native Hub Pretrained**: `ProGen2ForCausalLM(pretrained=True)` (`anasrz/keras-bio-progen2-small`, `progen2_medium`)

## Architecture Diagram

```mermaid
flowchart LR
    P["N-Term Prompt<br/>'1MKT...'"] --> TOK["ProGen2Tokenizer<br/>32-Token AA Vocab"]
    TOK --> BLK["N× Parallel GPT-J Blocks<br/>LayerNorm → [Causal Attn (Partial RoPE) + MLP]"]
    BLK --> HEAD["Final LayerNorm → LM Head"]
    HEAD --> OUT["Autoregressive Next-AA Sampling<br/>(Top-p / Temp) &amp; Perplexity Scoring"]
```

---

## Quickstart

```python
from keras_bio.protein.progen2 import (
    ProGen2ForCausalLM,
    ProGen2Tokenizer,
    load_progen2_from_hf,
)

# Load official pretrained ProGen2-small weights directly from Hugging Face Hub
model = load_progen2_from_hf(ProGen2ForCausalLM, "hugohrban/progen2-small")
tokenizer = ProGen2Tokenizer()

# Score evolutionary likelihood / perplexity of a protein sequence
scores = model.score_sequence("MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG")
print(f"Perplexity: {scores['perplexity']:.2f}")

# Autoregressively generate novel sequences from an N-terminal prompt
generated = model.generate(
    prompt="1MKT",
    max_new_tokens=50,
    num_return_sequences=4,
    temperature=0.8,
    top_p=0.95,
)
print(generated["sequences"])
```
