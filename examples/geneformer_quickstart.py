"""Quickstart example for Geneformer single-cell transcriptomics models in Keras 3.

Works across TensorFlow, PyTorch, and JAX (`KERAS_BACKEND=tensorflow|torch|jax`):
1. Median-normalized rank-value encoding of single-cell RNA-seq counts
2. Cell-state embedding extraction (penultimate layer `-2` masked mean pooling)
3. In-silico gene knockout & overexpression perturbation analysis
4. Masked gene prediction, cell-type classification, and per-gene classification

To load official pretrained checkpoints from `ctheodoris/Geneformer`:
    tok = GeneformerTokenizer.from_pretrained("ctheodoris/Geneformer", model_version="V1")
    model = GeneformerForMaskedLM.from_hf("ctheodoris/Geneformer", subfolder="Geneformer-V1-10M")
"""

import keras
from keras import ops
import numpy as np

from keras_bio.singlecell.geneformer import (
    GeneformerConfig,
    GeneformerForMaskedLM,
    GeneformerForSequenceClassification,
    GeneformerForTokenClassification,
    GeneformerModel,
    GeneformerTokenizer,
)


def main():
    print(f"Running Keras with backend: {keras.backend.backend()}")

    genes = [
        "CD3D", "CD3E", "IL7R", "TRAC",
        "MS4A1", "CD79A", "HLA-DRA",
        "LYZ", "S100A8", "CD14",
        "GAPDH", "ACTB",
    ]
    medians = {g: (50.0 if g in ("GAPDH", "ACTB") else 2.0) for g in genes}
    counts = np.array(
        [
            [90, 85, 70, 80,  0,  0,  5,   0,   0,  0, 120, 110],  # T cell
            [ 0,  0,  2,  0, 95, 90, 85,   0,   0,  0, 110, 100],  # B cell
            [ 0,  0,  0,  0,  0,  0, 35, 140, 120, 80, 115, 105],  # Monocyte
        ],
        dtype=np.float32,
    )

    print("\n--- 1. Rank-Value Single-Cell Tokenization ---")
    tokenizer = GeneformerTokenizer.from_gene_list(genes, gene_medians=medians, max_length=32)
    batch = tokenizer(counts, genes, padding=True)
    print("Input IDs shape:", batch["input_ids"].shape)
    print("T-cell top ranked genes:", tokenizer.decode(batch["input_ids"][0])[:4])
    print("Monocyte top ranked genes:", tokenizer.decode(batch["input_ids"][2])[:4])

    config = GeneformerConfig(
        vocab_size=tokenizer.vocab_size,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=128,
        max_position_embeddings=32,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
        num_labels=3,
    )

    print("\n--- 2. Cell Embeddings & In-Silico Gene Knockout ---")
    encoder = GeneformerModel(config)
    cell_emb = ops.convert_to_numpy(
        encoder.embed_cells(batch, layer_index=-2, pooling="mean", normalize=True)
    )
    print("Normalized cell embeddings shape:", cell_emb.shape)

    cell_lists = [tokenizer.encode_cell(counts[i], genes) for i in range(3)]
    pert = encoder.in_silico_perturbation(
        cell_lists,
        tokenizer=tokenizer,
        delete_genes=["CD3D", "CD3E"],
        target_state_embedding=cell_emb[1],
    )
    print("Cosine shifts after CD3D/CD3E KO [T, B, Mono]:", np.round(pert["cosine_shift"], 5))

    print("\n--- 3. Masked Gene Modeling & Downstream Classifiers ---")
    mlm = GeneformerForMaskedLM(config)
    masked = list(cell_lists[0])
    masked[0] = tokenizer.mask_token_id
    print("Top-3 masked gene predictions:", mlm.predict_masked_genes(masked, tokenizer, top_k=3)[0])

    cell_clf = GeneformerForSequenceClassification(config)
    print("Cell-type classifier logits shape:", tuple(cell_clf(batch, training=False)["logits"].shape))

    gene_clf = GeneformerForTokenClassification(config)
    print("Per-gene classifier logits shape:", tuple(gene_clf(batch, training=False)["logits"].shape))
    print("\nGeneformer quickstart completed successfully!")


if __name__ == "__main__":
    main()
