"""Quickstart example for scGPT single-cell foundation models in Keras 3.

Works across TensorFlow, PyTorch, and JAX (`KERAS_BACKEND=tensorflow|torch|jax`):
1. Quantile-binned single-cell expression tokenization (`ScGPTTokenizer`)
2. Cell embedding extraction (`ScGPTModel.embed_cells`)
3. Masked gene expression imputation (`ScGPTForExpressionPrediction`)
4. Cell-type classification (`ScGPTForCellClassification`)

To load the official 51M-parameter whole-human scGPT checkpoint:
    tokenizer = ScGPTTokenizer.from_pretrained("kaichenxu/cape_scgpt")
    model = ScGPTForExpressionPrediction.from_hf("tdc/scGPT")
"""

import keras
from keras import ops
import numpy as np

from keras_bio.singlecell.scgpt import (
    ScGPTConfig,
    ScGPTForCellClassification,
    ScGPTForExpressionPrediction,
    ScGPTModel,
    ScGPTTokenizer,
)


def main():
    print(f"Running Keras with backend: {keras.backend.backend()}")

    genes = [
        "CD3D", "CD3E", "IL7R", "TRAC",
        "MS4A1", "CD79A", "HLA-DRA",
        "LYZ", "S100A8", "CD14",
        "GAPDH", "ACTB",
    ]
    counts = np.array(
        [
            [90, 85, 70, 80,  0,  0,  5,   0,   0,  0, 120, 110],  # T cell
            [ 0,  0,  2,  0, 95, 90, 85,   0,   0,  0, 110, 100],  # B cell
            [ 0,  0,  0,  0,  0,  0, 35, 140, 120, 80, 115, 105],  # Monocyte
        ],
        dtype=np.float32,
    )

    print("\n--- 1. Quantile-Binned Expression Tokenization ---")
    tokenizer = ScGPTTokenizer.from_gene_list(genes, n_bins=51, max_length=32)
    batch = tokenizer(counts, genes, include_zero_genes=False, append_cls=True)
    print("Gene IDs shape:", batch["gene_ids"].shape)
    print("Binned values (T cell):", np.round(batch["values"][0], 1))

    config = ScGPTConfig(
        vocab_size=tokenizer.vocab_size,
        hidden_size=64,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        dropout=0.0,
        n_input_bins=51,
        explicit_zero_prob=True,
        use_mvc_decoder=True,
        num_labels=3,
        pad_token_id=tokenizer.pad_token_id,
        cls_token_id=tokenizer.cls_token_id,
        eoc_token_id=tokenizer.eoc_token_id,
    )

    print("\n--- 2. Cell Embeddings ---")
    encoder = ScGPTModel(config)
    cell_emb = ops.convert_to_numpy(encoder.embed_cells(batch, normalize=True))
    print("L2-normalized cell embeddings shape:", cell_emb.shape)

    print("\n--- 3. Masked Gene Expression Imputation ---")
    expr_model = ScGPTForExpressionPrediction(config)
    imputed = expr_model.impute_masked_expression(
        counts, genes, mask_genes=["CD3D", "LYZ"], tokenizer=tokenizer
    )
    print("Imputed CD3D across [T, B, Mono]:", np.round(imputed["CD3D"], 3))
    print("Imputed LYZ across [T, B, Mono]:", np.round(imputed["LYZ"], 3))

    print("\n--- 4. Cell-Type Classification ---")
    clf = ScGPTForCellClassification(config)
    logits = clf(batch, training=False)["logits"]
    probs = ops.convert_to_numpy(ops.softmax(logits, axis=-1))
    print("Classification logits shape:", tuple(logits.shape))
    print("Predicted probabilities for T cell:", np.round(probs[0], 4))
    print("\nscGPT quickstart completed successfully!")


if __name__ == "__main__":
    main()
