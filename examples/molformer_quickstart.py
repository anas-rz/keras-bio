"""Quickstart example for IBM MoLFormer molecular language models in Keras 3.

Works across TensorFlow, PyTorch, and JAX (`KERAS_BACKEND=tensorflow|torch|jax`):
1. Zero-dependency 2,362-token SMILES regex tokenization
2. RoPE + O(N) linear-attention molecular embedding extraction & similarity
3. Masked SMILES language modeling (`predict_masked` + `score_smiles`)
4. Molecular property sequence classification (2-layer residual MLP head)

To load the official IBM MoLFormer-XL pretrained checkpoint (trained on 1.1B
PubChem + ZINC molecules), call:
    model = MolFormerModel.from_hf("ibm/MoLFormer-XL-both-10pct")
    mlm = MolFormerForMaskedLM.from_hf("ibm/MoLFormer-XL-both-10pct")
"""

import keras
from keras import ops
import numpy as np

from keras_bio.molecules.molformer import (
    MolFormerConfig,
    MolFormerForMaskedLM,
    MolFormerForSequenceClassification,
    MolFormerModel,
    MolFormerTokenizer,
)


def main():
    print(f"Running Keras with backend: {keras.backend.backend()}")

    smiles_list = [
        "CCO",                           # Ethanol
        "c1ccccc1",                      # Benzene
        "CC(=O)Oc1ccccc1C(=O)O",         # Aspirin
        "O=C(O)Cc1ccccc1Nc1c(Cl)cccc1Cl",  # Diclofenac
    ]

    print("\n--- 1. SMILES Regex Tokenization ---")
    tokenizer = MolFormerTokenizer()
    batch = tokenizer(smiles_list, padding=True, return_tensors="np")
    print("Vocab size:", tokenizer.vocab_size)
    print("Input IDs shape:", batch["input_ids"].shape)
    print("Decoded Diclofenac:", tokenizer.decode(batch["input_ids"][3]))

    config = MolFormerConfig(
        vocab_size=2362,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        num_random_features=8,
        deterministic_eval=True,
        hidden_dropout_prob=0.0,
        embedding_dropout_prob=0.0,
        num_labels=2,
    )

    print("\n--- 2. RoPE + O(N) Linear-Attention Embeddings ---")
    encoder = MolFormerModel(config)
    embeddings = ops.convert_to_numpy(
        encoder.embed(smiles_list, tokenizer=tokenizer, pooling="mean", normalize=True)
    )
    print("Normalized embeddings shape:", embeddings.shape)
    sim_matrix = embeddings @ embeddings.T
    print("Cosine similarity (Benzene vs Aspirin):", round(float(sim_matrix[1, 2]), 4))

    print("\n--- 3. Masked SMILES Language Modeling ---")
    mlm = MolFormerForMaskedLM(config)
    top_tokens = mlm.predict_masked(
        "CC(=<mask>)Oc1ccccc1C(=O)O", tokenizer=tokenizer, top_k=3
    )
    print("Top-3 masked predictions:", top_tokens[0])
    pll = mlm.score_smiles("CC(=O)Oc1ccccc1C(=O)O", tokenizer=tokenizer)
    print("Aspirin pseudo-log-likelihood:", round(pll, 4))

    print("\n--- 4. Molecular Property Classification (Residual MLP Head) ---")
    classifier = MolFormerForSequenceClassification(config)
    logits = classifier(batch, training=False)["logits"]
    probs = ops.convert_to_numpy(ops.softmax(logits, axis=-1))
    print("Classification logits shape:", tuple(logits.shape))
    print("Predicted probabilities for Aspirin:", np.round(probs[2], 4))
    print("\nMolFormer quickstart completed successfully!")


if __name__ == "__main__":
    main()
