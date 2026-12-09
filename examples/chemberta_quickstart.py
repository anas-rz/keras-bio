"""Quickstart example for ChemBERTa molecular language models in Keras 3.

Works across TensorFlow, PyTorch, and JAX (`KERAS_BACKEND=tensorflow|torch|jax`):
1. Zero-dependency SMILES tokenization
2. Molecular embedding extraction & scaffold cosine similarity
3. Masked SMILES language modeling (`predict_masked` + `score_smiles`)
4. Molecular property sequence classification (ADMET / MoleculeNet style)
5. Multi-task physicochemical property regression (ChemBERTa-2 MTR style)

To load official pretrained Hugging Face weights instead of the lightweight demo
configuration, call:
    model = ChemBERTaForMaskedLM.from_hf("DeepChem/ChemBERTa-77M-MLM")
    mtr = ChemBERTaForMultiTaskRegression.from_hf("DeepChem/ChemBERTa-77M-MTR")
    zinc = ChemBERTaForMaskedLM.from_hf("seyonec/ChemBERTa-zinc-base-v1")
"""

import keras
from keras import ops
import numpy as np

from keras_bio.molecules.chemberta import (
    ChemBERTaConfig,
    ChemBERTaForMaskedLM,
    ChemBERTaForMultiTaskRegression,
    ChemBERTaForSequenceClassification,
    ChemBERTaModel,
    ChemBERTaTokenizer,
)


def main():
    print(f"Running Keras with backend: {keras.backend.backend()}")

    smiles_list = [
        "CCO",                           # Ethanol
        "c1ccccc1",                      # Benzene
        "CC(=O)Oc1ccccc1C(=O)O",         # Aspirin
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",  # Caffeine
    ]

    print("\n--- 1. SMILES Tokenization ---")
    tokenizer = ChemBERTaTokenizer(mode="smiles")
    batch = tokenizer(smiles_list, padding=True, return_tensors="np")
    print("Input IDs shape:", batch["input_ids"].shape)
    print("Attention mask shape:", batch["attention_mask"].shape)
    print("Decoded aspirin:", tokenizer.decode(batch["input_ids"][2]))

    config = ChemBERTaConfig(
        vocab_size=600,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=128,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
        num_labels=2,
    )

    print("\n--- 2. Molecular Embedding Extraction ---")
    encoder = ChemBERTaModel(config)
    embeddings = ops.convert_to_numpy(
        encoder.embed(smiles_list, tokenizer=tokenizer, pooling="mean", normalize=True)
    )
    print("Normalized embeddings shape:", embeddings.shape)
    sim_matrix = embeddings @ embeddings.T
    print("Cosine similarity (Benzene vs Aspirin):", round(float(sim_matrix[1, 2]), 4))

    print("\n--- 3. Masked SMILES Language Modeling ---")
    mlm = ChemBERTaForMaskedLM(config)
    top_tokens = mlm.predict_masked("CC(=[MASK])Oc1ccccc1C(=O)O", tokenizer=tokenizer, top_k=3)
    print("Top-3 masked predictions:", top_tokens[0])
    pll = mlm.score_smiles("CC(=O)Oc1ccccc1C(=O)O", tokenizer=tokenizer)
    print("Aspirin pseudo-log-likelihood:", round(pll, 4))

    print("\n--- 4. Molecular Property Classification ---")
    classifier = ChemBERTaForSequenceClassification(config)
    logits = classifier(batch, training=False)["logits"]
    probs = ops.convert_to_numpy(ops.softmax(logits, axis=-1))
    print("Classification logits shape:", tuple(logits.shape))
    print("Predicted probabilities for Aspirin:", np.round(probs[2], 4))

    print("\n--- 5. Multi-Task Property Regression (MTR) ---")
    mtr_config = ChemBERTaConfig.from_dict(
        {
            **config.to_dict(),
            "num_labels": 5,
            "norm_mean": [180.0, 1.2, 63.0, 2.0, 0.7],
            "norm_std": [50.0, 1.0, 25.0, 1.0, 0.2],
        }
    )
    mtr = ChemBERTaForMultiTaskRegression(mtr_config)
    props = mtr.predict_properties(smiles_list, tokenizer=tokenizer, denormalize=True)
    print("Multi-task regression predictions shape:", props.shape)
    print("Sample predicted properties (Aspirin):", np.round(props[2], 2))
    print("\nChemBERTa quickstart completed successfully!")


if __name__ == "__main__":
    main()
