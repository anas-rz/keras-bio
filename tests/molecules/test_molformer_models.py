"""Model-level tests for MolFormer models (forward, APIs, serialization)."""

import os
import tempfile

import keras
from keras import ops
import numpy as np
import pytest

from keras_bio.molecules.molformer import (
    MolFormerConfig,
    MolFormerForMaskedLM,
    MolFormerForSequenceClassification,
    MolFormerModel,
    MolFormerTokenizer,
)


@pytest.fixture
def tiny_config():
    return MolFormerConfig(
        vocab_size=2362,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=32,
        max_position_embeddings=64,
        num_random_features=8,
        deterministic_eval=True,
        hidden_dropout_prob=0.0,
        embedding_dropout_prob=0.0,
        num_labels=2,
    )


def test_molformer_model_forward_and_embed(tiny_config):
    model = MolFormerModel(tiny_config, add_pooling_layer=True)
    tok = MolFormerTokenizer()
    smiles = ["CCO", "CC(=O)Oc1ccccc1C(=O)O", "O=C(O)Cc1ccccc1Nc1c(Cl)cccc1Cl"]
    batch = tok(smiles, padding=True, return_tensors="np")

    out = model(
        batch,
        training=False,
        output_hidden_states=True,
        output_attentions=True,
    )
    hidden = ops.convert_to_numpy(out["last_hidden_state"])
    pooler = ops.convert_to_numpy(out["pooler_output"])
    assert hidden.shape[:2] == batch["input_ids"].shape
    assert hidden.shape[2] == tiny_config.hidden_size
    assert pooler.shape == (3, tiny_config.hidden_size)
    assert len(out["hidden_states"]) == tiny_config.num_hidden_layers + 1
    assert len(out["attentions"]) == tiny_config.num_hidden_layers

    for pooling in ("mean", "cls", "max"):
        emb = ops.convert_to_numpy(
            model.embed(smiles, tokenizer=tok, pooling=pooling, normalize=True)
        )
        assert emb.shape == (3, tiny_config.hidden_size)
        np.testing.assert_allclose(np.linalg.norm(emb, axis=-1), 1.0, atol=1e-5)

    seq_emb = ops.convert_to_numpy(model.embed(smiles, tokenizer=tok, pooling="none"))
    assert seq_emb.shape == hidden.shape


def test_molformer_masked_lm_and_classification_apis(tiny_config):
    tok = MolFormerTokenizer()
    smiles = ["CCO", "CC(=O)Oc1ccccc1C(=O)O"]
    batch = tok(smiles, padding=True, return_tensors="np")

    mlm = MolFormerForMaskedLM(tiny_config)
    logits = ops.convert_to_numpy(mlm(batch, training=False)["logits"])
    assert logits.shape == (*batch["input_ids"].shape, tiny_config.vocab_size)
    assert np.all(np.isfinite(logits))

    preds = mlm.predict_masked("CC(=<mask>)Oc1ccccc1", tokenizer=tok, top_k=3)
    assert len(preds) == 1
    assert len(preds[0]) == 3

    pll = mlm.score_smiles("CCO", tokenizer=tok)
    assert isinstance(pll, float) and np.isfinite(pll) and pll <= 0.0

    clf = MolFormerForSequenceClassification(tiny_config)
    clf_out = clf(batch, training=False)
    clf_logits = ops.convert_to_numpy(clf_out["logits"])
    assert clf_logits.shape == (2, 2)
    assert np.all(np.isfinite(clf_logits))


def test_molformer_keras_serialization_roundtrip(tiny_config):
    tok = MolFormerTokenizer()
    batch = tok(["CCO", "c1ccccc1"], padding=True, return_tensors="np")

    models_and_keys = [
        (MolFormerModel(tiny_config), "pooler_output"),
        (MolFormerForMaskedLM(tiny_config), "logits"),
        (MolFormerForSequenceClassification(tiny_config), "logits"),
    ]

    with tempfile.TemporaryDirectory() as tmpdir:
        for i, (model, out_key) in enumerate(models_and_keys):
            ref = ops.convert_to_numpy(model(batch, training=False)[out_key])
            save_path = os.path.join(tmpdir, f"molformer_{i}.keras")
            model.save(save_path)
            reloaded = keras.saving.load_model(save_path)
            got = ops.convert_to_numpy(reloaded(batch, training=False)[out_key])
            np.testing.assert_allclose(got, ref, atol=1e-5)
