"""Model-level tests for ChemBERTa models (forward, APIs, training, serialization)."""

import os
import tempfile

import keras
from keras import ops
import numpy as np
import pytest

from keras_bio.molecules.chemberta import (
    ChemBERTaConfig,
    ChemBERTaForMaskedLM,
    ChemBERTaForMultiTaskRegression,
    ChemBERTaForSequenceClassification,
    ChemBERTaModel,
    ChemBERTaTokenizer,
)


@pytest.fixture
def tiny_config():
    return ChemBERTaConfig(
        vocab_size=600,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=64,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
        num_labels=2,
    )


def test_chemberta_model_forward_and_embed(tiny_config):
    model = ChemBERTaModel(tiny_config, add_pooling_layer=True)
    tok = ChemBERTaTokenizer()
    smiles = ["CCO", "CC(=O)Oc1ccccc1C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"]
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

    # Embed API with all pooling strategies
    for pooling in ("mean", "cls", "max"):
        emb = ops.convert_to_numpy(
            model.embed(smiles, tokenizer=tok, pooling=pooling, normalize=True)
        )
        assert emb.shape == (3, tiny_config.hidden_size)
        norms = np.linalg.norm(emb, axis=-1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-5)

    seq_emb = ops.convert_to_numpy(model.embed(smiles, tokenizer=tok, pooling="none"))
    assert seq_emb.shape == hidden.shape


def test_chemberta_masked_lm_apis(tiny_config):
    model = ChemBERTaForMaskedLM(tiny_config)
    tok = ChemBERTaTokenizer()
    batch = tok(["CC(=[MASK])O", "c1ccc([MASK])cc1"], padding=True, return_tensors="np")

    out = model(batch, training=False)
    logits = ops.convert_to_numpy(out["logits"])
    assert logits.shape == (*batch["input_ids"].shape, tiny_config.vocab_size)
    assert np.all(np.isfinite(logits))

    preds = model.predict_masked("CC(=[MASK])Oc1ccccc1", tokenizer=tok, top_k=3)
    assert len(preds) == 1
    assert len(preds[0]) == 3
    assert abs(sum(p for _, p in preds[0])) <= 1.0 + 1e-5

    pll = model.score_smiles("CCO", tokenizer=tok)
    assert isinstance(pll, float) and np.isfinite(pll) and pll <= 0.0


def test_chemberta_sequence_classification_and_mtr(tiny_config):
    tok = ChemBERTaTokenizer()
    smiles = ["CCO", "c1ccccc1", "CC(=O)Oc1ccccc1C(=O)O"]
    batch = tok(smiles, padding=True, return_tensors="np")

    clf = ChemBERTaForSequenceClassification(tiny_config)
    clf_out = clf(batch, training=False)
    logits = ops.convert_to_numpy(clf_out["logits"])
    assert logits.shape == (3, 2)
    assert np.all(np.isfinite(logits))

    mtr_cfg = ChemBERTaConfig.from_dict(
        {
            **tiny_config.to_dict(),
            "num_labels": 5,
            "norm_mean": [1.0, 2.0, 3.0, 4.0, 5.0],
            "norm_std": [0.5, 1.0, 1.5, 2.0, 2.5],
        }
    )
    mtr = ChemBERTaForMultiTaskRegression(mtr_cfg)
    props_norm = mtr.predict_properties(smiles, tokenizer=tok, denormalize=False)
    props_phys = mtr.predict_properties(smiles, tokenizer=tok, denormalize=True)
    assert props_norm.shape == (3, 5)
    np.testing.assert_allclose(
        props_phys,
        props_norm * np.array(mtr_cfg.norm_std) + np.array(mtr_cfg.norm_mean),
        atol=1e-5,
    )


def test_chemberta_keras_serialization_roundtrip(tiny_config):
    tok = ChemBERTaTokenizer()
    batch = tok(["CCO", "c1ccccc1"], padding=True, return_tensors="np")

    mtr_cfg = ChemBERTaConfig.from_dict(
        {
            **tiny_config.to_dict(),
            "num_labels": 4,
            "norm_mean": [10.0, 20.0, 30.0, 40.0],
            "norm_std": [1.0, 2.0, 3.0, 4.0],
        }
    )

    models_and_keys = [
        (ChemBERTaModel(tiny_config), "last_hidden_state"),
        (ChemBERTaForMaskedLM(tiny_config), "logits"),
        (ChemBERTaForSequenceClassification(tiny_config), "logits"),
        (ChemBERTaForMultiTaskRegression(mtr_cfg), "predictions"),
    ]

    with tempfile.TemporaryDirectory() as tmpdir:
        for i, (model, out_key) in enumerate(models_and_keys):
            ref = ops.convert_to_numpy(model(batch, training=False)[out_key])
            save_path = os.path.join(tmpdir, f"chemberta_{i}.keras")
            model.save(save_path)
            reloaded = keras.saving.load_model(save_path)
            got = ops.convert_to_numpy(reloaded(batch, training=False)[out_key])
            np.testing.assert_allclose(got, ref, atol=1e-5)
