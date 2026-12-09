"""Multi-backend execution, training, and real-molecule embedding tests for ChemBERTa."""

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
        hidden_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=96,
        max_position_embeddings=64,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
        num_labels=2,
    )


def test_multibackend_chemberta_models(tiny_config):
    tok = ChemBERTaTokenizer()
    smiles = [
        "CCO",
        "c1ccccc1",
        "CC(=O)Oc1ccccc1C(=O)O",
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    ]
    batch = tok(smiles, padding=True, return_tensors="np")

    backbone = ChemBERTaModel(tiny_config)
    h = ops.convert_to_numpy(backbone(batch, training=False)["last_hidden_state"])
    assert h.shape == (*batch["input_ids"].shape, tiny_config.hidden_size)
    assert np.all(np.isfinite(h))

    mlm = ChemBERTaForMaskedLM(tiny_config)
    logits = ops.convert_to_numpy(mlm(batch, training=False)["logits"])
    assert logits.shape == (*batch["input_ids"].shape, tiny_config.vocab_size)
    assert np.all(np.isfinite(logits))

    clf = ChemBERTaForSequenceClassification(tiny_config)
    clf_logits = ops.convert_to_numpy(clf(batch, training=False)["logits"])
    assert clf_logits.shape == (4, 2)
    assert np.all(np.isfinite(clf_logits))

    mtr_cfg = ChemBERTaConfig.from_dict({**tiny_config.to_dict(), "num_labels": 8})
    mtr = ChemBERTaForMultiTaskRegression(mtr_cfg)
    preds = ops.convert_to_numpy(mtr(batch, training=False, denormalize=True)["predictions"])
    assert preds.shape == (4, 8)
    assert np.all(np.isfinite(preds))


def test_multibackend_chemberta_fit_step(tiny_config):
    """Verify end-to-end gradient flow via Keras `compile` + `fit` on current backend."""
    tok = ChemBERTaTokenizer()
    smiles = [
        "CCO",
        "CCCO",
        "CCCCO",
        "c1ccccc1",
        "Cc1ccccc1",
        "CC(=O)Oc1ccccc1C(=O)O",
    ]
    y = np.array([0, 0, 0, 1, 1, 1], dtype=np.int32)
    batch = tok(smiles, padding=True, return_tensors="np")

    inputs = {
        "input_ids": keras.Input(shape=(None,), dtype="int32", name="input_ids"),
        "attention_mask": keras.Input(shape=(None,), dtype="int32", name="attention_mask"),
    }
    clf = ChemBERTaForSequenceClassification(tiny_config)
    logits = clf(inputs)["logits"]
    train_model = keras.Model(inputs=inputs, outputs=logits)
    train_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    )
    history = train_model.fit(batch, y, batch_size=3, epochs=2, verbose=0)
    losses = history.history["loss"]
    assert len(losses) == 2
    assert all(np.isfinite(loss) for loss in losses)


def test_pretrained_chemberta_molecular_similarity_clustering():
    """Real-world sanity check: aromatic scaffolds cluster closer to each other than alkanes."""
    model = ChemBERTaModel.from_hf("DeepChem/ChemBERTa-77M-MLM")
    tok = ChemBERTaTokenizer(mode="hf_compat")
    smiles = [
        "c1ccccc1",       # benzene (aromatic)
        "Cc1ccccc1",      # toluene (aromatic)
        "CCCCCCCCCC",     # decane (aliphatic)
    ]
    emb = ops.convert_to_numpy(
        model.embed(smiles, tokenizer=tok, pooling="mean", normalize=True)
    )
    sim_aromatic = float(np.dot(emb[0], emb[1]))
    sim_cross = float(np.dot(emb[0], emb[2]))
    assert sim_aromatic > sim_cross
