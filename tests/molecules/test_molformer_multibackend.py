"""Multi-backend execution, training, and real-molecule clustering tests for MolFormer."""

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
        hidden_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=48,
        max_position_embeddings=64,
        num_random_features=8,
        deterministic_eval=True,
        hidden_dropout_prob=0.0,
        embedding_dropout_prob=0.0,
        num_labels=2,
    )


def test_multibackend_molformer_models(tiny_config):
    tok = MolFormerTokenizer()
    smiles = [
        "CCO",
        "c1ccccc1",
        "CC(=O)Oc1ccccc1C(=O)O",
        "O=C(O)Cc1ccccc1Nc1c(Cl)cccc1Cl",
    ]
    batch = tok(smiles, padding=True, return_tensors="np")

    backbone = MolFormerModel(tiny_config)
    out = backbone(batch, training=False)
    h = ops.convert_to_numpy(out["last_hidden_state"])
    p = ops.convert_to_numpy(out["pooler_output"])
    assert h.shape == (*batch["input_ids"].shape, tiny_config.hidden_size)
    assert p.shape == (4, tiny_config.hidden_size)
    assert np.all(np.isfinite(h)) and np.all(np.isfinite(p))

    mlm = MolFormerForMaskedLM(tiny_config)
    logits = ops.convert_to_numpy(mlm(batch, training=False)["logits"])
    assert logits.shape == (*batch["input_ids"].shape, tiny_config.vocab_size)
    assert np.all(np.isfinite(logits))

    clf = MolFormerForSequenceClassification(tiny_config)
    clf_logits = ops.convert_to_numpy(clf(batch, training=False)["logits"])
    assert clf_logits.shape == (4, 2)
    assert np.all(np.isfinite(clf_logits))


def test_multibackend_molformer_fit_step(tiny_config):
    """Verify end-to-end gradient flow via Keras `compile` + `fit` on current backend."""
    tok = MolFormerTokenizer()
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
    clf = MolFormerForSequenceClassification(tiny_config)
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


def test_pretrained_molformer_scaffold_similarity_clustering():
    """Real-world sanity check: aromatic scaffolds cluster closer than alkanes."""
    model = MolFormerModel.from_hf("ibm/MoLFormer-XL-both-10pct", deterministic_eval=True)
    smiles = [
        "c1ccccc1",       # benzene (aromatic)
        "Cc1ccccc1",      # toluene (aromatic)
        "CCCCCCCCCC",     # decane (aliphatic)
    ]
    emb = ops.convert_to_numpy(model.embed(smiles, pooling="mean", normalize=True))
    sim_aromatic = float(np.dot(emb[0], emb[1]))
    sim_cross = float(np.dot(emb[0], emb[2]))
    assert sim_aromatic > sim_cross + 0.2
