"""Model-level, training, perturbation, and serialization tests for Geneformer."""

import os
import tempfile

import keras
from keras import ops
import numpy as np
import pytest

from keras_bio.singlecell.geneformer import (
    GeneformerConfig,
    GeneformerForMaskedLM,
    GeneformerForSequenceClassification,
    GeneformerForTokenClassification,
    GeneformerModel,
    GeneformerTokenizer,
)


@pytest.fixture
def tiny_setup():
    genes = [f"GENE_{i}" for i in range(20)]
    tok = GeneformerTokenizer.from_gene_list(genes, max_length=32)
    cfg = GeneformerConfig(
        vocab_size=tok.vocab_size,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=32,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
        num_labels=3,
    )
    rng = np.random.default_rng(0)
    counts = rng.poisson(lam=5.0, size=(4, 20)).astype(np.float32)
    return cfg, tok, genes, counts


def test_geneformer_models_embed_and_in_silico_perturbation(tiny_setup):
    cfg, tok, genes, counts = tiny_setup
    batch = tok(counts, genes, padding=True)

    backbone = GeneformerModel(cfg, add_pooling_layer=True)
    out = backbone(
        batch, training=False, output_hidden_states=True, output_attentions=True
    )
    assert ops.convert_to_numpy(out["last_hidden_state"]).shape == (
        *batch["input_ids"].shape,
        cfg.hidden_size,
    )
    assert ops.convert_to_numpy(out["pooler_output"]).shape == (4, cfg.hidden_size)
    assert len(out["hidden_states"]) == cfg.num_hidden_layers + 1
    assert len(out["attentions"]) == cfg.num_hidden_layers

    emb_penult = ops.convert_to_numpy(
        backbone.embed_cells(batch, layer_index=-2, pooling="mean", normalize=True)
    )
    assert emb_penult.shape == (4, cfg.hidden_size)
    np.testing.assert_allclose(np.linalg.norm(emb_penult, axis=-1), 1.0, atol=1e-5)

    # In-silico knockout + target state shift
    cell_lists = [tok.encode_cell(counts[i], genes) for i in range(4)]
    pert = backbone.in_silico_perturbation(
        cell_lists,
        tokenizer=tok,
        delete_genes=["GENE_0", "GENE_1"],
        overexpress_genes=["GENE_19"],
        target_state_embedding=emb_penult[0],
    )
    assert pert["cosine_shift"].shape == (4,)
    assert pert["shift_toward_target"].shape == (4,)
    assert np.all(np.isfinite(pert["cosine_shift"]))

    # MLM masked gene prediction
    mlm = GeneformerForMaskedLM(cfg)
    masked_cell = list(cell_lists[0])
    masked_cell[1] = tok.mask_token_id
    preds = mlm.predict_masked_genes(masked_cell, tokenizer=tok, top_k=3)
    assert len(preds) == 1 and len(preds[0]) == 3

    # Cell classification & per-gene token classification
    seq_clf = GeneformerForSequenceClassification(cfg)
    assert ops.convert_to_numpy(seq_clf(batch, training=False)["logits"]).shape == (4, 3)

    tok_clf = GeneformerForTokenClassification(cfg)
    assert ops.convert_to_numpy(tok_clf(batch, training=False)["logits"]).shape == (
        *batch["input_ids"].shape,
        3,
    )


def test_geneformer_fit_and_keras_serialization_roundtrip(tiny_setup):
    cfg, tok, genes, counts = tiny_setup
    batch = tok(counts, genes, padding=True)

    # End-to-end compile + fit gradient check
    inputs = {
        "input_ids": keras.Input(shape=(None,), dtype="int32", name="input_ids"),
        "attention_mask": keras.Input(shape=(None,), dtype="int32", name="attention_mask"),
    }
    clf = GeneformerForSequenceClassification(cfg)
    logits = clf(inputs)["logits"]
    train_model = keras.Model(inputs=inputs, outputs=logits)
    train_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    )
    y = np.array([0, 1, 2, 0], dtype=np.int32)
    hist = train_model.fit(batch, y, batch_size=2, epochs=2, verbose=0)
    assert all(np.isfinite(loss) for loss in hist.history["loss"])

    # Full .keras save/load roundtrip for all 4 model variants
    models_and_keys = [
        (GeneformerModel(cfg, add_pooling_layer=True), "pooler_output"),
        (GeneformerForMaskedLM(cfg), "logits"),
        (clf, "logits"),
        (GeneformerForTokenClassification(cfg), "logits"),
    ]
    with tempfile.TemporaryDirectory() as tmpdir:
        for i, (model, key) in enumerate(models_and_keys):
            ref = ops.convert_to_numpy(model(batch, training=False)[key])
            path = os.path.join(tmpdir, f"geneformer_{i}.keras")
            model.save(path)
            reloaded = keras.saving.load_model(path)
            got = ops.convert_to_numpy(reloaded(batch, training=False)[key])
            np.testing.assert_allclose(got, ref, atol=1e-5)
