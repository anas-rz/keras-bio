"""Model-level, training, imputation, and serialization tests for scGPT."""

import os
import tempfile

import keras
from keras import ops
import numpy as np
import pytest

from keras_bio.singlecell.scgpt import (
    ScGPTConfig,
    ScGPTForCellClassification,
    ScGPTForExpressionPrediction,
    ScGPTModel,
    ScGPTTokenizer,
)


@pytest.fixture
def tiny_setup():
    genes = [f"G{i}" for i in range(16)]
    tok = ScGPTTokenizer.from_gene_list(genes, n_bins=11, max_length=24)
    cfg = ScGPTConfig(
        vocab_size=tok.vocab_size,
        hidden_size=32,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        dropout=0.0,
        n_input_bins=11,
        explicit_zero_prob=True,
        use_mvc_decoder=True,
        num_labels=3,
        pad_token_id=tok.pad_token_id,
        cls_token_id=tok.cls_token_id,
        eoc_token_id=tok.eoc_token_id,
    )
    rng = np.random.default_rng(1)
    counts = rng.poisson(lam=4.0, size=(4, 16)).astype(np.float32)
    return cfg, tok, genes, counts


def test_scgpt_models_embed_and_imputation(tiny_setup):
    cfg, tok, genes, counts = tiny_setup
    batch = tok(counts, genes, include_zero_genes=False, append_cls=True)

    backbone = ScGPTModel(cfg)
    out = backbone(
        batch, training=False, output_hidden_states=True, output_attentions=True
    )
    assert ops.convert_to_numpy(out["last_hidden_state"]).shape == (
        *batch["gene_ids"].shape,
        cfg.hidden_size,
    )
    assert ops.convert_to_numpy(out["cell_emb"]).shape == (4, cfg.hidden_size)
    assert len(out["hidden_states"]) == cfg.num_hidden_layers + 1
    assert len(out["attentions"]) == cfg.num_hidden_layers

    emb = ops.convert_to_numpy(backbone.embed_cells(batch, normalize=True))
    np.testing.assert_allclose(np.linalg.norm(emb, axis=-1), 1.0, atol=1e-5)

    # Masked expression prediction + MVC + zero_probs
    expr_model = ScGPTForExpressionPrediction(cfg)
    expr_out = expr_model(batch, training=False)
    assert ops.convert_to_numpy(expr_out["expr_pred"]).shape == batch["gene_ids"].shape
    assert ops.convert_to_numpy(expr_out["zero_probs"]).shape == batch["gene_ids"].shape
    assert ops.convert_to_numpy(expr_out["mvc_pred"]).shape == batch["gene_ids"].shape

    imputed = expr_model.impute_masked_expression(
        counts, genes, mask_genes=["G0", "G5"], tokenizer=tok
    )
    assert set(imputed.keys()) == {"G0", "G5"}
    assert imputed["G0"].shape == (4,)

    # Cell-type classification
    clf = ScGPTForCellClassification(cfg)
    logits = ops.convert_to_numpy(clf(batch, training=False)["logits"])
    assert logits.shape == (4, 3)


def test_scgpt_fit_and_keras_serialization_roundtrip(tiny_setup):
    cfg, tok, genes, counts = tiny_setup
    batch = tok(counts, genes, include_zero_genes=False, append_cls=True)

    inputs = {
        "gene_ids": keras.Input(shape=(None,), dtype="int32", name="gene_ids"),
        "values": keras.Input(shape=(None,), dtype="float32", name="values"),
        "attention_mask": keras.Input(shape=(None,), dtype="int32", name="attention_mask"),
    }
    clf = ScGPTForCellClassification(cfg)
    logits = clf(inputs)["logits"]
    train_model = keras.Model(inputs=inputs, outputs=logits)
    train_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    )
    y = np.array([0, 1, 2, 0], dtype=np.int32)
    hist = train_model.fit(batch, y, batch_size=2, epochs=2, verbose=0)
    assert all(np.isfinite(loss) for loss in hist.history["loss"])

    models_and_keys = [
        (ScGPTModel(cfg), "cell_emb"),
        (ScGPTForExpressionPrediction(cfg), "expr_pred"),
        (clf, "logits"),
    ]
    with tempfile.TemporaryDirectory() as tmpdir:
        for i, (model, key) in enumerate(models_and_keys):
            ref = ops.convert_to_numpy(model(batch, training=False)[key])
            path = os.path.join(tmpdir, f"scgpt_{i}.keras")
            model.save(path)
            reloaded = keras.saving.load_model(path)
            got = ops.convert_to_numpy(reloaded(batch, training=False)[key])
            np.testing.assert_allclose(got, ref, atol=1e-5)
