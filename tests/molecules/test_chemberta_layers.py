"""Unit tests for ChemBERTa configuration, tokenizer, and Keras 3 layers."""

import numpy as np
import pytest
import keras
from keras import ops

from keras_bio.molecules.chemberta import (
    CHEMBERTA_PRESETS,
    ChemBERTaAttention,
    ChemBERTaClassificationHead,
    ChemBERTaConfig,
    ChemBERTaEmbeddings,
    ChemBERTaIntermediate,
    ChemBERTaLMHead,
    ChemBERTaLayer,
    ChemBERTaOutput,
    ChemBERTaPooler,
    ChemBERTaRegressionHead,
    ChemBERTaSelfAttention,
    ChemBERTaTokenizer,
)


@pytest.fixture
def tiny_config():
    return ChemBERTaConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=64,
        type_vocab_size=1,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
        num_labels=3,
    )


def test_chemberta_config_presets_and_serialization():
    for preset_name in CHEMBERTA_PRESETS:
        cfg = ChemBERTaConfig.from_preset(preset_name)
        assert cfg.head_dim == cfg.hidden_size // cfg.num_attention_heads
        restored = ChemBERTaConfig.from_dict(cfg.to_dict())
        assert restored == cfg

    mtr = ChemBERTaConfig.from_preset("chemberta_77m_mtr")
    assert mtr.num_labels == 199
    assert mtr.hidden_size == 384

    zinc = ChemBERTaConfig.from_preset("chemberta_zinc_base_v1")
    assert zinc.vocab_size == 767
    assert zinc.hidden_size == 768
    assert zinc.num_hidden_layers == 6

    with pytest.raises(ValueError, match="Unknown ChemBERTa preset"):
        ChemBERTaConfig.from_preset("nonexistent_preset")


def test_chemberta_tokenizer_smiles_and_batch():
    tok = ChemBERTaTokenizer(mode="smiles")
    assert tok.vocab_size == 591
    assert tok.cls_token_id == 12
    assert tok.sep_token_id == 13
    assert tok.pad_token_id == 0
    assert tok.mask_token_id == 14

    # Preserves multi-character SMILES atoms, brackets, and [MASK]
    tokens = tok.tokenize("C[C@H](Cl)C(=[MASK])[O-]")
    assert "[C@H]" in tokens
    assert "Cl" in tokens
    assert "[MASK]" in tokens
    assert "[O-]" in tokens

    # Roundtrip encode/decode
    smi = "CC(=O)Oc1ccccc1C(=O)O"
    ids = tok.encode(smi)
    assert ids[0] == tok.cls_token_id
    assert ids[-1] == tok.sep_token_id
    assert tok.decode(ids, skip_special_tokens=True) == smi

    # Batch padding & truncation
    batch = tok(
        ["CCO", smi],
        padding=True,
        truncation=True,
        max_length=12,
        return_tensors="np",
    )
    assert batch["input_ids"].shape == (2, 12)
    assert batch["attention_mask"].shape == (2, 12)
    assert batch["attention_mask"][0, -1] == 0
    assert batch["input_ids"][0, -1] == tok.pad_token_id


def test_chemberta_embeddings_roberta_position_ids(tiny_config):
    emb = ChemBERTaEmbeddings(tiny_config)
    # pad_token_id is 1; non-pad tokens get positions 2, 3, 4; pad tokens get 1
    input_ids = ops.convert_to_tensor(
        np.array([[12, 16, 19, 1, 1], [12, 15, 20, 13, 1]], dtype=np.int32)
    )
    pos_ids = ops.convert_to_numpy(emb.create_position_ids_from_input_ids(input_ids))
    np.testing.assert_array_equal(
        pos_ids, np.array([[2, 3, 4, 1, 1], [2, 3, 4, 5, 1]], dtype=np.int32)
    )

    out = ops.convert_to_numpy(emb(input_ids, training=False))
    assert out.shape == (2, 5, tiny_config.hidden_size)
    assert np.all(np.isfinite(out))


def test_chemberta_attention_and_encoder_layer(tiny_config):
    x = ops.convert_to_tensor(np.random.randn(2, 6, tiny_config.hidden_size).astype(np.float32))
    mask = ops.convert_to_tensor(
        np.array([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=np.int32)
    )

    self_attn = ChemBERTaSelfAttention(tiny_config)
    ctx, probs = self_attn(x, attention_mask=mask, training=False, output_attentions=True)
    ctx_np = ops.convert_to_numpy(ctx)
    probs_np = ops.convert_to_numpy(probs)
    assert ctx_np.shape == (2, 6, tiny_config.hidden_size)
    assert probs_np.shape == (2, tiny_config.num_attention_heads, 6, 6)
    # Attention weights on padded key positions must be ~0
    assert np.max(probs_np[0, :, :, 4:]) < 1e-6
    np.testing.assert_allclose(np.sum(probs_np, axis=-1), 1.0, atol=1e-5)

    attn = ChemBERTaAttention(tiny_config)
    attn_out = ops.convert_to_numpy(attn(x, attention_mask=mask, training=False))
    assert attn_out.shape == (2, 6, tiny_config.hidden_size)

    inter = ChemBERTaIntermediate(tiny_config)
    inter_out = inter(x)
    assert tuple(inter_out.shape) == (2, 6, tiny_config.intermediate_size)

    ffn_out = ChemBERTaOutput(tiny_config)(inter_out, x, training=False)
    assert tuple(ffn_out.shape) == (2, 6, tiny_config.hidden_size)

    layer = ChemBERTaLayer(tiny_config)
    layer_out, layer_probs = layer(
        x, attention_mask=mask, training=False, output_attentions=True
    )
    assert tuple(layer_out.shape) == (2, 6, tiny_config.hidden_size)
    assert tuple(layer_probs.shape) == (2, tiny_config.num_attention_heads, 6, 6)


def test_chemberta_heads_pooler_mlm_cls_regression(tiny_config):
    x = ops.convert_to_tensor(np.random.randn(2, 6, tiny_config.hidden_size).astype(np.float32))

    pooler = ChemBERTaPooler(tiny_config)
    pooled = ops.convert_to_numpy(pooler(x))
    assert pooled.shape == (2, tiny_config.hidden_size)
    assert np.all(np.abs(pooled) <= 1.0 + 1e-6)

    # Tied MLM head
    emb = ChemBERTaEmbeddings(tiny_config)
    emb.build((None, 6))
    lm_tied = ChemBERTaLMHead(tiny_config)
    logits_tied = ops.convert_to_numpy(
        lm_tied(x, tied_embedding_weights=emb.word_embeddings.embeddings)
    )
    assert logits_tied.shape == (2, 6, tiny_config.vocab_size)

    # Untied MLM head
    untied_cfg = ChemBERTaConfig.from_dict(
        {**tiny_config.to_dict(), "tie_word_embeddings": False}
    )
    lm_untied = ChemBERTaLMHead(untied_cfg)
    logits_untied = ops.convert_to_numpy(lm_untied(x))
    assert logits_untied.shape == (2, 6, untied_cfg.vocab_size)

    # Classification head
    cls_head = ChemBERTaClassificationHead(tiny_config)
    cls_logits = ops.convert_to_numpy(cls_head(x, training=False))
    assert cls_logits.shape == (2, tiny_config.num_labels)

    # Regression head with denormalization
    reg_cfg = ChemBERTaConfig.from_dict(
        {
            **tiny_config.to_dict(),
            "num_labels": 4,
            "norm_mean": [10.0, 20.0, 30.0, 40.0],
            "norm_std": [2.0, 3.0, 4.0, 5.0],
        }
    )
    reg_head = ChemBERTaRegressionHead(reg_cfg)
    pred_norm = ops.convert_to_numpy(reg_head(x, training=False, denormalize=False))
    pred_phys = ops.convert_to_numpy(reg_head(x, training=False, denormalize=True))
    assert pred_norm.shape == (2, 4)
    np.testing.assert_allclose(
        pred_phys,
        pred_norm * np.array([2.0, 3.0, 4.0, 5.0]) + np.array([10.0, 20.0, 30.0, 40.0]),
        atol=1e-5,
    )
