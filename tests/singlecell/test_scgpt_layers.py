"""Unit tests for scGPT configuration, expression binning tokenizer, and Keras 3 layers."""

import numpy as np
import pytest
from keras import ops

from keras_bio.singlecell.scgpt import (
    SCGPT_PRESETS,
    ScGPTBatchEncoder,
    ScGPTCategoryValueEncoder,
    ScGPTClsDecoder,
    ScGPTConfig,
    ScGPTContinuousValueEncoder,
    ScGPTExprDecoder,
    ScGPTGeneEncoder,
    ScGPTMVCDecoder,
    ScGPTSelfAttention,
    ScGPTTokenizer,
    ScGPTTransformerBlock,
    bin_expression_values,
)


@pytest.fixture
def tiny_config():
    return ScGPTConfig(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        dropout=0.0,
        n_input_bins=11,
        use_batch_labels=True,
        num_batch_labels=3,
        explicit_zero_prob=True,
        use_mvc_decoder=True,
        nlayers_cls=3,
        num_labels=4,
        pad_token_id=29,
        cls_token_id=30,
        eoc_token_id=31,
    )


def test_scgpt_config_presets_and_serialization():
    for name in SCGPT_PRESETS:
        cfg = ScGPTConfig.from_preset(name)
        assert cfg.head_dim == cfg.hidden_size // cfg.num_attention_heads
        assert ScGPTConfig.from_dict(cfg.to_dict()) == cfg

    human = ScGPTConfig.from_preset("scgpt_human")
    assert human.vocab_size == 60697
    assert human.hidden_size == 512
    assert human.num_hidden_layers == 12
    assert human.num_attention_heads == 8

    with pytest.raises(ValueError, match="Unknown scGPT preset"):
        ScGPTConfig.from_preset("nonexistent")


def test_scgpt_binning_and_tokenizer():
    genes = ["CD3D", "CD3E", "MS4A1", "LYZ", "GAPDH"]
    tok = ScGPTTokenizer.from_gene_list(genes, n_bins=11, max_length=16)
    assert tok.vocab_size == 8  # 5 genes + <pad>, <cls>, <eoc>

    counts = np.array(
        [
            [100.0, 50.0, 0.0, 0.0, 200.0],
            [0.0, 0.0, 80.0, 0.0, 150.0],
        ],
        dtype=np.float32,
    )
    binned = bin_expression_values(counts, n_bins=11)
    assert binned.shape == (2, 5)
    assert binned[0, 2] == 0.0 and binned[0, 3] == 0.0
    assert binned[0, 4] >= binned[0, 0] >= binned[0, 1] >= 1.0

    batch = tok(counts, genes, include_zero_genes=False, append_cls=True)
    assert batch["gene_ids"].shape == (2, 4)  # <cls> + 3 expressed genes max
    assert batch["gene_ids"][0, 0] == tok.cls_token_id
    assert batch["values"][0, 0] == 0.0
    assert batch["attention_mask"][1, -1] == 0
    assert batch["gene_ids"][1, -1] == tok.pad_token_id
    assert batch["values"][1, -1] == tok.pad_value


def test_scgpt_layers_forward_shapes_and_masking(tiny_config):
    gene_ids = ops.convert_to_tensor(
        np.array([[30, 1, 2, 3, 29, 29], [30, 4, 5, 6, 7, 8]], dtype=np.int32)
    )
    values = ops.convert_to_tensor(
        np.array([[0.0, 5.0, 8.0, 2.0, -2.0, -2.0], [0.0, 1.0, 4.0, 7.0, 9.0, 3.0]], dtype=np.float32)
    )
    mask = ops.convert_to_tensor(
        np.array([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=np.int32)
    )
    batch_labels = ops.convert_to_tensor(np.array([0, 2], dtype=np.int32))

    g_emb = ScGPTGeneEncoder(tiny_config)(gene_ids)
    v_emb = ScGPTContinuousValueEncoder(tiny_config)(values, training=False)
    c_emb = ScGPTCategoryValueEncoder(tiny_config)(values, training=False)
    b_emb = ScGPTBatchEncoder(tiny_config)(batch_labels)
    assert tuple(g_emb.shape) == (2, 6, tiny_config.hidden_size)
    assert tuple(v_emb.shape) == (2, 6, tiny_config.hidden_size)
    assert tuple(c_emb.shape) == (2, 6, tiny_config.hidden_size)
    assert tuple(b_emb.shape) == (2, tiny_config.hidden_size)

    h = g_emb + v_emb + ops.expand_dims(b_emb, axis=1)
    attn_out, attn_probs = ScGPTSelfAttention(tiny_config)(
        h, attention_mask=mask, training=False, output_attentions=True
    )
    probs_np = ops.convert_to_numpy(attn_probs)
    assert tuple(attn_out.shape) == (2, 6, tiny_config.hidden_size)
    assert np.max(probs_np[0, :, :, 4:]) < 1e-6

    # Both Post-LN and Pre-LN Transformer blocks
    for pre_norm in (False, True):
        blk_cfg = ScGPTConfig.from_dict({**tiny_config.to_dict(), "pre_norm": pre_norm})
        blk_out, _ = ScGPTTransformerBlock(blk_cfg)(
            h, attention_mask=mask, training=False, output_attentions=True
        )
        assert tuple(blk_out.shape) == (2, 6, tiny_config.hidden_size)

    # Decoders: ExprDecoder (with zero_probs), MVCDecoder, ClsDecoder
    dec = ScGPTExprDecoder(tiny_config)(h)
    assert ops.convert_to_numpy(dec["pred"]).shape == (2, 6)
    z_probs = ops.convert_to_numpy(dec["zero_probs"])
    assert z_probs.shape == (2, 6) and np.all((z_probs >= 0.0) & (z_probs <= 1.0))

    mvc_pred = ops.convert_to_numpy(ScGPTMVCDecoder(tiny_config)(h[:, 0, :], g_emb))
    assert mvc_pred.shape == (2, 6)

    cls_logits = ops.convert_to_numpy(ScGPTClsDecoder(tiny_config)(h[:, 0, :]))
    assert cls_logits.shape == (2, tiny_config.num_labels)
