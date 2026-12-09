"""Unit tests for Geneformer config, rank-value tokenizer, and Keras 3 layers."""

import numpy as np
import pytest
from keras import ops

from keras_bio.singlecell.geneformer import (
    GENEFORMER_PRESETS,
    GeneformerAttention,
    GeneformerConfig,
    GeneformerEmbeddings,
    GeneformerIntermediate,
    GeneformerLMHead,
    GeneformerLayer,
    GeneformerOutput,
    GeneformerPooler,
    GeneformerSelfAttention,
    GeneformerTokenizer,
)


@pytest.fixture
def tiny_config():
    return GeneformerConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=64,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
        num_labels=3,
    )


def test_geneformer_config_presets_and_serialization():
    for name in GENEFORMER_PRESETS:
        cfg = GeneformerConfig.from_preset(name)
        assert cfg.head_dim == cfg.hidden_size // cfg.num_attention_heads
        assert cfg.hidden_act == "relu"
        assert GeneformerConfig.from_dict(cfg.to_dict()) == cfg

    v1 = GeneformerConfig.from_preset("geneformer_v1_10m")
    assert v1.vocab_size == 25426 and v1.max_position_embeddings == 2048
    v2 = GeneformerConfig.from_preset("geneformer_v2_104m")
    assert v2.vocab_size == 20275 and v2.max_position_embeddings == 4096
    assert v2.cls_token_id == 2 and v2.eos_token_id == 3

    with pytest.raises(ValueError, match="Unknown Geneformer preset"):
        GeneformerConfig.from_preset("nonexistent")


def test_geneformer_rank_value_tokenizer_and_perturbation():
    genes = ["GAPDH", "CD3D", "CD3E", "MS4A1", "LYZ"]
    # High housekeeping median for GAPDH downweights it relative to marker genes
    medians = {"GAPDH": 100.0, "CD3D": 2.0, "CD3E": 2.0, "MS4A1": 2.0, "LYZ": 2.0}
    tok_v1 = GeneformerTokenizer.from_gene_list(
        genes, gene_medians=medians, max_length=16, use_special_tokens=False
    )
    tok_v2 = GeneformerTokenizer.from_gene_list(
        genes, gene_medians=medians, max_length=16, use_special_tokens=True
    )

    counts = np.array(
        [
            [200.0, 40.0, 20.0, 0.0, 0.0],  # T-cell: CD3D > CD3E > GAPDH after median scaling
            [150.0, 0.0, 0.0, 0.0, 50.0],   # Monocyte: LYZ > GAPDH
        ],
        dtype=np.float32,
    )
    batch_v1 = tok_v1(counts, genes, padding=True)
    assert batch_v1["input_ids"].shape == (2, 3)
    assert tok_v1.decode(batch_v1["input_ids"][0]) == ["CD3D", "CD3E", "GAPDH"]
    assert tok_v1.decode(batch_v1["input_ids"][1]) == ["LYZ", "GAPDH"]
    assert batch_v1["attention_mask"][1, 2] == 0

    # V2 wraps in <cls> ... <eos>
    cell_v2 = tok_v2.encode_cell(counts[0], genes)
    assert cell_v2[0] == tok_v2.cls_token_id
    assert cell_v2[-1] == tok_v2.eos_token_id
    assert tok_v2.decode(cell_v2, skip_special_tokens=True) == ["CD3D", "CD3E", "GAPDH"]

    # In-silico perturbation: delete CD3D and overexpress MS4A1
    pert = tok_v1.perturb_cell_tokens(
        batch_v1["input_ids"][0], delete_genes=["CD3D"], overexpress_genes=["MS4A1"]
    )
    assert tok_v1.decode(pert) == ["MS4A1", "CD3E", "GAPDH"]


def test_geneformer_layers_forward_shapes_and_masking(tiny_config):
    input_ids = ops.convert_to_tensor(
        np.array([[2, 5, 10, 15, 0, 0], [3, 7, 12, 18, 22, 25]], dtype=np.int32)
    )
    mask = ops.convert_to_tensor(
        np.array([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=np.int32)
    )

    emb = GeneformerEmbeddings(tiny_config)
    h = emb(input_ids, training=False)
    assert tuple(h.shape) == (2, 6, tiny_config.hidden_size)

    self_attn = GeneformerSelfAttention(tiny_config)
    ctx, probs = self_attn(h, attention_mask=mask, training=False, output_attentions=True)
    probs_np = ops.convert_to_numpy(probs)
    assert tuple(ctx.shape) == (2, 6, tiny_config.hidden_size)
    assert probs_np.shape == (2, tiny_config.num_attention_heads, 6, 6)
    assert np.max(probs_np[0, :, :, 4:]) < 1e-6

    attn = GeneformerAttention(tiny_config)
    assert tuple(attn(h, attention_mask=mask, training=False).shape) == (
        2,
        6,
        tiny_config.hidden_size,
    )

    inter = GeneformerIntermediate(tiny_config)(h)
    assert tuple(inter.shape) == (2, 6, tiny_config.intermediate_size)
    assert np.min(ops.convert_to_numpy(inter)) >= 0.0  # ReLU non-negative

    out = GeneformerOutput(tiny_config)(inter, h, training=False)
    assert tuple(out.shape) == (2, 6, tiny_config.hidden_size)

    layer = GeneformerLayer(tiny_config)
    l_out, l_probs = layer(h, attention_mask=mask, training=False, output_attentions=True)
    assert tuple(l_out.shape) == (2, 6, tiny_config.hidden_size)
    assert tuple(l_probs.shape) == (2, tiny_config.num_attention_heads, 6, 6)

    pooled = ops.convert_to_numpy(GeneformerPooler(tiny_config)(l_out))
    assert pooled.shape == (2, tiny_config.hidden_size)

    lm_head = GeneformerLMHead(tiny_config)
    logits = ops.convert_to_numpy(
        lm_head(l_out, tied_embedding_weights=emb.word_embeddings.embeddings)
    )
    assert logits.shape == (2, 6, tiny_config.vocab_size)
