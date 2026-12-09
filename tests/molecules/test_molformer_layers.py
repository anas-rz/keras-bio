"""Unit tests for MolFormer configuration, SMILES tokenizer, and Keras 3 layers."""

import numpy as np
import pytest
from keras import ops

from keras_bio.molecules.molformer import (
    MOLFORMER_PRESETS,
    MolFormerAttention,
    MolFormerClassificationHead,
    MolFormerConfig,
    MolFormerEmbeddings,
    MolFormerFeatureMap,
    MolFormerIntermediate,
    MolFormerLMHead,
    MolFormerLayer,
    MolFormerOutput,
    MolFormerRotaryEmbedding,
    MolFormerSelfAttention,
    MolFormerTokenizer,
)


@pytest.fixture
def tiny_config():
    return MolFormerConfig(
        vocab_size=128,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=32,
        max_position_embeddings=64,
        num_random_features=8,
        deterministic_eval=True,
        hidden_dropout_prob=0.0,
        embedding_dropout_prob=0.0,
        num_labels=3,
    )


def test_molformer_config_presets_and_serialization():
    for preset_name in MOLFORMER_PRESETS:
        cfg = MolFormerConfig.from_preset(preset_name)
        assert cfg.head_dim == cfg.hidden_size // cfg.num_attention_heads
        restored = MolFormerConfig.from_dict(cfg.to_dict())
        assert restored == cfg

    xl = MolFormerConfig.from_preset("molformer_xl_both_10pct")
    assert xl.vocab_size == 2362
    assert xl.hidden_size == 768
    assert xl.num_hidden_layers == 12
    assert xl.num_random_features == 32

    with pytest.raises(ValueError, match="Unknown MolFormer preset"):
        MolFormerConfig.from_preset("nonexistent_preset")


def test_molformer_tokenizer_smiles_and_batch():
    tok = MolFormerTokenizer()
    assert tok.vocab_size == 2362
    assert tok.bos_token_id == 0
    assert tok.eos_token_id == 1
    assert tok.pad_token_id == 2
    assert tok.mask_token_id == 3
    assert tok.unk_token_id == 2361

    # Preserves multi-char atoms, stereochemistry brackets, and <mask>
    tokens = tok.tokenize("C[C@H](Cl)C(=<mask>)[O-]")
    assert "[C@H]" in tokens
    assert "Cl" in tokens
    assert "<mask>" in tokens
    assert "[O-]" in tokens

    smi = "O=C(O)Cc1ccccc1Nc1c(Cl)cccc1Cl"
    ids = tok.encode(smi)
    assert ids[0] == tok.bos_token_id
    assert ids[-1] == tok.eos_token_id
    assert tok.decode(ids, skip_special_tokens=True) == smi

    batch = tok(["CCO", smi], padding=True, truncation=True, max_length=12, return_tensors="np")
    assert batch["input_ids"].shape == (2, 12)
    assert batch["attention_mask"].shape == (2, 12)
    assert batch["input_ids"][0, -1] == tok.pad_token_id
    assert batch["attention_mask"][0, -1] == 0


def test_molformer_embeddings_rope_and_feature_map(tiny_config):
    emb = MolFormerEmbeddings(tiny_config)
    input_ids = ops.convert_to_tensor(np.array([[0, 4, 9, 1, 2], [0, 5, 8, 5, 1]], dtype=np.int32))
    h = ops.convert_to_numpy(emb(input_ids, training=False))
    assert h.shape == (2, 5, tiny_config.hidden_size)
    assert np.all(np.isfinite(h))

    # RoPE preserves Euclidean norm of query/key vectors
    rope = MolFormerRotaryEmbedding(dim=tiny_config.head_dim)
    rng = np.random.default_rng(0)
    q = ops.convert_to_tensor(rng.standard_normal((2, 4, 5, tiny_config.head_dim)).astype(np.float32))
    k = ops.convert_to_tensor(rng.standard_normal((2, 4, 5, tiny_config.head_dim)).astype(np.float32))
    q_rot, k_rot = rope(q, k)
    np.testing.assert_allclose(
        ops.convert_to_numpy(ops.sum(ops.square(q_rot), axis=-1)),
        ops.convert_to_numpy(ops.sum(ops.square(q), axis=-1)),
        atol=1e-5,
    )

    # Feature map: deterministic in eval, non-negative ReLU outputs
    fmap = MolFormerFeatureMap(tiny_config)
    qf1, kf1 = fmap(q_rot, k_rot, training=False)
    qf2, kf2 = fmap(q_rot, k_rot, training=False)
    qf1_np = ops.convert_to_numpy(qf1)
    assert qf1_np.shape == (2, 4, 5, tiny_config.num_random_features)
    assert np.min(qf1_np) >= 0.0
    np.testing.assert_allclose(qf1_np, ops.convert_to_numpy(qf2), atol=1e-6)

    # Stochastic draw during training=True works on all backends
    qf_tr, kf_tr = fmap(q_rot, k_rot, training=True)
    assert tuple(qf_tr.shape) == (2, 4, 5, tiny_config.num_random_features)
    assert np.all(np.isfinite(ops.convert_to_numpy(qf_tr)))


def test_molformer_linear_attention_matches_explicit_attention(tiny_config):
    """Verify O(N) linear attention matches explicit O(N^2) attention when output_attentions=True."""
    rng = np.random.default_rng(1)
    x = ops.convert_to_tensor(rng.standard_normal((2, 7, tiny_config.hidden_size)).astype(np.float32))
    mask = ops.convert_to_tensor(
        np.array([[1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 1]], dtype=np.int32)
    )

    self_attn = MolFormerSelfAttention(tiny_config)
    ctx_linear = ops.convert_to_numpy(
        self_attn(x, attention_mask=mask, training=False, output_attentions=False)
    )
    ctx_explicit, attn_probs = self_attn(
        x, attention_mask=mask, training=False, output_attentions=True
    )
    ctx_explicit_np = ops.convert_to_numpy(ctx_explicit)
    probs_np = ops.convert_to_numpy(attn_probs)

    assert ctx_linear.shape == (2, 7, tiny_config.hidden_size)
    assert probs_np.shape == (2, tiny_config.num_attention_heads, 7, 7)
    # Padded key columns must receive zero attention weight
    assert np.max(np.abs(probs_np[0, :, :, 5:])) < 1e-6
    # Unpadded query rows must match between O(N) linear and O(N^2) explicit paths
    np.testing.assert_allclose(ctx_linear[0, :5], ctx_explicit_np[0, :5], atol=1e-5)
    np.testing.assert_allclose(ctx_linear[1], ctx_explicit_np[1], atol=1e-5)

    # Full encoder layer
    layer = MolFormerLayer(tiny_config)
    out, layer_probs = layer(x, attention_mask=mask, training=False, output_attentions=True)
    assert tuple(out.shape) == (2, 7, tiny_config.hidden_size)
    assert tuple(layer_probs.shape) == (2, tiny_config.num_attention_heads, 7, 7)


def test_molformer_lm_and_classification_heads(tiny_config):
    rng = np.random.default_rng(2)
    x = ops.convert_to_tensor(rng.standard_normal((2, 6, tiny_config.hidden_size)).astype(np.float32))
    pooled = ops.convert_to_tensor(rng.standard_normal((2, tiny_config.hidden_size)).astype(np.float32))

    # Untied LM head (default in MolFormer-XL)
    lm_untied = MolFormerLMHead(tiny_config)
    logits = ops.convert_to_numpy(lm_untied(x))
    assert logits.shape == (2, 6, tiny_config.vocab_size)

    # Tied LM head
    tied_cfg = MolFormerConfig.from_dict({**tiny_config.to_dict(), "tie_word_embeddings": True})
    emb = MolFormerEmbeddings(tied_cfg)
    emb.build((None, 6))
    lm_tied = MolFormerLMHead(tied_cfg)
    logits_tied = ops.convert_to_numpy(
        lm_tied(x, tied_embedding_weights=emb.word_embeddings.embeddings)
    )
    assert logits_tied.shape == (2, 6, tied_cfg.vocab_size)

    # Classification head with and without skip connections
    for skip in (True, False):
        clf_cfg = MolFormerConfig.from_dict(
            {**tiny_config.to_dict(), "classifier_skip_connection": skip}
        )
        head = MolFormerClassificationHead(clf_cfg)
        cls_logits = ops.convert_to_numpy(head(pooled, training=False))
        assert cls_logits.shape == (2, tiny_config.num_labels)
        assert np.all(np.isfinite(cls_logits))
