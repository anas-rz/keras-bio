"""Unit, serialization, and Hugging Face numerical parity tests for ProGen2."""

import os
import tempfile

import keras
from keras import ops
import numpy as np
import pytest

from keras_bio.protein.progen2 import (
    ProGen2Attention,
    ProGen2Block,
    ProGen2Config,
    ProGen2ForCausalLM,
    ProGen2MLP,
    ProGen2Model,
    ProGen2Tokenizer,
    load_progen2_from_hf,
)


@pytest.fixture
def tiny_progen2_config():
    return ProGen2Config.from_preset("progen2_tiny")


def test_progen2_tokenizer():
    tok = ProGen2Tokenizer()
    batch = tok(["MKTIIAL", "ACDE"], padding=True, return_tensors="np")
    assert batch["input_ids"].shape == (2, 9)  # '1' + 7 + '2'
    assert batch["attention_mask"].shape == (2, 9)
    assert batch["input_ids"][0, 0] == tok.n_term_token_id
    assert batch["input_ids"][0, -1] == tok.c_term_token_id
    assert tok.decode(batch["input_ids"][0]) == "MKTIIAL"
    assert tok.decode(batch["input_ids"][1]) == "ACDE"


def test_progen2_layers(tiny_progen2_config):
    x = ops.convert_to_tensor(np.random.randn(2, 10, 64).astype(np.float32))
    attn = ProGen2Attention(tiny_progen2_config)
    mlp = ProGen2MLP(tiny_progen2_config)
    blk = ProGen2Block(tiny_progen2_config)

    assert ops.convert_to_numpy(attn(x, training=False)).shape == (2, 10, 64)
    assert ops.convert_to_numpy(mlp(x, training=False)).shape == (2, 10, 64)
    assert ops.convert_to_numpy(blk(x, training=False)).shape == (2, 10, 64)

    assert ProGen2Attention.from_config(attn.get_config()).embed_dim == 64
    assert ProGen2MLP.from_config(mlp.get_config()).inner_dim == 256
    assert ProGen2Block.from_config(blk.get_config()).config.embed_dim == 64


def test_progen2_causal_lm_generate_score_and_roundtrip(tiny_progen2_config):
    model = ProGen2ForCausalLM(tiny_progen2_config)
    tok = ProGen2Tokenizer()

    batch = tok(["MKTIIAL", "ACDEFGH"], padding=True, return_tensors="np")
    out = model(
        {
            "input_ids": ops.convert_to_tensor(batch["input_ids"]),
            "attention_mask": ops.convert_to_tensor(batch["attention_mask"]),
        },
        output_hidden_states=True,
        training=False,
    )
    logits = ops.convert_to_numpy(out["logits"])
    assert logits.shape == (2, 9, 32)
    assert len(out["hidden_states"]) == tiny_progen2_config.n_layer + 1

    # Score sequence
    sc = model.score_sequence("MKTIIAL", tokenizer=tok)
    assert sc["perplexity"] >= 1.0
    assert sc["mean_nll"] >= 0.0

    # Autoregressive generation
    gen = model.generate(
        prompt="1MKT",
        max_new_tokens=10,
        num_return_sequences=2,
        temperature=0.8,
        top_p=0.95,
        seed=42,
    )
    assert len(gen["sequences"]) == 2
    for s in gen["sequences"]:
        assert s.startswith("MKT")

    # Save / load roundtrip
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "progen2_tiny.keras")
        model.save(path)
        loaded = keras.models.load_model(path)
        logits_after = ops.convert_to_numpy(
            loaded(
                {
                    "input_ids": ops.convert_to_tensor(batch["input_ids"]),
                    "attention_mask": ops.convert_to_tensor(batch["attention_mask"]),
                },
                training=False,
            )["logits"]
        )
        np.testing.assert_allclose(logits, logits_after, atol=1e-5)


def test_progen2_small_pretrained_parity_on_real_proteins():
    """Verifies numerical parity against official HF hugohrban/progen2-small on 1CRN & 1UBQ."""
    try:
        import torch
        from transformers import AutoModelForCausalLM

        hf_id = "hugohrban/progen2-small"
        pt_model = AutoModelForCausalLM.from_pretrained(hf_id, trust_remote_code=True).eval()
        pt_model.transformer.get_head_mask = lambda hm, n: [None] * n
        for blk in pt_model.transformer.h:
            blk.attn.scale_attn = torch.sqrt(
                torch.tensor(blk.attn.head_dim, dtype=torch.float32)
            )
            blk.attn.masked_bias = torch.tensor(-1e9)
            blk.attn.bias = torch.tril(torch.ones((1024, 1024), dtype=torch.bool)).view(
                1, 1, 1024, 1024
            )
        k_model = load_progen2_from_hf(ProGen2ForCausalLM, hf_id)
    except Exception as exc:
        pytest.skip(f"Skipping network-dependent ProGen2-small parity test: {exc}")

    tok = ProGen2Tokenizer()
    crambin = "TTCCPSIVARSNFNVCRLPGTPEAICATYTGCIIIPGATCPGDYAN"
    ubq = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"

    batch = tok([crambin, ubq], padding=True, return_tensors="np")
    ids = batch["input_ids"]
    mask = batch["attention_mask"]

    with torch.no_grad():
        pt_logits = pt_model(
            input_ids=torch.from_numpy(ids).long(),
            attention_mask=torch.from_numpy(mask).long(),
        ).logits.numpy()

    k_logits = ops.convert_to_numpy(
        k_model(
            {
                "input_ids": ops.convert_to_tensor(ids),
                "attention_mask": ops.convert_to_tensor(mask),
            },
            training=False,
        )["logits"]
    )

    valid = mask.astype(bool)
    max_diff = float(np.max(np.abs(pt_logits[valid] - k_logits[valid])))
    mean_diff = float(np.mean(np.abs(pt_logits[valid] - k_logits[valid])))
    assert mean_diff < 1e-4, f"ProGen2-small mean diff too high: {mean_diff}"
    assert max_diff < 1e-3, f"ProGen2-small max diff too high: {max_diff}"

    # Ubiquitin should have very low perplexity under pretrained ProGen2-small
    sc_ubq = k_model.score_sequence(ubq, tokenizer=tok)
    assert sc_ubq["perplexity"] < 5.0
