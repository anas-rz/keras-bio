"""Multi-backend execution and serialization tests for ProteinMPNN."""

import os
import tempfile

import keras
from keras import ops
import numpy as np
import pytest

from keras_bio.design.protein_mpnn import ProteinMPNNConfig, ProteinMPNNModel


@pytest.fixture
def tiny_config():
    return ProteinMPNNConfig.from_preset("protein_mpnn_tiny")


def test_multibackend_forward_and_score(tiny_config):
    model = ProteinMPNNModel(tiny_config)
    rng = np.random.default_rng(99)
    X = ops.convert_to_tensor(rng.standard_normal((2, 10, 4, 3)).astype(np.float32))
    S = ops.convert_to_tensor(rng.integers(0, 20, size=(2, 10), dtype=np.int32))

    out = model(X, S=S, training=False)
    lp = ops.convert_to_numpy(out["log_probs"])
    assert lp.shape == (2, 10, 21)
    assert not np.isnan(lp).any()

    score_out = model.score_sequence(X, S)
    scores = ops.convert_to_numpy(score_out["score"])
    assert scores.shape == (2,)
    assert np.all(scores > 0.0)


def test_multibackend_sample(tiny_config):
    model = ProteinMPNNModel(tiny_config)
    rng = np.random.default_rng(100)
    X = ops.convert_to_tensor(rng.standard_normal((2, 8, 4, 3)).astype(np.float32))

    res = model.sample(X, temperature=0.1, seed=12)
    assert len(res["sequences"]) == 2
    assert all(len(s) == 8 for s in res["sequences"])
    assert not np.isnan(ops.convert_to_numpy(res["scores"])).any()


def test_multibackend_save_load_roundtrip(tiny_config):
    model = ProteinMPNNModel(tiny_config)
    rng = np.random.default_rng(101)
    X = ops.convert_to_tensor(rng.standard_normal((1, 8, 4, 3)).astype(np.float32))
    S = ops.convert_to_tensor(np.zeros((1, 8), dtype=np.int32))

    lp_before = ops.convert_to_numpy(model(X, S=S, training=False)["log_probs"])

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "mpnn_mb.keras")
        model.save(path)
        loaded = keras.models.load_model(path)
        lp_after = ops.convert_to_numpy(loaded(X, S=S, training=False)["log_probs"])
        np.testing.assert_allclose(lp_before, lp_after, atol=1e-5)
