"""Unit tests for ProteinMPNN layers in keras-bio."""

from keras import ops
import numpy as np
import pytest

from keras_bio.design.protein_mpnn.layers import (
    DecLayer,
    EncLayer,
    PositionalEncodings,
    PositionWiseFeedForward,
    ProteinFeatures,
    cat_neighbors_nodes,
    gather_edges,
    gather_nodes,
)


def test_gather_primitives():
    b, n, k, c = 2, 6, 4, 8
    rng = np.random.default_rng(0)
    edges = ops.convert_to_tensor(rng.standard_normal((b, n, n, c)).astype(np.float32))
    nodes = ops.convert_to_tensor(rng.standard_normal((b, n, c)).astype(np.float32))
    e_idx = ops.convert_to_tensor(rng.integers(0, n, size=(b, n, k), dtype=np.int32))

    g_edges = ops.convert_to_numpy(gather_edges(edges, e_idx))
    g_nodes = ops.convert_to_numpy(gather_nodes(nodes, e_idx))
    catted = ops.convert_to_numpy(cat_neighbors_nodes(nodes, gather_edges(edges, e_idx), e_idx))

    assert g_edges.shape == (b, n, k, c)
    assert g_nodes.shape == (b, n, k, c)
    assert catted.shape == (b, n, k, 2 * c)

    # Verify exact element correspondence
    edges_np = ops.convert_to_numpy(edges)
    nodes_np = ops.convert_to_numpy(nodes)
    e_idx_np = ops.convert_to_numpy(e_idx)
    np.testing.assert_allclose(g_edges[0, 2, 1], edges_np[0, 2, e_idx_np[0, 2, 1]])
    np.testing.assert_allclose(g_nodes[1, 3, 2], nodes_np[1, e_idx_np[1, 3, 2]])


def test_positional_encodings_layer():
    layer = PositionalEncodings(num_embeddings=16, max_relative_feature=32)
    offset = ops.convert_to_tensor(np.array([[[0, 1, -1, 50]]], dtype=np.int32))
    mask = ops.convert_to_tensor(np.array([[[1, 1, 1, 0]]], dtype=np.int32))

    out = ops.convert_to_numpy(layer(offset, mask))
    assert out.shape == (1, 1, 4, 16)
    assert not np.isnan(out).any()

    rebuilt = PositionalEncodings.from_config(layer.get_config())
    assert rebuilt.num_embeddings == 16
    assert rebuilt.max_relative_feature == 32


def test_position_wise_feed_forward():
    layer = PositionWiseFeedForward(num_hidden=32, num_ff=128)
    x = ops.convert_to_tensor(np.random.randn(2, 10, 32).astype(np.float32))
    out = ops.convert_to_numpy(layer(x))
    assert out.shape == (2, 10, 32)
    assert not np.isnan(out).any()

    rebuilt = PositionWiseFeedForward.from_config(layer.get_config())
    assert rebuilt.num_hidden == 32
    assert rebuilt.num_ff == 128


def test_protein_features_layer():
    b, n, k = 2, 12, 8
    rng = np.random.default_rng(1)
    X = ops.convert_to_tensor(rng.standard_normal((b, n, 4, 3)).astype(np.float32))
    mask = ops.convert_to_tensor(np.ones((b, n), dtype=np.float32))
    res_idx = ops.convert_to_tensor(np.broadcast_to(np.arange(n, dtype=np.int32), (b, n)))
    chain_labels = ops.convert_to_tensor(np.ones((b, n), dtype=np.int32))

    feat = ProteinFeatures(
        edge_features=32,
        node_features=32,
        num_positional_embeddings=8,
        num_rbf=8,
        top_k=k,
    )
    E, E_idx = feat(X, mask, res_idx, chain_labels, training=False)
    E_np = ops.convert_to_numpy(E)
    E_idx_np = ops.convert_to_numpy(E_idx)

    assert E_np.shape == (b, n, k, 32)
    assert E_idx_np.shape == (b, n, k)
    assert not np.isnan(E_np).any()

    rebuilt = ProteinFeatures.from_config(feat.get_config())
    assert rebuilt.top_k == k


def test_enc_and_dec_layers():
    b, n, k, c = 2, 10, 6, 32
    rng = np.random.default_rng(2)
    h_V = ops.convert_to_tensor(rng.standard_normal((b, n, c)).astype(np.float32))
    h_E = ops.convert_to_tensor(rng.standard_normal((b, n, k, c)).astype(np.float32))
    e_idx = ops.convert_to_tensor(rng.integers(0, n, size=(b, n, k), dtype=np.int32))
    mask_v = ops.convert_to_tensor(np.ones((b, n), dtype=np.float32))
    mask_att = ops.convert_to_tensor(np.ones((b, n, k), dtype=np.float32))

    enc = EncLayer(num_hidden=c, num_in=c * 2, dropout=0.0)
    h_V_out, h_E_out = enc(h_V, h_E, e_idx, mask_V=mask_v, mask_attend=mask_att, training=False)
    assert ops.convert_to_numpy(h_V_out).shape == (b, n, c)
    assert ops.convert_to_numpy(h_E_out).shape == (b, n, k, c)

    dec = DecLayer(num_hidden=c, num_in=c * 3, dropout=0.0)
    h_ESV = ops.convert_to_tensor(rng.standard_normal((b, n, k, c * 3)).astype(np.float32))
    h_V_dec = dec(h_V_out, h_ESV, mask_V=mask_v, training=False)
    assert ops.convert_to_numpy(h_V_dec).shape == (b, n, c)

    assert EncLayer.from_config(enc.get_config()).num_hidden == c
    assert DecLayer.from_config(dec.get_config()).num_hidden == c
