"""ProteinMPNN inverse folding model in Keras 3.

Supports multi-backend execution (TensorFlow, PyTorch, JAX), exact teacher-forced
forward scoring, backbone-only unconditional probabilities, autoregressive
temperature sampling with fixed-position and amino-acid omission constraints,
high-level PDB design, and native `.keras` serialization.
"""

from typing import Any, Dict, List, Optional, Sequence, Union

import keras
from keras import layers, ops
import numpy as np

from keras_bio.design.protein_mpnn.alphabet import (
    af2_aatype_to_mpnn_tokens,
    build_omit_aa_mask,
    decode_sequence,
)
from keras_bio.design.protein_mpnn.config import ProteinMPNNConfig
from keras_bio.hub import KerasBioHubMixin
from keras_bio.design.protein_mpnn.layers import (
    DecLayer,
    EncLayer,
    ProteinFeatures,
    cat_neighbors_nodes,
    gather_nodes,
)
from keras_bio.structure.io import (
    extract_backbone_coords,
    parse_pdb_chains,
    pdb_to_protein,
    protein_to_sequence,
)
from keras_bio.structure.metrics import compute_sequence_recovery


def _gather_at_t(tensor, t):
    """Gathers slice at per-batch position `t` (`[B]`) along axis 1, keeping dim 1."""
    ndim = len(ops.shape(tensor))
    b = ops.shape(t)[0]
    idx_shape = (b, 1) + (1,) * (ndim - 2)
    idx = ops.reshape(ops.cast(t, "int32"), idx_shape)
    return ops.take_along_axis(tensor, idx, axis=1)


def _scatter_at_t(tensor, t, value):
    """Functional (immutable) update of `tensor[:, t, ...] = value` across all backends."""
    shape = ops.shape(tensor)
    n = shape[1]
    ndim = len(shape)
    pos = ops.arange(n, dtype="int32")[None, :]  # [1, N]
    mask = ops.equal(pos, ops.expand_dims(ops.cast(t, "int32"), axis=1))  # [B, N]
    for _ in range(ndim - 2):
        mask = ops.expand_dims(mask, axis=-1)
    return ops.where(mask, value, tensor)


def _build_order_masks(decoding_order, e_idx, mask):
    """Builds autoregressive backward/forward neighbor attention masks from decoding order."""
    mask_size = ops.shape(e_idx)[1]
    perm_rev = ops.one_hot(ops.cast(decoding_order, "int32"), mask_size, dtype="float32")
    strict_lower = 1.0 - ops.triu(ops.ones((mask_size, mask_size), dtype="float32"))
    order_mask_backward = ops.einsum(
        "ij,biq,bjp->bqp", strict_lower, perm_rev, perm_rev
    )
    mask_attend = ops.expand_dims(
        ops.take_along_axis(order_mask_backward, ops.cast(e_idx, "int32"), axis=2),
        axis=-1,
    )
    mask_1d = ops.reshape(mask, (ops.shape(mask)[0], ops.shape(mask)[1], 1, 1))
    mask_bw = mask_1d * mask_attend
    mask_fw = mask_1d * (1.0 - mask_attend)
    return mask_bw, mask_fw


@keras.saving.register_keras_serializable(package="keras_bio")
class ProteinMPNNModel(KerasBioHubMixin, keras.Model):
    """ProteinMPNN structure-conditioned protein sequence design model.

    Given 3D backbone coordinates `X` of shape `[B, L, 4, 3]` (`[N, CA, C, O]`),
    encodes the local k-NN geometric graph and autoregressively decodes amino
    acid probabilities conditioned on backbone geometry and fixed residues.
    """

    CONFIG_CLASS = ProteinMPNNConfig
    DEFAULT_PRETRAINED_PRESET = "v_48_020"

    def __init__(self, config: ProteinMPNNConfig, **kwargs: Any):
        super().__init__(**kwargs)
        self.supports_masking = True
        self.config = config
        self.hidden_dim = config.hidden_dim

        self.features = ProteinFeatures(
            edge_features=config.edge_features,
            node_features=config.node_features,
            num_positional_embeddings=config.num_positional_embeddings,
            num_rbf=config.num_rbf,
            top_k=config.k_neighbors,
            max_relative_feature=config.max_relative_feature,
            augment_eps=config.augment_eps,
            name="features",
        )
        self.W_e = layers.Dense(config.hidden_dim, use_bias=True, name="W_e")
        self.W_s = layers.Embedding(
            input_dim=config.vocab_size,
            output_dim=config.hidden_dim,
            name="W_s",
        )

        self.encoder_layers = [
            EncLayer(
                num_hidden=config.hidden_dim,
                num_in=config.hidden_dim * 2,
                dropout=config.dropout,
                scale=config.scale,
                name=f"encoder_layers_{i}",
            )
            for i in range(config.num_encoder_layers)
        ]
        self.decoder_layers = [
            DecLayer(
                num_hidden=config.hidden_dim,
                num_in=config.hidden_dim * 3,
                dropout=config.dropout,
                scale=config.scale,
                name=f"decoder_layers_{i}",
            )
            for i in range(config.num_decoder_layers)
        ]
        self.W_out = layers.Dense(config.num_letters, use_bias=True, name="W_out")

    def encode(
        self,
        X,
        mask,
        residue_idx,
        chain_encoding_all,
        training: Optional[bool] = None,
    ):
        """Runs the ProteinMPNN geometric feature extractor and graph encoder."""
        E, E_idx = self.features(
            X, mask, residue_idx, chain_encoding_all, training=training
        )
        h_V = ops.zeros((ops.shape(E)[0], ops.shape(E)[1], self.hidden_dim), dtype=E.dtype)
        h_E = self.W_e(E)

        mask_attend = gather_nodes(ops.expand_dims(mask, axis=-1), E_idx)[..., 0]
        mask_attend = ops.expand_dims(mask, axis=-1) * mask_attend
        for layer in self.encoder_layers:
            h_V, h_E = layer(
                h_V,
                h_E,
                E_idx,
                mask_V=mask,
                mask_attend=mask_attend,
                training=training,
            )
        return h_V, h_E, E_idx

    def call(
        self,
        X: Any,
        S: Any = None,
        mask: Optional[Any] = None,
        chain_mask: Optional[Any] = None,
        residue_idx: Optional[Any] = None,
        chain_encoding_all: Optional[Any] = None,
        randn: Optional[Any] = None,
        decoding_order: Optional[Any] = None,
        training: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Teacher-forced forward pass returning per-residue logits and log-probabilities.

        Args:
            X: Backbone coordinates `[B, L, 4, 3]` (`[N, CA, C, O]`) or dict of inputs.
            S: Amino acid token indices `[B, L]` in ProteinMPNN alphabet (`0..20`).
            mask: Valid residue mask `[B, L]` (`1.0` valid, `0.0` missing/padding).
            chain_mask: Design mask `[B, L]` (`1.0` to design, `0.0` fixed context).
            residue_idx: Residue sequence indices `[B, L]`.
            chain_encoding_all: Chain integer IDs `[B, L]`.
            randn: Random noise `[B, L]` determining decoding order if `decoding_order` is None.
            decoding_order: Optional explicit permutation `[B, L]` of residue indices.
            training: Whether in training mode.

        Returns:
            Dictionary with `logits`, `log_probs`, and `decoding_order`.
        """
        if isinstance(X, dict):
            inp = X
            X = inp["X"]
            S = inp.get("S", S)
            mask = inp.get("mask", mask)
            chain_mask = inp.get("chain_mask", chain_mask)
            residue_idx = inp.get("residue_idx", residue_idx)
            chain_encoding_all = inp.get("chain_encoding_all", chain_encoding_all)
            randn = inp.get("randn", randn)
            decoding_order = inp.get("decoding_order", decoding_order)

        X = ops.cast(X, "float32")
        b = ops.shape(X)[0]
        seq_len = ops.shape(X)[1]

        if S is None:
            S = ops.zeros((b, seq_len), dtype="int32")
        else:
            S = ops.cast(S, "int32")
        if mask is None:
            mask = ops.ones((b, seq_len), dtype="float32")
        else:
            mask = ops.cast(mask, "float32")
        if chain_mask is None:
            chain_mask = ops.ones((b, seq_len), dtype="float32")
        else:
            chain_mask = ops.cast(chain_mask, "float32")
        if residue_idx is None:
            residue_idx = ops.broadcast_to(
                ops.arange(seq_len, dtype="int32")[None, :], (b, seq_len)
            )
        else:
            residue_idx = ops.cast(residue_idx, "int32")
        if chain_encoding_all is None:
            chain_encoding_all = ops.ones((b, seq_len), dtype="int32")
        else:
            chain_encoding_all = ops.cast(chain_encoding_all, "int32")

        h_V, h_E, E_idx = self.encode(
            X, mask, residue_idx, chain_encoding_all, training=training
        )

        h_S = self.W_s(S)
        h_ES = cat_neighbors_nodes(h_S, h_E, E_idx)

        h_EX_encoder = cat_neighbors_nodes(ops.zeros_like(h_S), h_E, E_idx)
        h_EXV_encoder = cat_neighbors_nodes(h_V, h_EX_encoder, E_idx)

        effective_chain_mask = chain_mask * mask
        if decoding_order is None:
            if randn is None:
                randn = ops.broadcast_to(
                    ops.cast(ops.arange(1, seq_len + 1), "float32")[None, :],
                    (b, seq_len),
                )
            decoding_order = ops.argsort(
                (effective_chain_mask + 0.0001) * ops.abs(ops.cast(randn, "float32")),
                axis=-1,
            )
        decoding_order = ops.cast(decoding_order, "int32")

        mask_bw, mask_fw = _build_order_masks(decoding_order, E_idx, mask)
        h_EXV_encoder_fw = mask_fw * h_EXV_encoder

        for layer in self.decoder_layers:
            h_ESV = cat_neighbors_nodes(h_V, h_ES, E_idx)
            h_ESV = mask_bw * h_ESV + h_EXV_encoder_fw
            h_V = layer(h_V, h_ESV, mask_V=mask, training=training)

        logits = self.W_out(h_V)
        log_probs = ops.log_softmax(logits, axis=-1)
        return {
            "logits": logits,
            "log_probs": log_probs,
            "decoding_order": decoding_order,
        }

    def unconditional_probs(
        self,
        X: Any,
        mask: Optional[Any] = None,
        residue_idx: Optional[Any] = None,
        chain_encoding_all: Optional[Any] = None,
    ):
        """Computes backbone-only unconditional log-probabilities `[B, L, 21]`."""
        X = ops.cast(X, "float32")
        b = ops.shape(X)[0]
        seq_len = ops.shape(X)[1]
        if mask is None:
            mask = ops.ones((b, seq_len), dtype="float32")
        else:
            mask = ops.cast(mask, "float32")
        if residue_idx is None:
            residue_idx = ops.broadcast_to(
                ops.arange(seq_len, dtype="int32")[None, :], (b, seq_len)
            )
        if chain_encoding_all is None:
            chain_encoding_all = ops.ones((b, seq_len), dtype="int32")

        h_V, h_E, E_idx = self.encode(
            X, mask, residue_idx, chain_encoding_all, training=False
        )
        h_EX_encoder = cat_neighbors_nodes(ops.zeros_like(h_V), h_E, E_idx)
        h_EXV_encoder = cat_neighbors_nodes(h_V, h_EX_encoder, E_idx)

        mask_1d = ops.reshape(mask, (b, seq_len, 1, 1))
        h_EXV_encoder_fw = mask_1d * h_EXV_encoder
        for layer in self.decoder_layers:
            h_V = layer(h_V, h_EXV_encoder_fw, mask_V=mask, training=False)

        logits = self.W_out(h_V)
        return ops.log_softmax(logits, axis=-1)

    def score_sequence(
        self,
        X: Any,
        S: Any,
        mask: Optional[Any] = None,
        chain_mask: Optional[Any] = None,
        residue_idx: Optional[Any] = None,
        chain_encoding_all: Optional[Any] = None,
        randn: Optional[Any] = None,
        decoding_order: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Scores sequence(s) against backbone `X` via negative log-likelihood."""
        out = self(
            X,
            S=S,
            mask=mask,
            chain_mask=chain_mask,
            residue_idx=residue_idx,
            chain_encoding_all=chain_encoding_all,
            randn=randn,
            decoding_order=decoding_order,
            training=False,
        )
        log_probs = out["log_probs"]  # [B, L, 21]
        s_int = ops.cast(S, "int32")
        per_res_lp = ops.take_along_axis(
            log_probs, ops.expand_dims(s_int, axis=-1), axis=-1
        )[..., 0]
        per_res_nll = -per_res_lp

        if mask is None:
            eval_mask = ops.ones_like(per_res_nll)
        else:
            eval_mask = ops.cast(mask, "float32")
        if chain_mask is not None:
            eval_mask = eval_mask * ops.cast(chain_mask, "float32")

        mean_nll = ops.sum(per_res_nll * eval_mask, axis=-1) / ops.maximum(
            ops.sum(eval_mask, axis=-1), 1e-8
        )
        return {
            "log_probs": log_probs,
            "per_residue_nll": per_res_nll,
            "score": mean_nll,
        }

    def sample(
        self,
        X: Any,
        S_true: Optional[Any] = None,
        mask: Optional[Any] = None,
        chain_mask: Optional[Any] = None,
        residue_idx: Optional[Any] = None,
        chain_encoding_all: Optional[Any] = None,
        randn: Optional[Any] = None,
        temperature: float = 0.1,
        omit_aas: str = "X",
        bias_aas: Optional[np.ndarray] = None,
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Autoregressively samples amino acid sequences conditioned on backbone `X`.

        Args:
            X: Backbone coordinates `[B, L, 4, 3]` (`[N, CA, C, O]`).
            S_true: Ground-truth token indices `[B, L]` used for fixed positions (`chain_mask == 0`).
            mask: Valid residue mask `[B, L]`.
            chain_mask: Design mask `[B, L]` (`1.0` designable, `0.0` fixed).
            residue_idx: Residue index tensor `[B, L]`.
            chain_encoding_all: Chain ID tensor `[B, L]`.
            randn: Optional random values `[B, L]` for decoding order.
            temperature: Sampling temperature (`<= 0` for greedy argmax).
            omit_aas: String of 1-letter amino acids to forbid (default `"X"`).
            bias_aas: Optional `[21]` per-amino-acid logit bias array.
            seed: Optional NumPy RNG seed for reproducible sampling.

        Returns:
            Dictionary containing `S`, `probs`, `decoding_order`, `sequences`, and `scores`.
        """
        rng = np.random.default_rng(seed)

        X = ops.cast(X, "float32")
        b = int(ops.shape(X)[0])
        n_nodes = int(ops.shape(X)[1])

        if S_true is None:
            S_true = ops.zeros((b, n_nodes), dtype="int32")
        else:
            S_true = ops.cast(S_true, "int32")
        if mask is None:
            mask = ops.ones((b, n_nodes), dtype="float32")
        else:
            mask = ops.cast(mask, "float32")
        if chain_mask is None:
            chain_mask = ops.ones((b, n_nodes), dtype="float32")
        else:
            chain_mask = ops.cast(chain_mask, "float32")
        if residue_idx is None:
            residue_idx = ops.broadcast_to(
                ops.arange(n_nodes, dtype="int32")[None, :], (b, n_nodes)
            )
        else:
            residue_idx = ops.cast(residue_idx, "int32")
        if chain_encoding_all is None:
            chain_encoding_all = ops.ones((b, n_nodes), dtype="int32")
        else:
            chain_encoding_all = ops.cast(chain_encoding_all, "int32")
        if randn is None:
            randn = ops.convert_to_tensor(
                rng.standard_normal((b, n_nodes)).astype(np.float32)
            )
        else:
            randn = ops.cast(randn, "float32")

        h_V, h_E, E_idx = self.encode(
            X, mask, residue_idx, chain_encoding_all, training=False
        )

        effective_chain_mask = chain_mask * mask
        decoding_order = ops.cast(
            ops.argsort(
                (effective_chain_mask + 0.0001) * ops.abs(randn), axis=-1
            ),
            "int32",
        )
        mask_bw, mask_fw = _build_order_masks(decoding_order, E_idx, mask)

        all_probs = ops.zeros((b, n_nodes, self.config.num_letters), dtype="float32")
        h_S = ops.zeros_like(h_V)
        S = ops.zeros((b, n_nodes), dtype="int32")
        h_V_stack = [h_V] + [ops.zeros_like(h_V) for _ in self.decoder_layers]

        omit_mask_t = ops.convert_to_tensor(build_omit_aa_mask(omit_aas))[None, :]
        if bias_aas is not None:
            bias_t = ops.convert_to_tensor(
                np.asarray(bias_aas, dtype=np.float32)[None, :]
            )
        else:
            bias_t = ops.zeros((1, self.config.num_letters), dtype="float32")

        h_EX_encoder = cat_neighbors_nodes(ops.zeros_like(h_S), h_E, E_idx)
        h_EXV_encoder = cat_neighbors_nodes(h_V, h_EX_encoder, E_idx)
        h_EXV_encoder_fw = mask_fw * h_EXV_encoder

        for t_idx in range(n_nodes):
            t = decoding_order[:, t_idx]  # [B]
            chain_mask_t = _gather_at_t(effective_chain_mask, t)  # [B, 1]
            mask_t = _gather_at_t(mask, t)  # [B, 1]

            mask_t_np = ops.convert_to_numpy(mask_t)
            if np.all(mask_t_np == 0.0):
                s_t = _gather_at_t(S_true, t)  # [B, 1]
            else:
                e_idx_t = _gather_at_t(E_idx, t)  # [B, 1, K]
                h_e_t = _gather_at_t(h_E, t)  # [B, 1, K, C]
                h_es_t = cat_neighbors_nodes(h_S, h_e_t, e_idx_t)
                h_exv_enc_t = _gather_at_t(h_EXV_encoder_fw, t)
                mask_bw_t = _gather_at_t(mask_bw, t)

                for l_idx, layer in enumerate(self.decoder_layers):
                    h_esv_dec_t = cat_neighbors_nodes(h_V_stack[l_idx], h_es_t, e_idx_t)
                    h_v_t = _gather_at_t(h_V_stack[l_idx], t)
                    h_esv_t = mask_bw_t * h_esv_dec_t + h_exv_enc_t
                    updated = layer(h_v_t, h_esv_t, mask_V=mask_t, training=False)
                    h_V_stack[l_idx + 1] = _scatter_at_t(
                        h_V_stack[l_idx + 1], t, updated
                    )

                h_v_final = _gather_at_t(h_V_stack[-1], t)[:, 0, :]  # [B, C]
                raw_logits = self.W_out(h_v_final)

                if temperature <= 0.0:
                    adj_logits = raw_logits - omit_mask_t * 1e8 + bias_t
                    probs = ops.softmax(adj_logits, axis=-1)
                    s_t_np = np.argmax(ops.convert_to_numpy(adj_logits), axis=-1).astype(
                        np.int32
                    )[:, None]
                else:
                    adj_logits = (
                        raw_logits / float(temperature)
                        - omit_mask_t * 1e8
                        + bias_t / float(temperature)
                    )
                    probs = ops.softmax(adj_logits, axis=-1)
                    probs_np = ops.convert_to_numpy(probs).astype(np.float64)
                    sampled = []
                    for bi in range(b):
                        p = probs_np[bi]
                        p = np.maximum(p, 0.0)
                        p = p / np.sum(p)
                        sampled.append(int(rng.choice(self.config.num_letters, p=p)))
                    s_t_np = np.array(sampled, dtype=np.int32)[:, None]

                s_t = ops.convert_to_tensor(s_t_np, dtype="int32")
                all_probs = _scatter_at_t(
                    all_probs,
                    t,
                    ops.expand_dims(chain_mask_t, axis=-1) * ops.expand_dims(probs, axis=1),
                )

            s_true_t = _gather_at_t(S_true, t)
            cm_bool = ops.greater(chain_mask_t, 0.5)
            s_t = ops.where(cm_bool, s_t, s_true_t)

            h_s_t = self.W_s(s_t)  # [B, 1, C]
            h_S = _scatter_at_t(h_S, t, h_s_t)
            S = _scatter_at_t(S, t, s_t)

        s_np = ops.convert_to_numpy(S)
        sequences = [decode_sequence(s_np[bi]) for bi in range(b)]

        score_out = self.score_sequence(
            X,
            S,
            mask=mask,
            chain_mask=chain_mask,
            residue_idx=residue_idx,
            chain_encoding_all=chain_encoding_all,
            decoding_order=decoding_order,
        )

        return {
            "S": S,
            "probs": all_probs,
            "decoding_order": decoding_order,
            "sequences": sequences,
            "scores": score_out["score"],
        }

    def design_from_pdb(
        self,
        pdb_str_or_path: str,
        chain_id: Optional[str] = None,
        num_samples: int = 1,
        temperature: float = 0.1,
        fixed_positions: Optional[Sequence[int]] = None,
        omit_aas: str = "X",
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        """High-level helper: parses a PDB structure and designs sequences for its backbone.

        Args:
            pdb_str_or_path: PDB file path or raw PDB string.
            chain_id: Optional chain ID to extract (defaults to first chain).
            num_samples: Number of sequences to sample in parallel.
            temperature: Sampling temperature (`0.1` is standard for ProteinMPNN).
            fixed_positions: Optional 0-based residue indices to keep fixed to native AA.
            omit_aas: 1-letter amino acids to disallow during design (default `"X"`).
            seed: Optional RNG seed.

        Returns:
            Dictionary with `native_sequence`, `sequences`, `scores`, `recovery`,
            `backbone_coords`, and `mask`.
        """
        prot = pdb_to_protein(pdb_str_or_path, chain_id=chain_id)
        bb_coords, bb_mask = extract_backbone_coords(prot)
        native_seq = protein_to_sequence(prot)
        s_true_1d = af2_aatype_to_mpnn_tokens(prot.aatype)
        seq_len = bb_coords.shape[0]

        chain_mask_1d = np.ones((seq_len,), dtype=np.float32)
        if fixed_positions is not None:
            for idx in fixed_positions:
                if 0 <= idx < seq_len:
                    chain_mask_1d[idx] = 0.0

        X = np.repeat(bb_coords[None, ...], num_samples, axis=0)
        mask = np.repeat(bb_mask[None, ...], num_samples, axis=0)
        chain_mask = np.repeat(chain_mask_1d[None, ...], num_samples, axis=0)
        S_true = np.repeat(s_true_1d[None, ...], num_samples, axis=0)
        residue_idx = np.repeat(
            prot.residue_index.astype(np.int32)[None, :], num_samples, axis=0
        )
        chain_enc = np.ones((num_samples, seq_len), dtype=np.int32)

        sample_out = self.sample(
            X=ops.convert_to_tensor(X),
            S_true=ops.convert_to_tensor(S_true),
            mask=ops.convert_to_tensor(mask),
            chain_mask=ops.convert_to_tensor(chain_mask),
            residue_idx=ops.convert_to_tensor(residue_idx),
            chain_encoding_all=ops.convert_to_tensor(chain_enc),
            temperature=temperature,
            omit_aas=omit_aas,
            seed=seed,
        )

        scores_np = ops.convert_to_numpy(sample_out["scores"])
        recoveries = [
            compute_sequence_recovery(seq, native_seq, mask=bb_mask)
            for seq in sample_out["sequences"]
        ]

        return {
            "native_sequence": native_seq,
            "sequences": sample_out["sequences"],
            "scores": scores_np,
            "recovery": recoveries,
            "backbone_coords": bb_coords,
            "mask": bb_mask,
        }

    def design_multichain_from_pdb(
        self,
        pdb_str_or_path: str,
        design_chains: Sequence[str],
        fixed_chains: Optional[Sequence[str]] = None,
        num_samples: int = 1,
        temperature: float = 0.1,
        omit_aas: str = "X",
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Multi-chain inverse folding (e.g. binder design conditioned on a fixed target chain).

        Args:
            pdb_str_or_path: Multi-chain PDB file path or raw PDB string.
            design_chains: Chain IDs to design (e.g. `["B"]`).
            fixed_chains: Optional chain IDs to hold fixed as structural/sequence context
                (defaults to all chains in the PDB not in `design_chains`).
            num_samples: Number of binder sequences to sample in parallel.
            temperature: Sampling temperature.
            omit_aas: Amino acids to disallow during sampling.
            seed: Optional RNG seed.

        Returns:
            Dictionary with `designed_chain_sequences` (per-sample dict of chain_id -> seq),
            `fixed_chain_sequences`, `full_sequences`, `scores`, `chain_ids`,
            `backbone_coords`, and `mask`.
        """
        chains_map = parse_pdb_chains(pdb_str_or_path)
        design_set = set(design_chains)
        missing = design_set - set(chains_map.keys())
        if missing:
            raise KeyError(
                f"Design chain(s) {sorted(missing)} not found in PDB. Available: {list(chains_map.keys())}"
            )

        if fixed_chains is None:
            ordered_cids = [c for c in chains_map if c not in design_set] + [
                c for c in design_chains if c in chains_map
            ]
        else:
            ordered_cids = list(fixed_chains) + [
                c for c in design_chains if c not in fixed_chains
            ]

        bb_list, mask_list, cm_list, s_list, res_idx_list, chain_enc_list = (
            [],
            [],
            [],
            [],
            [],
            [],
        )
        chain_slices: Dict[str, tuple[int, int]] = {}
        fixed_seqs: Dict[str, str] = {}
        cursor = 0
        res_offset = 0

        for c_num, cid in enumerate(ordered_cids, start=1):
            prot = chains_map[cid]
            bb, bm = extract_backbone_coords(prot)
            L_c = bb.shape[0]
            s_c = af2_aatype_to_mpnn_tokens(prot.aatype)
            is_design = cid in design_set

            bb_list.append(bb)
            mask_list.append(bm)
            cm_list.append(
                np.ones((L_c,), dtype=np.float32)
                if is_design
                else np.zeros((L_c,), dtype=np.float32)
            )
            s_list.append(s_c)
            res_idx_list.append(
                np.arange(res_offset, res_offset + L_c, dtype=np.int32)
            )
            chain_enc_list.append(np.full((L_c,), c_num, dtype=np.int32))
            chain_slices[cid] = (cursor, cursor + L_c)
            if not is_design:
                fixed_seqs[cid] = protein_to_sequence(prot)

            cursor += L_c
            res_offset += L_c + 100  # standard ProteinMPNN inter-chain offset

        bb_all = np.concatenate(bb_list, axis=0)
        mask_all = np.concatenate(mask_list, axis=0)
        cm_all = np.concatenate(cm_list, axis=0)
        s_all = np.concatenate(s_list, axis=0)
        res_idx_all = np.concatenate(res_idx_list, axis=0)
        chain_enc_all = np.concatenate(chain_enc_list, axis=0)

        sample_out = self.sample(
            X=ops.convert_to_tensor(np.repeat(bb_all[None, ...], num_samples, axis=0)),
            S_true=ops.convert_to_tensor(np.repeat(s_all[None, ...], num_samples, axis=0)),
            mask=ops.convert_to_tensor(np.repeat(mask_all[None, ...], num_samples, axis=0)),
            chain_mask=ops.convert_to_tensor(np.repeat(cm_all[None, ...], num_samples, axis=0)),
            residue_idx=ops.convert_to_tensor(np.repeat(res_idx_all[None, ...], num_samples, axis=0)),
            chain_encoding_all=ops.convert_to_tensor(
                np.repeat(chain_enc_all[None, ...], num_samples, axis=0)
            ),
            temperature=temperature,
            omit_aas=omit_aas,
            seed=seed,
        )

        designed_chain_seqs = []
        for full_seq in sample_out["sequences"]:
            per_chain = {}
            for cid in design_chains:
                st, en = chain_slices[cid]
                per_chain[cid] = full_seq[st:en]
            designed_chain_seqs.append(per_chain)

        return {
            "designed_chain_sequences": designed_chain_seqs,
            "fixed_chain_sequences": fixed_seqs,
            "full_sequences": sample_out["sequences"],
            "scores": ops.convert_to_numpy(sample_out["scores"]),
            "chain_slices": chain_slices,
            "backbone_coords": bb_all,
            "mask": mask_all,
        }

    def get_config(self) -> Dict[str, Any]:
        cfg = super().get_config()
        cfg.update({"config": self.config.to_dict()})
        return cfg

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "ProteinMPNNModel":
        cfg_dict = config.pop("config")
        mpnn_cfg = ProteinMPNNConfig.from_dict(cfg_dict)
        model = cls(config=mpnn_cfg, **config)
        # Warm up sublayers so Keras can restore weights from `.keras` archives
        dummy_len = max(4, min(mpnn_cfg.k_neighbors, 8))
        _ = model(
            ops.zeros((1, dummy_len, 4, 3), dtype="float32"),
            S=ops.zeros((1, dummy_len), dtype="int32"),
            training=False,
        )
        return model


__all__ = ["ProteinMPNNModel"]
