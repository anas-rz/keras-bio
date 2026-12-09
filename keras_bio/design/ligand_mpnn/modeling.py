"""LigandMPNN atomic-context inverse folding model in Keras 3.

Designs protein sequences conditioned simultaneously on 3D protein backbones
(`N, CA, C, O`) AND non-protein atomic context (enzyme substrates, small-molecule
ligands, cofactors, nucleic acids, and metal ions) loaded from either **mmCIF**
or **PDB** structures. Runs natively across TensorFlow, PyTorch, and JAX.
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple

import keras
from keras import layers, ops
import numpy as np

from keras_bio.design.ligand_mpnn.config import LigandMPNNConfig
from keras_bio.hub import KerasBioHubMixin
from keras_bio.design.ligand_mpnn.layers import (
    DecLayerJ,
    ProteinFeaturesLigand,
    select_ligand_context_for_backbone,
)
from keras_bio.design.protein_mpnn.alphabet import (
    af2_aatype_to_mpnn_tokens,
    build_omit_aa_mask,
    decode_sequence,
)
from keras_bio.design.protein_mpnn.layers import (
    DecLayer,
    EncLayer,
    cat_neighbors_nodes,
    gather_nodes,
)
from keras_bio.structure.io import (
    LigandContext,
    extract_backbone_coords,
    parse_structure_with_ligands,
)


@keras.saving.register_keras_serializable(package="keras_bio")
class LigandMPNNModel(KerasBioHubMixin, keras.Model):
    """LigandMPNN encoder-decoder inverse folding model (Dauparas et al., 2025).

    Args:
        config: Optional `LigandMPNNConfig`. Defaults to `ligandmpnn_v_32_010_25`
            architecture (`k_neighbors=32`, `atom_context_num=25`, `hidden_dim=128`).
    """

    CONFIG_CLASS = LigandMPNNConfig
    DEFAULT_PRETRAINED_PRESET = "ligandmpnn_v_32_010_25"

    def __init__(self, config: Optional[LigandMPNNConfig] = None, **kwargs: Any):
        if config is None:
            valid = set(LigandMPNNConfig.__dataclass_fields__.keys())
            cfg_kw = {k: kwargs.pop(k) for k in list(kwargs.keys()) if k in valid}
            config = LigandMPNNConfig(**cfg_kw) if cfg_kw else LigandMPNNConfig()
        super().__init__(**kwargs)
        self.config = config

        h = config.hidden_dim
        self.features = ProteinFeaturesLigand(
            edge_features=config.edge_features,
            node_features=config.node_features,
            num_positional_embeddings=config.num_positional_embeddings,
            num_rbf=config.num_rbf,
            top_k=config.k_neighbors,
            max_relative_feature=config.max_relative_feature,
            augment_eps=config.augment_eps,
            atom_context_num=config.atom_context_num,
            name="features",
        )

        self.W_e = layers.Dense(h, use_bias=True, name="W_e")
        self.W_s = layers.Embedding(config.vocab, h, name="W_s")
        self.W_v = layers.Dense(h, use_bias=True, name="W_v")
        self.W_c = layers.Dense(h, use_bias=True, name="W_c")
        self.W_nodes_y = layers.Dense(h, use_bias=True, name="W_nodes_y")
        self.W_edges_y = layers.Dense(h, use_bias=True, name="W_edges_y")
        self.V_C = layers.Dense(h, use_bias=False, name="V_C")
        self.V_C_norm = layers.LayerNormalization(axis=-1, epsilon=1e-5, name="V_C_norm")
        self.dropout = layers.Dropout(config.dropout, name="dropout")

        self.encoder_layers = [
            EncLayer(h, h * 2, dropout=config.dropout, scale=config.scale, name=f"encoder_layer_{i}")
            for i in range(config.num_encoder_layers)
        ]
        self.y_context_encoder_layers = [
            DecLayerJ(h, h, dropout=config.dropout, scale=config.scale, name=f"y_context_encoder_layer_{i}")
            for i in range(config.num_context_layers)
        ]
        self.context_encoder_layers = [
            DecLayer(h, h * 2, dropout=config.dropout, scale=config.scale, name=f"context_encoder_layer_{i}")
            for i in range(config.num_context_layers)
        ]
        self.decoder_layers = [
            DecLayer(h, h * 3, dropout=config.dropout, scale=config.scale, name=f"decoder_layer_{i}")
            for i in range(config.num_decoder_layers)
        ]
        self.W_out = layers.Dense(config.num_letters, use_bias=True, name="W_out")

    def build(self, input_shape: Any = None) -> None:
        if self.built:
            return
        L_dummy = max(4, min(8, self.config.k_neighbors))
        M = self.config.atom_context_num
        dummy = {
            "X": ops.zeros((1, L_dummy, 4, 3), dtype="float32"),
            "S": ops.zeros((1, L_dummy), dtype="int32"),
            "mask": ops.ones((1, L_dummy), dtype="float32"),
            "chain_M": ops.ones((1, L_dummy), dtype="float32"),
            "residue_idx": ops.arange(L_dummy, dtype="int32")[None, :],
            "chain_encoding_all": ops.ones((1, L_dummy), dtype="int32"),
            "Y": ops.zeros((1, L_dummy, M, 3), dtype="float32"),
            "Y_t": ops.zeros((1, L_dummy, M), dtype="int32"),
            "Y_m": ops.zeros((1, L_dummy, M), dtype="float32"),
            "randn": ops.zeros((1, L_dummy), dtype="float32"),
        }
        self.call(dummy, training=False)
        self.built = True

    def get_build_config(self) -> Dict[str, Any]:
        return {"input_shape": None}

    def build_from_config(self, config: Dict[str, Any]) -> None:
        self.build(config.get("input_shape"))

    def encode(
        self,
        inputs: Dict[str, keras.KerasTensor],
        training: Optional[bool] = None,
    ) -> Tuple[keras.KerasTensor, keras.KerasTensor, keras.KerasTensor]:
        """Encodes protein backbone + nearest ligand/cofactor/metal atoms into `(h_V, h_E, E_idx)`."""
        X = ops.cast(inputs["X"], "float32")
        mask = ops.cast(inputs["mask"], "float32")
        residue_idx = ops.cast(inputs["residue_idx"], "int32")
        chain_labels = ops.cast(inputs["chain_encoding_all"], "int32")
        Y = ops.cast(inputs["Y"], "float32")
        Y_t = ops.cast(inputs["Y_t"], "int32")
        Y_m = ops.cast(inputs["Y_m"], "float32")

        V, E, E_idx, Y_nodes, Y_edges, Y_m = self.features(
            X, mask, residue_idx, chain_labels, Y, Y_t, Y_m, training=training
        )
        h_V = ops.zeros((ops.shape(E)[0], ops.shape(E)[1], self.config.hidden_dim), dtype=E.dtype)
        h_E = self.W_e(E)
        h_E_context = self.W_v(V)

        mask_attend = gather_nodes(ops.expand_dims(mask, axis=-1), E_idx)[..., 0]
        mask_attend = ops.expand_dims(mask, axis=-1) * mask_attend
        for layer in self.encoder_layers:
            h_V, h_E = layer(h_V, h_E, E_idx, mask_V=mask, mask_attend=mask_attend, training=training)

        h_V_C = self.W_c(h_V)
        Y_m_edges = ops.expand_dims(Y_m, axis=3) * ops.expand_dims(Y_m, axis=2)
        Y_nodes = self.W_nodes_y(Y_nodes)
        Y_edges = self.W_edges_y(Y_edges)
        for i in range(len(self.context_encoder_layers)):
            Y_nodes = self.y_context_encoder_layers[i](
                Y_nodes, Y_edges, mask_V=Y_m, mask_attend=Y_m_edges, training=training
            )
            h_E_context_cat = ops.concatenate([h_E_context, Y_nodes], axis=-1)
            h_V_C = self.context_encoder_layers[i](
                h_V_C, h_E_context_cat, mask_V=mask, mask_attend=Y_m, training=training
            )

        h_V_C = self.V_C(h_V_C)
        h_V = h_V + self.V_C_norm(self.dropout(h_V_C, training=training))
        return h_V, h_E, E_idx

    def _compute_decoding_order_masks(
        self,
        chain_M: keras.KerasTensor,
        mask: keras.KerasTensor,
        randn: keras.KerasTensor,
        E_idx: keras.KerasTensor,
    ) -> Tuple[keras.KerasTensor, keras.KerasTensor, keras.KerasTensor]:
        L = ops.shape(mask)[1]
        chain_mask = mask * chain_M
        decoding_order = ops.argsort((chain_mask + 0.0001) * ops.abs(randn), axis=-1)
        perm_rev = ops.one_hot(decoding_order, L, dtype="float32")
        strict_lower = 1.0 - ops.triu(ops.ones((L, L), dtype="float32"))
        order_mask_bw = ops.einsum("ij,biq,bjp->bqp", strict_lower, perm_rev, perm_rev)
        mask_attend = ops.expand_dims(ops.take_along_axis(order_mask_bw, E_idx, axis=2), axis=-1)
        mask_1d = ops.reshape(mask, (ops.shape(mask)[0], L, 1, 1))
        return decoding_order, mask_1d * mask_attend, mask_1d * (1.0 - mask_attend)

    def call(
        self,
        inputs: Dict[str, keras.KerasTensor],
        training: Optional[bool] = None,
    ) -> Dict[str, keras.KerasTensor]:
        """Teacher-forced conditional log-probability forward pass for scoring/training."""
        S = ops.cast(inputs["S"], "int32")
        mask = ops.cast(inputs["mask"], "float32")
        chain_M = ops.cast(inputs.get("chain_M", mask), "float32")
        randn = inputs.get("randn", None)
        if randn is None:
            randn = ops.ones_like(mask, dtype="float32")
        else:
            randn = ops.cast(randn, "float32")

        h_V, h_E, E_idx = self.encode(inputs, training=training)
        h_S = self.W_s(S)
        h_ES = cat_neighbors_nodes(h_S, h_E, E_idx)
        h_EX_enc = cat_neighbors_nodes(ops.zeros_like(h_S), h_E, E_idx)
        h_EXV_enc = cat_neighbors_nodes(h_V, h_EX_enc, E_idx)

        decoding_order, mask_bw, mask_fw = self._compute_decoding_order_masks(
            chain_M, mask, randn, E_idx
        )
        h_EXV_enc_fw = mask_fw * h_EXV_enc
        for layer in self.decoder_layers:
            h_ESV = cat_neighbors_nodes(h_V, h_ES, E_idx)
            h_ESV = mask_bw * h_ESV + h_EXV_enc_fw
            h_V = layer(h_V, h_ESV, mask_V=mask, training=training)

        logits = self.W_out(h_V)
        log_probs = ops.log_softmax(logits, axis=-1)
        return {
            "logits": logits,
            "log_probs": log_probs,
            "decoding_order": decoding_order,
        }

    def sample(
        self,
        inputs: Dict[str, Any],
        temperature: float = 0.1,
        omit_AAs: Optional[Sequence[str]] = None,
        seed: Optional[int] = None,
    ) -> Dict[str, np.ndarray]:
        """Autoregressively samples ligand-conditioned protein sequences."""
        if not self.built:
            self.build()
        rng = np.random.default_rng(seed)
        X = np.asarray(inputs["X"], dtype=np.float32)
        B, L = X.shape[0], X.shape[1]
        S_true = np.asarray(inputs.get("S", np.full((B, L), 20, dtype=np.int32)), dtype=np.int32)
        mask_np = np.asarray(inputs["mask"], dtype=np.float32)
        chain_M_np = np.asarray(inputs.get("chain_M", mask_np), dtype=np.float32)
        randn_np = (
            np.asarray(inputs["randn"], dtype=np.float32)
            if "randn" in inputs and inputs["randn"] is not None
            else rng.standard_normal((B, L)).astype(np.float32)
        )
        if omit_AAs:
            omit_str = omit_AAs if isinstance(omit_AAs, str) else "".join(omit_AAs)
            omit_mask = build_omit_aa_mask(omit_str)
        else:
            omit_mask = np.zeros((21,), dtype=np.float32)

        h_V, h_E, E_idx = self.encode(inputs, training=False)
        decoding_order, mask_bw, mask_fw = self._compute_decoding_order_masks(
            ops.convert_to_tensor(chain_M_np),
            ops.convert_to_tensor(mask_np),
            ops.convert_to_tensor(randn_np),
            E_idx,
        )

        decoding_order_np = ops.convert_to_numpy(decoding_order).astype(np.int32)
        E_idx_np = ops.convert_to_numpy(E_idx).astype(np.int32)
        h_V_np = ops.convert_to_numpy(h_V)
        h_E_np = ops.convert_to_numpy(h_E)
        mask_bw_np = ops.convert_to_numpy(mask_bw)
        mask_fw_np = ops.convert_to_numpy(mask_fw)
        w_s_table = ops.convert_to_numpy(self.W_s.embeddings)

        K = E_idx_np.shape[2]
        D = self.config.hidden_dim
        h_S_np = np.zeros((B, L, D), dtype=np.float32)
        S_out = np.full((B, L), 20, dtype=np.int32)
        all_probs = np.zeros((B, L, 20), dtype=np.float32)
        all_log_probs = np.zeros((B, L, 21), dtype=np.float32)
        h_V_stack = [h_V_np.copy()] + [
            np.zeros((B, L, D), dtype=np.float32) for _ in self.decoder_layers
        ]

        # Precompute encoder forward context h_EXV_enc_fw: [B, L, K, 3*D]
        h_EXV_enc_fw = np.zeros((B, L, K, 3 * D), dtype=np.float32)
        for b_idx in range(B):
            nbr_v = h_V_np[b_idx][E_idx_np[b_idx]]  # [L, K, D]
            h_EXV_enc_fw[b_idx] = mask_fw_np[b_idx] * np.concatenate(
                [h_E_np[b_idx], np.zeros_like(nbr_v), nbr_v], axis=-1
            )

        b_arange = np.arange(B)
        for step in range(L):
            t = decoding_order_np[:, step]  # [B]
            e_idx_t = E_idx_np[b_arange, t]  # [B, K]
            h_e_t = h_E_np[b_arange, t]  # [B, K, D]
            nbr_s_t = np.stack([h_S_np[b_idx, e_idx_t[b_idx]] for b_idx in range(B)], axis=0)
            h_es_t = np.concatenate([h_e_t, nbr_s_t], axis=-1)[:, None, :, :]  # [B, 1, K, 2D]
            h_exv_fw_t = h_EXV_enc_fw[b_arange, t][:, None, :, :]  # [B, 1, K, 3D]
            m_bw_t = mask_bw_np[b_arange, t][:, None, :, :]  # [B, 1, K, 1]
            mask_t = mask_np[b_arange, t][:, None]  # [B, 1]

            for l_idx, layer in enumerate(self.decoder_layers):
                nbr_v_t = np.stack(
                    [h_V_stack[l_idx][b_idx, e_idx_t[b_idx]] for b_idx in range(B)], axis=0
                )[:, None, :, :]
                h_esv_dec_t = np.concatenate([h_es_t, nbr_v_t], axis=-1)
                h_esv_t = m_bw_t * h_esv_dec_t + h_exv_fw_t
                h_v_t = h_V_stack[l_idx][b_arange, t][:, None, :]
                updated = ops.convert_to_numpy(
                    layer(
                        ops.convert_to_tensor(h_v_t),
                        ops.convert_to_tensor(h_esv_t),
                        mask_V=ops.convert_to_tensor(mask_t),
                        training=False,
                    )
                )
                h_V_stack[l_idx + 1][b_arange, t] = updated[:, 0, :]

            h_final_t = h_V_stack[-1][b_arange, t]
            logits_t = ops.convert_to_numpy(self.W_out(ops.convert_to_tensor(h_final_t)))
            lse = np.log(np.sum(np.exp(logits_t - np.max(logits_t, axis=-1, keepdims=True)), axis=-1, keepdims=True)) + np.max(logits_t, axis=-1, keepdims=True)
            log_probs_t = logits_t - lse

            scaled = (logits_t - 1e8 * omit_mask[None, :]) / max(float(temperature), 1e-5)
            scaled_20 = scaled[:, :20] - np.max(scaled[:, :20], axis=-1, keepdims=True)
            probs_20 = np.exp(scaled_20)
            probs_20 = probs_20 / np.maximum(np.sum(probs_20, axis=-1, keepdims=True), 1e-12)

            sampled = np.array(
                [rng.choice(20, p=probs_20[b_idx]) for b_idx in range(B)], dtype=np.int32
            )
            cm_t = (chain_M_np[b_arange, t] * mask_np[b_arange, t]) > 0.5
            s_t = np.where(cm_t, sampled, S_true[b_arange, t])

            S_out[b_arange, t] = s_t
            h_S_np[b_arange, t] = w_s_table[s_t]
            all_probs[b_arange, t] = probs_20
            all_log_probs[b_arange, t] = log_probs_t

        return {
            "S": S_out,
            "probs": all_probs,
            "log_probs": all_log_probs,
            "decoding_order": decoding_order_np,
        }

    def design_from_structure(
        self,
        structure_str_or_path: str,
        chain_ids: Optional[Sequence[str]] = None,
        design_chains: Optional[Sequence[str]] = None,
        fixed_positions: Optional[Sequence[int]] = None,
        num_samples: int = 4,
        temperature: float = 0.1,
        omit_AAs: Optional[Sequence[str]] = ("X",),
        seed: Optional[int] = 42,
    ) -> Dict[str, Any]:
        """Designs ligand-aware protein sequences directly from a `.cif`/`.mmcif` or `.pdb` file.

        Automatically extracts BOTH protein backbone chains AND non-polymer
        ligands, substrates, cofactors, and metal ions (`HETATM`).
        """
        chains_dict, ligands = parse_structure_with_ligands(structure_str_or_path)
        selected_cids = list(chain_ids) if chain_ids is not None else list(chains_dict.keys())
        design_set = set(design_chains) if design_chains is not None else set(selected_cids)

        X_parts, mask_parts, ridx_parts, cid_parts, cm_parts, s_parts = [], [], [], [], [], []
        offset = 0
        for c_num, cid in enumerate(selected_cids, start=1):
            prot = chains_dict[cid]
            coords, m = extract_backbone_coords(prot)
            L_c = coords.shape[0]
            X_parts.append(coords)
            mask_parts.append(m)
            ridx_parts.append(prot.residue_index.astype(np.int32) + offset)
            cid_parts.append(np.full((L_c,), c_num, dtype=np.int32))
            cm_parts.append(
                np.ones((L_c,), dtype=np.float32)
                if cid in design_set
                else np.zeros((L_c,), dtype=np.float32)
            )
            s_parts.append(af2_aatype_to_mpnn_tokens(prot.aatype))
            offset += int(np.max(prot.residue_index)) + 100

        X_cat = np.concatenate(X_parts, axis=0)
        mask_cat = np.concatenate(mask_parts, axis=0)
        ridx_cat = np.concatenate(ridx_parts, axis=0)
        cid_cat = np.concatenate(cid_parts, axis=0)
        cm_cat = np.concatenate(cm_parts, axis=0)
        s_cat = np.concatenate(s_parts, axis=0)

        if fixed_positions:
            for pos in fixed_positions:
                if 0 <= int(pos) < len(cm_cat):
                    cm_cat[int(pos)] = 0.0

        Y_single, Y_t_single, Y_m_single = select_ligand_context_for_backbone(
            X_cat,
            ligands.coords,
            ligands.atomic_numbers,
            atom_context_num=self.config.atom_context_num,
        )

        B = int(num_samples)
        batch_inputs = {
            "X": np.repeat(X_cat[None, ...], B, axis=0),
            "S": np.repeat(s_cat[None, ...], B, axis=0),
            "mask": np.repeat(mask_cat[None, ...], B, axis=0),
            "chain_M": np.repeat(cm_cat[None, ...], B, axis=0),
            "residue_idx": np.repeat(ridx_cat[None, ...], B, axis=0),
            "chain_encoding_all": np.repeat(cid_cat[None, ...], B, axis=0),
            "Y": np.repeat(Y_single[None, ...], B, axis=0),
            "Y_t": np.repeat(Y_t_single[None, ...], B, axis=0),
            "Y_m": np.repeat(Y_m_single[None, ...], B, axis=0),
        }

        sampled = self.sample(
            batch_inputs, temperature=temperature, omit_AAs=omit_AAs, seed=seed
        )
        native_seq = decode_sequence(s_cat)
        sequences = [decode_sequence(sampled["S"][i]) for i in range(B)]

        # Negative mean log-likelihood over designed positions
        design_mask = (cm_cat * mask_cat) > 0.5
        scores: List[float] = []
        recoveries: List[float] = []
        for i in range(B):
            toks = sampled["S"][i]
            lp = sampled["log_probs"][i, np.arange(len(toks)), toks]
            nll = float(-np.mean(lp[design_mask])) if np.any(design_mask) else 0.0
            rec = (
                float(np.mean(toks[design_mask] == s_cat[design_mask]))
                if np.any(design_mask)
                else 1.0
            )
            scores.append(nll)
            recoveries.append(rec)

        return {
            "sequences": sequences,
            "native_sequence": native_seq,
            "scores": scores,
            "sequence_recovery": recoveries,
            "num_ligand_atoms": ligands.num_atoms,
            "ligand_res_names": sorted(set(ligands.res_names)),
            "sampled_tokens": sampled["S"],
        }

    @classmethod
    def from_pt(
        cls,
        path_or_preset: str = "ligandmpnn_v_32_010_25",
        **kwargs: Any,
    ) -> "LigandMPNNModel":
        """Loads an official `dauparas/LigandMPNN` `.pt` checkpoint (local path or preset name)."""
        from keras_bio.design.ligand_mpnn.convert import load_ligand_mpnn_from_pt

        return load_ligand_mpnn_from_pt(path_or_preset, **kwargs)

    def get_config(self) -> Dict[str, Any]:
        cfg = super().get_config()
        cfg.update({"config": self.config.to_dict()})
        return cfg

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "LigandMPNNModel":
        return cls(config=LigandMPNNConfig.from_dict(config.pop("config")), **config)
