"""SE(3) Frame Diffusion model for de novo protein backbone generation in Keras 3.

Supports unconditional de novo backbone generation, motif scaffolding via
`fixed_mask`, self-conditioning, multi-backend training loss (`compute_loss`),
PDB export (poly-Ala backbones ready for ProteinMPNN), and `.keras` serialization.
"""

from typing import Any, Dict, Optional

import keras
from keras import ops
import numpy as np

from keras_bio.design.frame_diffusion.config import FrameDiffusionConfig
from keras_bio.hub import KerasBioHubMixin
from keras_bio.design.frame_diffusion.layers import (
    FrameEdgeEmbedder,
    FrameNodeEmbedder,
    IPADiffusionBlock,
)
from keras_bio.design.frame_diffusion.so3_utils import (
    SE3NoiseSchedule,
    exp_so3,
    log_so3,
    rigids_to_backbone,
    sample_igso3_rotvec,
)
from keras_bio.structure.esmfold.geometry import Rigid, Rotation
from keras_bio.structure.io import BACKBONE_ATOM_INDICES, ProteinStructure, protein_to_pdb


@keras.saving.register_keras_serializable(package="keras_bio")
class SE3FrameDiffusionModel(KerasBioHubMixin, keras.Model):
    """FrameDiff-style SE(3) diffusion network predicting denoised protein backbone frames."""

    CONFIG_CLASS = FrameDiffusionConfig
    DEFAULT_PRETRAINED_PRESET = None

    def __init__(self, config: FrameDiffusionConfig, **kwargs: Any):
        super().__init__(**kwargs)
        self.supports_masking = True
        self._allow_non_tensor_positional_args = True
        self.config = config
        self.schedule = SE3NoiseSchedule(
            min_beta=config.min_beta,
            max_beta=config.max_beta,
            min_sigma_rot=config.min_sigma_rot,
            max_sigma_rot=config.max_sigma_rot,
            coord_scale=config.coord_scale,
        )

        self.node_embedder = FrameNodeEmbedder(config.node_dim, name="node_embedder")
        self.edge_embedder = FrameEdgeEmbedder(
            node_dim=config.node_dim,
            edge_dim=config.edge_dim,
            num_rbf=config.num_rbf,
            max_rel_pos=config.max_rel_pos,
            name="edge_embedder",
        )
        self.blocks = [
            IPADiffusionBlock(config, name=f"block_{i}")
            for i in range(config.num_blocks)
        ]

    def call(
        self,
        inputs: Any,
        t: Optional[Any] = None,
        mask: Optional[Any] = None,
        self_cond_ca: Optional[Any] = None,
        fixed_mask: Optional[Any] = None,
        training: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Predicts clean SE(3) frames and `[N, CA, C, O]` backbone coordinates from noisy frames.

        Args:
            inputs: Either a `Rigid` object or a dict `{"rot_mats": [B,L,3,3], "trans": [B,L,3], ...}`.
            t: Diffusion timestep `[B]` in `[0, 1]`.
            mask: Valid residue mask `[B, L]`.
            self_cond_ca: Optional previous-step predicted C-alpha coordinates `[B, L, 3]` (Angstroms).
            fixed_mask: Optional `[B, L]` binary mask (`1.0` for fixed motif residues).
            training: Training mode flag.

        Returns:
            Dictionary with `pred_rot_mats`, `pred_trans` (Angstroms), `pred_backbone`
            (`[B, L, 4, 3]`), `node_emb`, and `edge_emb`.
        """
        if isinstance(inputs, dict):
            rot_mats = ops.cast(inputs["rot_mats"], "float32")
            trans = ops.cast(inputs["trans"], "float32")
            t = inputs.get("t", t)
            mask = inputs.get("mask", mask)
            self_cond_ca = inputs.get("self_cond_ca", self_cond_ca)
            fixed_mask = inputs.get("fixed_mask", fixed_mask)
        elif isinstance(inputs, Rigid):
            rot_mats = ops.cast(inputs.get_rots().get_rot_mats(), "float32")
            trans = ops.cast(inputs.get_trans(), "float32")
        else:
            raise TypeError(
                f"Expected `Rigid` or dict with `rot_mats`/`trans`, got {type(inputs)}."
            )

        b = ops.shape(trans)[0]
        seq_len = ops.shape(trans)[1]
        if t is None:
            t = ops.full((b,), 0.5, dtype="float32")
        else:
            t = ops.cast(t, "float32")
        if mask is None:
            mask = ops.ones((b, seq_len), dtype="float32")
        else:
            mask = ops.cast(mask, "float32")

        seq_idx = ops.broadcast_to(
            ops.arange(seq_len, dtype="int32")[None, :], (b, seq_len)
        )

        # Node and edge embeddings use Angstrom C-alpha coordinates
        s = self.node_embedder(seq_idx, t, fixed_mask=fixed_mask)
        z = self.edge_embedder(s, trans, seq_idx, self_cond_ca=self_cond_ca)

        # IPA operates in scaled coordinates (Angstroms / coord_scale)
        scale = self.config.coord_scale
        rigids = Rigid(Rotation(rot_mats=rot_mats), trans / scale)

        for block in self.blocks:
            s, z, rigids = block(
                s, z, rigids, mask, fixed_mask=fixed_mask, training=training
            )

        pred_rot_mats = rigids.get_rots().get_rot_mats()
        pred_trans = rigids.get_trans() * scale
        pred_rigids = Rigid(Rotation(rot_mats=pred_rot_mats), pred_trans)
        pred_backbone = rigids_to_backbone(pred_rigids)

        return {
            "pred_rot_mats": pred_rot_mats,
            "pred_trans": pred_trans,
            "pred_backbone": pred_backbone,
            "node_emb": s,
            "edge_emb": z,
        }

    def forward_diffuse(
        self,
        rigids_0: Rigid,
        t: Any,
        mask: Optional[Any] = None,
        fixed_mask: Optional[Any] = None,
        seed: Optional[int] = None,
    ) -> Rigid:
        """Forward SE(3) diffusion: corrupts clean frames `rigids_0` to noise level `t`."""
        rng = np.random.default_rng(seed)
        rot_0 = ops.cast(rigids_0.get_rots().get_rot_mats(), "float32")
        trans_0 = ops.cast(rigids_0.get_trans(), "float32")
        b = int(ops.shape(trans_0)[0])
        seq_len = int(ops.shape(trans_0)[1])

        t_arr = ops.convert_to_numpy(ops.cast(t, "float32")).reshape(-1)
        if t_arr.shape[0] == 1 and b > 1:
            t_arr = np.repeat(t_arr, b)

        # 1. R^3 VP-SDE translation diffusion (in scaled coordinate space)
        scale = self.config.coord_scale
        alpha_bar = ops.convert_to_numpy(self.schedule.trans_alpha_bar(t_arr))
        sig_trans = ops.convert_to_numpy(self.schedule.trans_sigma(t_arr))
        eps_trans = rng.standard_normal((b, seq_len, 3)).astype(np.float32)

        sqrt_ab = ops.convert_to_tensor(np.sqrt(alpha_bar)[:, None, None], dtype="float32")
        sig_tr_t = ops.convert_to_tensor(sig_trans[:, None, None], dtype="float32")
        trans_t = (
            sqrt_ab * (trans_0 / scale) + sig_tr_t * ops.convert_to_tensor(eps_trans)
        ) * scale

        # 2. SO(3) IGSO(3) rotation diffusion
        sig_rot = ops.convert_to_numpy(self.schedule.rot_sigma(t_arr))
        rot_vecs = np.stack(
            [sample_igso3_rotvec((seq_len,), float(sig_rot[bi]), rng=rng) for bi in range(b)],
            axis=0,
        )
        delta_rot = exp_so3(ops.convert_to_tensor(rot_vecs, dtype="float32"))
        rot_t = ops.matmul(rot_0, delta_rot)

        # Preserve fixed motif positions
        if fixed_mask is not None:
            fm = ops.cast(fixed_mask, "float32")
            fm_tr = ops.expand_dims(fm, axis=-1)
            fm_rot = ops.expand_dims(fm_tr, axis=-1)
            trans_t = ops.where(fm_tr > 0.5, trans_0, trans_t)
            rot_t = ops.where(fm_rot > 0.5, rot_0, rot_t)

        if mask is not None:
            m_tr = ops.expand_dims(ops.cast(mask, "float32"), axis=-1)
            trans_t = trans_t * m_tr

        return Rigid(Rotation(rot_mats=rot_t), trans_t)

    def compute_loss(
        self,
        rigids_0: Rigid,
        mask: Optional[Any] = None,
        fixed_mask: Optional[Any] = None,
        t: Optional[Any] = None,
        seed: Optional[int] = None,
        training: bool = True,
    ) -> Dict[str, Any]:
        """Computes multi-backend differentiable SE(3) denoising loss.

        Combines translation MSE (scaled), SO(3) rotation matrix Frobenius loss,
        and auxiliary `[N, CA, C, O]` backbone atom MSE loss.
        """
        rot_0 = ops.cast(rigids_0.get_rots().get_rot_mats(), "float32")
        trans_0 = ops.cast(rigids_0.get_trans(), "float32")
        b = int(ops.shape(trans_0)[0])
        seq_len = int(ops.shape(trans_0)[1])

        if mask is None:
            mask = ops.ones((b, seq_len), dtype="float32")
        else:
            mask = ops.cast(mask, "float32")

        rng = np.random.default_rng(seed)
        if t is None:
            t_np = rng.uniform(0.02, 1.0, size=(b,)).astype(np.float32)
            t = ops.convert_to_tensor(t_np, dtype="float32")

        rigids_t = self.forward_diffuse(
            rigids_0, t, mask=mask, fixed_mask=fixed_mask, seed=seed
        )
        out = self(
            rigids_t,
            t=t,
            mask=mask,
            fixed_mask=fixed_mask,
            training=training,
        )

        eval_mask = mask
        if fixed_mask is not None:
            eval_mask = eval_mask * (1.0 - ops.cast(fixed_mask, "float32"))
        denom = ops.maximum(ops.sum(eval_mask), 1.0)

        scale = self.config.coord_scale
        trans_err = ops.sum(
            ops.square((out["pred_trans"] - trans_0) / scale), axis=-1
        )
        trans_loss = ops.sum(trans_err * eval_mask) / denom

        rot_err = ops.sum(ops.square(out["pred_rot_mats"] - rot_0), axis=(-2, -1))
        rot_loss = ops.sum(rot_err * eval_mask) / denom

        bb_0 = rigids_to_backbone(rigids_0)
        bb_err = ops.mean(
            ops.sum(ops.square((out["pred_backbone"] - bb_0) / scale), axis=-1),
            axis=-1,
        )
        bb_loss = ops.sum(bb_err * eval_mask) / denom

        total_loss = trans_loss + rot_loss + 0.25 * bb_loss
        return {
            "loss": total_loss,
            "trans_loss": trans_loss,
            "rot_loss": rot_loss,
            "backbone_loss": bb_loss,
        }

    def sample(
        self,
        length: int,
        num_samples: int = 1,
        num_steps: int = 20,
        motif_rigids: Optional[Rigid] = None,
        fixed_mask: Optional[Any] = None,
        self_conditioning: bool = True,
        noise_scale: float = 0.5,
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Generates novel 3D protein backbones via reverse SE(3) diffusion (`t: 1 -> 0`).

        Args:
            length: Number of residues `L`.
            num_samples: Number of backbones to generate in parallel.
            num_steps: Number of reverse diffusion integration steps.
            motif_rigids: Optional `Rigid` (`[B, L]`) containing fixed motif coordinates.
            fixed_mask: Optional `[B, L]` binary mask (`1.0` where motif is fixed).
            self_conditioning: Feed previous predicted C-alpha coordinates as self-conditioning.
            noise_scale: Stochasticity scale for reverse Langevin noise (`0.0` for ODE).
            seed: Optional NumPy RNG seed.

        Returns:
            Dictionary with `backbone_coords` (`[B, L, 4, 3]`), `rot_mats`, `trans`,
            `pdbs` (list of poly-Ala PDB strings), and `rigids`.
        """
        rng = np.random.default_rng(seed)
        scale = self.config.coord_scale
        mask = ops.ones((num_samples, length), dtype="float32")

        # Initialize from prior: N(0, scale^2 I) translations & uniform SO(3) rotations
        trans_np = (rng.standard_normal((num_samples, length, 3)) * scale).astype(
            np.float32
        )
        rot_vecs = sample_igso3_rotvec(
            (num_samples, length), sigma=self.config.max_sigma_rot, rng=rng
        )
        rot_t = exp_so3(ops.convert_to_tensor(rot_vecs, dtype="float32"))
        trans_t = ops.convert_to_tensor(trans_np, dtype="float32")

        if motif_rigids is not None and fixed_mask is not None:
            fm = ops.cast(fixed_mask, "float32")
            fm_tr = ops.expand_dims(fm, axis=-1)
            fm_rot = ops.expand_dims(fm_tr, axis=-1)
            motif_trans = ops.cast(motif_rigids.get_trans(), "float32")
            motif_rot = ops.cast(motif_rigids.get_rots().get_rot_mats(), "float32")
            trans_t = ops.where(fm_tr > 0.5, motif_trans, trans_t)
            rot_t = ops.where(fm_rot > 0.5, motif_rot, rot_t)

        ts = np.linspace(1.0, 0.01, num_steps, dtype=np.float32)
        self_cond_ca = None

        for step_idx, t_val in enumerate(ts):
            t_tensor = ops.full((num_samples,), float(t_val), dtype="float32")
            out = self(
                {"rot_mats": rot_t, "trans": trans_t},
                t=t_tensor,
                mask=mask,
                self_cond_ca=self_cond_ca if self_conditioning else None,
                fixed_mask=fixed_mask,
                training=False,
            )
            pred_rot = out["pred_rot_mats"]
            pred_trans = out["pred_trans"]
            self_cond_ca = pred_trans

            if step_idx == num_steps - 1:
                rot_t = pred_rot
                trans_t = pred_trans
            else:
                t_next = float(ts[step_idx + 1])
                step_frac = float((t_val - t_next) / max(t_val, 1e-4))

                # Geodesic interpolation toward predicted clean rotation + small SO(3) noise
                rel_rot = ops.matmul(ops.swapaxes(rot_t, -1, -2), pred_rot)
                rot_step_vec = step_frac * log_so3(rel_rot)
                if noise_scale > 0.0:
                    sig_next = float(ops.convert_to_numpy(self.schedule.rot_sigma(t_next)))
                    noise_rv = sample_igso3_rotvec(
                        (num_samples, length),
                        sigma=noise_scale * sig_next * float(np.sqrt(step_frac)),
                        rng=rng,
                    )
                    rot_step_vec = rot_step_vec + ops.convert_to_tensor(noise_rv)
                rot_t = ops.matmul(rot_t, exp_so3(rot_step_vec))

                # Linear interpolation toward predicted clean translation + Gaussian noise
                trans_t = (1.0 - step_frac) * trans_t + step_frac * pred_trans
                if noise_scale > 0.0:
                    sig_tr = float(ops.convert_to_numpy(self.schedule.trans_sigma(t_next)))
                    eps_tr = rng.standard_normal((num_samples, length, 3)).astype(np.float32)
                    trans_t = trans_t + (
                        noise_scale * sig_tr * float(np.sqrt(step_frac)) * scale
                    ) * ops.convert_to_tensor(eps_tr)

            # Re-clamp fixed motif frames at every step
            if motif_rigids is not None and fixed_mask is not None:
                trans_t = ops.where(fm_tr > 0.5, motif_trans, trans_t)
                rot_t = ops.where(fm_rot > 0.5, motif_rot, rot_t)

        final_rigids = Rigid(Rotation(rot_mats=rot_t), trans_t)
        backbone = rigids_to_backbone(final_rigids)  # [B, L, 4, 3]
        backbone_np = ops.convert_to_numpy(backbone)

        # Build poly-Ala PDB strings ready for ProteinMPNN inverse folding
        pdbs = []
        bb_idx = list(BACKBONE_ATOM_INDICES)
        for bi in range(num_samples):
            atom37 = np.zeros((length, 37, 3), dtype=np.float32)
            atom37_mask = np.zeros((length, 37), dtype=np.float32)
            atom37[:, bb_idx, :] = backbone_np[bi]
            atom37_mask[:, bb_idx] = 1.0
            prot = ProteinStructure(
                aatype=np.zeros((length,), dtype=np.int32),  # poly-Ala
                atom_positions=atom37,
                atom_mask=atom37_mask,
                residue_index=np.arange(1, length + 1, dtype=np.int32),
                b_factors=np.full((length, 37), 100.0, dtype=np.float32),
                chain_tag="A",
            )
            pdbs.append(protein_to_pdb(prot))

        return {
            "backbone_coords": backbone,
            "rot_mats": rot_t,
            "trans": trans_t,
            "rigids": final_rigids,
            "pdbs": pdbs,
        }

    def get_config(self) -> Dict[str, Any]:
        cfg = super().get_config()
        cfg.update({"config": self.config.to_dict()})
        return cfg

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "SE3FrameDiffusionModel":
        fd_cfg = FrameDiffusionConfig.from_dict(config.pop("config"))
        model = cls(config=fd_cfg, **config)
        # Warm up weights so `.keras` loading restores all sublayers cleanly
        _ = model(
            {
                "rot_mats": ops.broadcast_to(ops.eye(3, dtype="float32")[None, None], (1, 4, 3, 3)),
                "trans": ops.zeros((1, 4, 3), dtype="float32"),
            },
            t=ops.full((1,), 0.5, dtype="float32"),
            training=False,
        )
        return model


__all__ = ["SE3FrameDiffusionModel"]
