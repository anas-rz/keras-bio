"""Unified end-to-end protein design pipeline orchestrator for keras-bio.

Ties together all stages of modern protein design into a single multi-backend API:
1. De novo backbone generation (`SE3FrameDiffusionModel`)
2. Inverse folding (`ProteinMPNNModel`)
3. Sequence-only autoregressive or masked generation (`ProGen2ForCausalLM` / `ESM2ForMaskedLM`)
4. Forward-folding self-consistency validation (`ESMFoldModel` + `scRMSD` / `scTM` / `pLDDT`)
5. Scoring, developability filtering, ranking, and FASTA/PDB/JSON export.
"""

from dataclasses import asdict, dataclass, fields
import json
import os
from typing import Any, Dict, List, Optional, Sequence

from keras import ops
import numpy as np

from keras_bio.design.frame_diffusion.so3_utils import backbone_to_rigids
from keras_bio.design.samplers import esm2_gibbs_sample
from keras_bio.design.validation import (
    select_diverse_candidates,
    validate_complex_binders,
    validate_designed_sequences,
)
from keras_bio.structure.io import extract_backbone_coords, pdb_to_protein


@dataclass
class PipelineConfig:
    """Declarative configuration for running `ProteinDesignPipeline.run()`.

    Args:
        mode: One of `"fixed_backbone"`, `"de_novo"`, `"sequence_only"`, or `"binder"`.
        target_pdb: PDB path or raw PDB string (for `fixed_backbone` or `binder`).
        chain_id: Target chain ID for `fixed_backbone` mode.
        target_chain: Fixed receptor/target chain ID for `binder` mode (default `"A"`).
        binder_chain: Designed binder chain ID for `binder` mode (default `"B"`).
        length: Backbone length for `de_novo` mode.
        prompt: Sequence prompt for `sequence_only` mode (default `"1"`).
        max_new_tokens: Max residues to generate in `sequence_only` mode.
        num_backbones: Number of de novo backbones to generate.
        num_sequences: Number of candidate sequences (or per backbone in `de_novo`).
        num_diffusion_steps: Reverse SE(3) diffusion steps for `de_novo` mode.
        temperature: Sampling temperature.
        top_p: Nucleus sampling threshold for `sequence_only` mode.
        fixed_positions: Optional 0-based fixed residue indices.
        omit_aas: Amino acids to exclude during design.
        num_recycles: ESMFold trunk recycles during forward-folding validation.
        identity_threshold: Sequence identity clustering threshold for diversity selection.
        max_selected: Maximum number of diverse candidates to retain.
        min_plddt: Optional minimum pLDDT filter.
        max_sc_rmsd: Optional maximum scRMSD filter (Angstroms).
        min_sc_tm: Optional minimum scTM filter.
        require_developability: If `True`, drop candidates failing biophysical filters.
        output_dir: Optional directory to auto-export `candidates.fasta`, `metrics.json`, `.pdb`.
        seed: Optional RNG seed for reproducibility.
    """

    mode: str = "fixed_backbone"
    target_pdb: Optional[str] = None
    chain_id: Optional[str] = None
    target_chain: str = "A"
    binder_chain: str = "B"
    length: int = 50
    prompt: str = "1"
    max_new_tokens: int = 30
    num_backbones: int = 1
    num_sequences: int = 4
    num_diffusion_steps: int = 20
    temperature: float = 0.1
    top_p: Optional[float] = 0.95
    fixed_positions: Optional[List[int]] = None
    omit_aas: str = "X"
    num_recycles: int = 0
    identity_threshold: float = 0.85
    max_selected: int = 10
    min_plddt: Optional[float] = None
    max_sc_rmsd: Optional[float] = None
    min_sc_tm: Optional[float] = None
    require_developability: bool = False
    output_dir: Optional[str] = None
    seed: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, cfg: Dict[str, Any]) -> "PipelineConfig":
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in cfg.items() if k in valid})


class ProteinDesignPipeline:
    """End-to-end protein design orchestrator supporting 3 workflows.

    - `design_fixed_backbone`: Target PDB -> ProteinMPNN -> ESMFold validation -> Ranking
    - `design_de_novo`: SE(3) Frame Diffusion -> ProteinMPNN -> ESMFold validation -> Ranking
    - `design_sequence_only`: ProGen2 / ESM-2 Gibbs -> ESMFold validation -> Ranking
    """

    def __init__(
        self,
        backbone_model=None,
        inverse_folding_model=None,
        sequence_lm=None,
        folding_model=None,
        scoring_lm=None,
    ):
        self.backbone_model = backbone_model
        self.inverse_folding_model = inverse_folding_model
        self.sequence_lm = sequence_lm
        self.folding_model = folding_model
        self.scoring_lm = scoring_lm

    def design_fixed_backbone(
        self,
        target_pdb: str,
        chain_id: Optional[str] = None,
        num_sequences: int = 4,
        temperature: float = 0.1,
        fixed_positions: Optional[Sequence[int]] = None,
        omit_aas: str = "X",
        num_recycles: int = 0,
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Fixed-backbone design: Target PDB -> ProteinMPNN -> ESMFold self-consistency."""
        if self.inverse_folding_model is None:
            raise ValueError("`inverse_folding_model` (ProteinMPNNModel) is required.")

        mpnn_out = self.inverse_folding_model.design_from_pdb(
            target_pdb,
            chain_id=chain_id,
            num_samples=num_sequences,
            temperature=temperature,
            fixed_positions=fixed_positions,
            omit_aas=omit_aas,
            seed=seed,
        )

        if self.folding_model is not None:
            val_out = validate_designed_sequences(
                mpnn_out["sequences"],
                esmfold_model=self.folding_model,
                target_backbone_coords=mpnn_out["backbone_coords"],
                target_mask=mpnn_out["mask"],
                esm2_mlm_model=self.scoring_lm,
                num_recycles=num_recycles,
            )
            # Attach ProteinMPNN score and sequence recovery to each candidate
            for cand in val_out["candidates"]:
                orig_idx = cand["index"]
                cand["mpnn_score"] = float(mpnn_out["scores"][orig_idx])
                cand["sequence_recovery"] = float(mpnn_out["recovery"][orig_idx])
            return {
                "mode": "fixed_backbone",
                "native_sequence": mpnn_out["native_sequence"],
                "candidates": val_out["candidates"],
                "summary": val_out["summary"],
            }

        candidates = [
            {
                "index": i,
                "sequence": seq,
                "mpnn_score": float(mpnn_out["scores"][i]),
                "sequence_recovery": float(mpnn_out["recovery"][i]),
            }
            for i, seq in enumerate(mpnn_out["sequences"])
        ]
        candidates.sort(key=lambda c: c["mpnn_score"])
        return {
            "mode": "fixed_backbone",
            "native_sequence": mpnn_out["native_sequence"],
            "candidates": candidates,
            "summary": {"num_evaluated": len(candidates)},
        }

    def design_de_novo(
        self,
        length: int,
        num_backbones: int = 1,
        sequences_per_backbone: int = 2,
        num_diffusion_steps: int = 10,
        motif_pdb: Optional[str] = None,
        fixed_mask: Optional[np.ndarray] = None,
        temperature: float = 0.1,
        num_recycles: int = 0,
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        """De novo design: SE(3) Frame Diffusion -> ProteinMPNN -> ESMFold validation."""
        if self.backbone_model is None:
            raise ValueError("`backbone_model` (SE3FrameDiffusionModel) is required.")
        if self.inverse_folding_model is None:
            raise ValueError("`inverse_folding_model` (ProteinMPNNModel) is required.")

        motif_rigids = None
        fixed_mask_t = None
        if motif_pdb is not None and fixed_mask is not None:
            prot = pdb_to_protein(motif_pdb)
            bb, _ = extract_backbone_coords(prot)
            bb_batch = np.repeat(bb[None, ...], num_backbones, axis=0)
            motif_rigids = backbone_to_rigids(ops.convert_to_tensor(bb_batch))
            fixed_mask_t = ops.convert_to_tensor(
                np.repeat(np.asarray(fixed_mask, dtype=np.float32)[None, :], num_backbones, axis=0)
            )

        gen = self.backbone_model.sample(
            length=length,
            num_samples=num_backbones,
            num_steps=num_diffusion_steps,
            motif_rigids=motif_rigids,
            fixed_mask=fixed_mask_t,
            seed=seed,
        )
        bb_all = ops.convert_to_numpy(gen["backbone_coords"])

        all_candidates: List[Dict[str, Any]] = []
        for b_idx in range(num_backbones):
            mpnn_out = self.inverse_folding_model.design_from_pdb(
                gen["pdbs"][b_idx],
                num_samples=sequences_per_backbone,
                temperature=temperature,
                seed=None if seed is None else seed + b_idx + 1,
            )
            if self.folding_model is not None:
                val_out = validate_designed_sequences(
                    mpnn_out["sequences"],
                    esmfold_model=self.folding_model,
                    target_backbone_coords=bb_all[b_idx],
                    esm2_mlm_model=self.scoring_lm,
                    num_recycles=num_recycles,
                )
                for cand in val_out["candidates"]:
                    orig_idx = cand["index"]
                    cand["backbone_index"] = b_idx
                    cand["mpnn_score"] = float(mpnn_out["scores"][orig_idx])
                    all_candidates.append(cand)
            else:
                for i, seq in enumerate(mpnn_out["sequences"]):
                    all_candidates.append(
                        {
                            "backbone_index": b_idx,
                            "index": i,
                            "sequence": seq,
                            "mpnn_score": float(mpnn_out["scores"][i]),
                            "backbone_pdb": gen["pdbs"][b_idx],
                        }
                    )

        if self.folding_model is not None:
            all_candidates.sort(key=lambda c: c["rank_score"], reverse=True)
        else:
            all_candidates.sort(key=lambda c: c["mpnn_score"])

        return {
            "mode": "de_novo",
            "backbone_pdbs": gen["pdbs"],
            "candidates": all_candidates,
            "summary": {"num_evaluated": len(all_candidates)},
        }

    def design_sequence_only(
        self,
        prompt: str = "1",
        max_new_tokens: int = 30,
        num_sequences: int = 4,
        temperature: float = 0.9,
        top_p: Optional[float] = 0.95,
        num_recycles: int = 0,
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Sequence-only design: ProGen2 (or ESM-2 Gibbs) -> ESMFold forward folding & ranking."""
        if self.sequence_lm is None:
            raise ValueError(
                "`sequence_lm` (`ProGen2ForCausalLM` or `ESM2ForMaskedLM`) is required."
            )

        if hasattr(self.sequence_lm, "generate"):
            gen = self.sequence_lm.generate(
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                num_return_sequences=num_sequences,
                temperature=temperature,
                top_p=top_p,
                seed=seed,
            )
            sequences = [s for s in gen["sequences"] if len(s) > 0]
        else:
            # Fallback to ESM-2 Gibbs sampling
            init = max_new_tokens if prompt in ("", "1") else prompt
            gen = esm2_gibbs_sample(
                init,
                model=self.sequence_lm,
                num_steps=max_new_tokens,
                num_samples=num_sequences,
                temperature=temperature,
                seed=seed,
            )
            sequences = gen["sequences"]

        if self.folding_model is not None and sequences:
            val_out = validate_designed_sequences(
                sequences,
                esmfold_model=self.folding_model,
                esm2_mlm_model=self.scoring_lm,
                num_recycles=num_recycles,
            )
            return {
                "mode": "sequence_only",
                "candidates": val_out["candidates"],
                "summary": val_out["summary"],
            }

        return {
            "mode": "sequence_only",
            "candidates": [{"index": i, "sequence": s} for i, s in enumerate(sequences)],
            "summary": {"num_evaluated": len(sequences)},
        }

    def design_binder(
        self,
        complex_pdb: str,
        target_chain: str = "A",
        binder_chain: str = "B",
        num_sequences: int = 4,
        temperature: float = 0.1,
        omit_aas: str = "X",
        num_recycles: int = 0,
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Multi-chain binder design: Complex PDB -> Multi-chain ProteinMPNN -> ESMFold complex validation."""
        if self.inverse_folding_model is None:
            raise ValueError("`inverse_folding_model` (ProteinMPNNModel) is required.")

        mpnn_out = self.inverse_folding_model.design_multichain_from_pdb(
            complex_pdb,
            design_chains=[binder_chain],
            fixed_chains=[target_chain],
            num_samples=num_sequences,
            temperature=temperature,
            omit_aas=omit_aas,
            seed=seed,
        )
        target_seq = mpnn_out["fixed_chain_sequences"][target_chain]
        binder_seqs = [d[binder_chain] for d in mpnn_out["designed_chain_sequences"]]
        b_start, b_end = mpnn_out["chain_slices"][binder_chain]
        binder_bb = mpnn_out["backbone_coords"][b_start:b_end]

        if self.folding_model is not None:
            val_out = validate_complex_binders(
                target_sequence=target_seq,
                binder_sequences=binder_seqs,
                esmfold_model=self.folding_model,
                binder_backbone_coords=binder_bb,
                num_recycles=num_recycles,
            )
            for cand in val_out["candidates"]:
                orig_idx = cand["index"]
                cand["mpnn_score"] = float(mpnn_out["scores"][orig_idx])
            return {
                "mode": "binder",
                "target_chain": target_chain,
                "binder_chain": binder_chain,
                "target_sequence": target_seq,
                "candidates": val_out["candidates"],
                "summary": val_out["summary"],
            }

        candidates = [
            {
                "index": i,
                "sequence": seq,
                "target_sequence": target_seq,
                "mpnn_score": float(mpnn_out["scores"][i]),
            }
            for i, seq in enumerate(binder_seqs)
        ]
        candidates.sort(key=lambda c: c["mpnn_score"])
        return {
            "mode": "binder",
            "target_chain": target_chain,
            "binder_chain": binder_chain,
            "target_sequence": target_seq,
            "candidates": candidates,
            "summary": {"num_evaluated": len(candidates)},
        }

    def run(self, config: PipelineConfig) -> Dict[str, Any]:
        """Unified orchestrator executing any design mode from a `PipelineConfig`.

        Dispatches to `fixed_backbone`, `de_novo`, `sequence_only`, or `binder`,
        applies quality filtering and diversity clustering, and optionally exports
        FASTA, JSON metrics, and PDB files to `config.output_dir`.
        """
        if config.mode == "fixed_backbone":
            if config.target_pdb is None:
                raise ValueError("`target_pdb` is required for mode='fixed_backbone'.")
            result = self.design_fixed_backbone(
                target_pdb=config.target_pdb,
                chain_id=config.chain_id,
                num_sequences=config.num_sequences,
                temperature=config.temperature,
                fixed_positions=config.fixed_positions,
                omit_aas=config.omit_aas,
                num_recycles=config.num_recycles,
                seed=config.seed,
            )
        elif config.mode == "de_novo":
            result = self.design_de_novo(
                length=config.length,
                num_backbones=config.num_backbones,
                sequences_per_backbone=config.num_sequences,
                num_diffusion_steps=config.num_diffusion_steps,
                temperature=config.temperature,
                num_recycles=config.num_recycles,
                seed=config.seed,
            )
        elif config.mode == "sequence_only":
            result = self.design_sequence_only(
                prompt=config.prompt,
                max_new_tokens=config.max_new_tokens,
                num_sequences=config.num_sequences,
                temperature=config.temperature,
                top_p=config.top_p,
                num_recycles=config.num_recycles,
                seed=config.seed,
            )
        elif config.mode == "binder":
            if config.target_pdb is None:
                raise ValueError("`target_pdb` (complex PDB) is required for mode='binder'.")
            result = self.design_binder(
                complex_pdb=config.target_pdb,
                target_chain=config.target_chain,
                binder_chain=config.binder_chain,
                num_sequences=config.num_sequences,
                temperature=config.temperature,
                omit_aas=config.omit_aas,
                num_recycles=config.num_recycles,
                seed=config.seed,
            )
        else:
            raise ValueError(
                f"Unknown pipeline mode '{config.mode}'. "
                "Choose from 'fixed_backbone', 'de_novo', 'sequence_only', 'binder'."
            )

        selected = select_diverse_candidates(
            result["candidates"],
            max_candidates=config.max_selected,
            identity_threshold=config.identity_threshold,
            min_plddt=config.min_plddt,
            max_sc_rmsd=config.max_sc_rmsd,
            min_sc_tm=config.min_sc_tm,
            require_developability=config.require_developability,
        )
        result["selected_candidates"] = selected
        result["config"] = config.to_dict()

        if config.output_dir is not None:
            result["exported"] = self.export_results(result, config.output_dir)

        return result

    @staticmethod
    def export_results(result: Dict[str, Any], output_dir: str) -> Dict[str, str]:
        """Exports pipeline results to FASTA, JSON metrics, and individual PDB files."""
        os.makedirs(output_dir, exist_ok=True)
        fasta_path = os.path.join(output_dir, "candidates.fasta")
        metrics_path = os.path.join(output_dir, "metrics.json")

        fasta_lines: List[str] = []
        json_records: List[Dict[str, Any]] = []

        for rank, cand in enumerate(result.get("candidates", [])):
            seq = cand["sequence"]
            score_str = f"rank={rank}"
            if "mean_plddt" in cand and cand["mean_plddt"] is not None:
                score_str += f"|plddt={cand['mean_plddt']:.3f}"
            if "sc_rmsd" in cand and cand["sc_rmsd"] is not None:
                score_str += f"|scRMSD={cand['sc_rmsd']:.2f}"
            fasta_lines.append(f">design_{rank} {score_str}\n{seq}")

            pdb_text = cand.get("pdb") or cand.get("backbone_pdb")
            if pdb_text:
                pdb_path = os.path.join(output_dir, f"design_{rank}.pdb")
                with open(pdb_path, "w", encoding="utf-8") as f:
                    f.write(pdb_text)

            rec = {k: v for k, v in cand.items() if k not in ("pdb", "backbone_pdb")}
            json_records.append(rec)

        with open(fasta_path, "w", encoding="utf-8") as f:
            f.write("\n".join(fasta_lines) + ("\n" if fasta_lines else ""))

        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(
                {"mode": result.get("mode"), "summary": result.get("summary"), "candidates": json_records},
                f,
                indent=2,
            )

        return {"fasta": fasta_path, "metrics": metrics_path, "output_dir": output_dir}


__all__ = ["PipelineConfig", "ProteinDesignPipeline"]
