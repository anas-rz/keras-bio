"""Cradle-style Design-Build-Test-Learn (DBTL) protein engineering campaign orchestrator.

Provides an end-to-end multi-round active learning and lead generation workflow
for enzymes, antibodies/nanobodies, binders, and general industrial proteins:
- Round 0: Zero-shot multi-model diverse lead generation (ESM-2 + ProtT5 + ProGen2 + ProteinMPNN + ESMFold)
- Wet-lab assay ingestion (CSV or dict, single or multi-objective)
- Multi-backend Keras 3 Deep Ensemble surrogate training + k-fold CV diagnostics
- Round 1..N: Multi-objective Bayesian optimization (UCB / EI / Thompson) + evolutionary search + Pareto diverse selection
- Synthesis-ready 96-well plate export (CSV, FASTA, JSON, PDB, codon-optimized DNA)
"""

import csv
from dataclasses import asdict, dataclass, field
import json
import os
from typing import Any, Dict, List, Optional, Sequence

from keras import ops
import numpy as np

from keras_bio.design.lead_gen import (
    compute_pareto_ranks,
    evolutionary_optimize_sequences,
    propose_candidates_multi_model,
    reverse_translate_to_dna,
    select_pareto_diverse_library,
)
from keras_bio.design.profiles import ProteinEngineeringProfile
from keras_bio.design.protein_mpnn.alphabet import encode_sequence as mpnn_encode
from keras_bio.design.scoring import compute_biophysical_properties, score_mutations_esm2
from keras_bio.design.surrogate import (
    FitnessSurrogateEnsemble,
    MultiModelSequenceFeaturizer,
    ObjectiveSpec,
)
from keras_bio.design.validation import validate_designed_sequences
from keras_bio.structure.io import extract_backbone_coords, pdb_to_protein


def _well_id(index: int) -> str:
    """Maps 0-based index to standard 96-well plate coordinate (A01..H12, Plate 2...)."""
    plate = index // 96
    within = index % 96
    row = chr(ord("A") + (within // 12))
    col = (within % 12) + 1
    return f"P{plate + 1}_{row}{col:02d}" if plate > 0 else f"{row}{col:02d}"


def _zscore(vals: np.ndarray) -> np.ndarray:
    arr = np.asarray(vals, dtype=np.float64)
    sd = float(np.std(arr))
    if sd < 1e-8:
        return np.zeros_like(arr)
    return (arr - float(np.mean(arr))) / sd


@dataclass
class CampaignConfig:
    """Configuration for a multi-round DBTL `ProteinEngineeringCampaign`.

    Args:
        objectives: List of `ObjectiveSpec` targets to optimize simultaneously.
        library_size: Number of diverse leads selected per round (e.g. 24, 48, 96).
        proposal_pool_size: Number of initial multi-model proposals evaluated per round.
        min_hamming_distance: Minimum pairwise Hamming distance between selected leads.
        exploration_fraction: Fraction of library reserved for high-uncertainty exploration.
        acquisition_strategy: Surrogate acquisition function (`"ucb"`, `"ei"`, `"thompson"`).
        ucb_beta: UCB exploration weight (`mu + beta * sigma`).
        evo_generations: Evolutionary search generations per supervised round.
        surrogate_members: Number of Keras 3 ensemble members for uncertainty estimation.
        surrogate_hidden_dim: Hidden layer width of each surrogate member.
        surrogate_epochs: Training epochs per ensemble member.
        surrogate_batch_size: Training batch size.
        surrogate_lr: Adam learning rate for surrogate training.
        max_liability_severity: Optional maximum allowed chemical/developability liability score.
        fold_top_k: Number of top selected leads to forward-fold with `ESMFoldModel` (`0` skips).
        fold_recycles: Number of ESMFold recycles during validation.
        dna_host: Host organism for synthesis-ready codon optimization (`"ecoli"`, `"human"`, or `None`).
        seed: Random seed for reproducibility.
    """

    objectives: List[ObjectiveSpec] = field(
        default_factory=lambda: [ObjectiveSpec("fitness", "maximize")]
    )
    library_size: int = 24
    proposal_pool_size: int = 96
    min_hamming_distance: int = 1
    exploration_fraction: float = 0.25
    acquisition_strategy: str = "ucb"
    ucb_beta: float = 1.5
    evo_generations: int = 4
    surrogate_members: int = 5
    surrogate_hidden_dim: int = 96
    surrogate_epochs: int = 40
    surrogate_batch_size: int = 16
    surrogate_lr: float = 3e-3
    max_liability_severity: Optional[float] = None
    fold_top_k: int = 0
    fold_recycles: int = 0
    dna_host: Optional[str] = "ecoli"
    seed: int = 42

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["objectives"] = [o.to_dict() for o in self.objectives]
        return d


class ProteinEngineeringCampaign:
    """Stateful Cradle-style Design-Build-Test-Learn (DBTL) protein engineering orchestrator.

    Supports enzymes, antibodies/nanobodies, binders, and general proteins using
    any combination of `keras-bio` models (`ESM2`, `ProtT5`, `ProGen2`, `ProteinMPNN`,
    and `ESMFold`).
    """

    def __init__(
        self,
        profile: ProteinEngineeringProfile,
        config: Optional[CampaignConfig] = None,
        esm2_model: Optional[Any] = None,
        prott5_model: Optional[Any] = None,
        progen2_model: Optional[Any] = None,
        mpnn_model: Optional[Any] = None,
        esmfold_model: Optional[Any] = None,
    ):
        self.profile = profile
        self.config = config or CampaignConfig()
        self.esm2_model = esm2_model
        self.prott5_model = prott5_model
        self.progen2_model = progen2_model
        self.mpnn_model = mpnn_model
        self.esmfold_model = esmfold_model

        self.featurizer = MultiModelSequenceFeaturizer(
            wildtype_sequence=profile.wildtype_sequence,
            mutable_positions=profile.mutable_positions,
            esm2_model=esm2_model,
            prott5_model=prott5_model,
            progen2_model=progen2_model,
        )
        self.surrogate = FitnessSurrogateEnsemble(
            objectives=self.config.objectives,
            featurizer=self.featurizer,
            num_members=self.config.surrogate_members,
            hidden_dim=self.config.surrogate_hidden_dim,
        )

        # Assay history across DBTL rounds
        self.assay_sequences: List[str] = []
        self.assay_measurements: Dict[str, List[float]] = {
            o.name: [] for o in self.config.objectives
        }
        self.assay_rounds: List[int] = []
        self.round_history: List[Dict[str, Any]] = []
        self._surrogate_dirty: bool = False
        self.last_cv_metrics: Optional[Dict[str, Dict[str, float]]] = None

        # Pre-extract target backbone coordinates if PDB provided
        self._target_bb: Optional[np.ndarray] = None
        self._target_mask: Optional[np.ndarray] = None
        self._target_res_idx: Optional[np.ndarray] = None
        if profile.target_pdb is not None:
            prot = pdb_to_protein(profile.target_pdb, chain_id=profile.chain_id)
            self._target_bb, self._target_mask = extract_backbone_coords(prot)
            self._target_res_idx = prot.residue_index.astype(np.int32)

    def record_assay_results(
        self,
        sequences: Sequence[str],
        measurements: Dict[str, Sequence[float]],
        round_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Ingests wet-lab assay measurements for one or more objectives."""
        n = len(sequences)
        if n == 0:
            return {"total_assayed": len(self.assay_sequences)}

        r_id = round_id if round_id is not None else len(self.round_history)
        for obj in self.config.objectives:
            if obj.name not in measurements:
                raise KeyError(
                    f"Missing assay measurements for objective '{obj.name}'."
                )
            if len(measurements[obj.name]) != n:
                raise ValueError(
                    f"Length mismatch for objective '{obj.name}': "
                    f"expected {n}, got {len(measurements[obj.name])}."
                )

        for i, seq in enumerate(sequences):
            self.assay_sequences.append(seq.strip().upper())
            self.assay_rounds.append(int(r_id))
            for obj in self.config.objectives:
                self.assay_measurements[obj.name].append(float(measurements[obj.name][i]))

        self._surrogate_dirty = True
        return {
            "added": n,
            "total_assayed": len(self.assay_sequences),
            "round_id": r_id,
        }

    def load_assay_csv(
        self,
        csv_path: str,
        sequence_column: str = "sequence",
        round_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Loads wet-lab assay results directly from a CSV file."""
        seqs: List[str] = []
        meas: Dict[str, List[float]] = {o.name: [] for o in self.config.objectives}
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                seqs.append(row[sequence_column].strip().upper())
                for obj in self.config.objectives:
                    meas[obj.name].append(float(row[obj.name]))
        return self.record_assay_results(seqs, meas, round_id=round_id)

    def fit_surrogates(
        self,
        run_cv: bool = True,
        k_folds: int = 5,
    ) -> Dict[str, Any]:
        """Trains the multi-objective Keras 3 surrogate ensemble on all recorded assay data."""
        if len(self.assay_sequences) < 4:
            raise ValueError(
                f"Need at least 4 assayed variants to fit surrogates, have {len(self.assay_sequences)}."
            )

        cv_metrics = None
        if run_cv and len(self.assay_sequences) >= 6:
            cv_metrics = self.surrogate.cross_validate(
                self.assay_sequences,
                self.assay_measurements,
                k_folds=min(k_folds, len(self.assay_sequences)),
                epochs=self.config.surrogate_epochs,
                batch_size=self.config.surrogate_batch_size,
                learning_rate=self.config.surrogate_lr,
                seed=self.config.seed,
            )
            self.last_cv_metrics = cv_metrics

        fit_info = self.surrogate.fit(
            self.assay_sequences,
            self.assay_measurements,
            epochs=self.config.surrogate_epochs,
            batch_size=self.config.surrogate_batch_size,
            learning_rate=self.config.surrogate_lr,
            seed=self.config.seed,
        )
        self._surrogate_dirty = False
        return {"fit": fit_info, "cv": cv_metrics}

    def _score_zero_shot_pool(self, candidates: List[Dict[str, str]]) -> List[Dict[str, Any]]:
        """Multi-model zero-shot consensus scoring across ESM-2, ProteinMPNN, ProGen2, and liabilities."""
        wt = self.profile.wildtype_sequence
        n = len(candidates)
        seqs = [c["sequence"] for c in candidates]

        # 1. Profile validation, mutations, liabilities, biophysical props
        enriched: List[Dict[str, Any]] = []
        liab_penalties = np.zeros((n,), dtype=np.float64)
        for i, c in enumerate(candidates):
            val = self.profile.validate_variant(c["sequence"])
            props = compute_biophysical_properties(c["sequence"])
            liab_penalties[i] = val["liabilities"]["severity_score"]
            enriched.append(
                {
                    "sequence": c["sequence"],
                    "source": c["source"],
                    "mutations": val["mutations"],
                    "num_mutations": val["num_mutations"],
                    "liability_severity": val["liabilities"]["severity_score"],
                    "liability_counts": val["liabilities"]["counts"],
                    "biophysical": props,
                    "zero_shot_scores": {},
                }
            )

        score_components: List[np.ndarray] = []
        pareto_cols: List[np.ndarray] = []
        pareto_dirs: List[str] = []

        # 2. ESM-2 zero-shot wild-type marginal fitness
        if self.esm2_model is not None and hasattr(self.esm2_model, "lm_head"):
            mut_strings = [":".join(e["mutations"]) for e in enriched]
            esm_res = score_mutations_esm2(
                wt, mut_strings, self.esm2_model, strategy="wt_marginal"
            )
            esm_scores = np.array([r["delta_log_prob"] for r in esm_res], dtype=np.float64)
            for i, s_val in enumerate(esm_scores):
                enriched[i]["zero_shot_scores"]["esm2_delta_lp"] = float(s_val)
            score_components.append(_zscore(esm_scores))
            pareto_cols.append(esm_scores)
            pareto_dirs.append("maximize")

        # 3. ProteinMPNN structural fitness (-NLL)
        if self.mpnn_model is not None and self._target_bb is not None:
            L = self._target_bb.shape[0]
            if all(len(s) == L for s in seqs):
                s_toks = np.stack([mpnn_encode(s) for s in seqs], axis=0)
                mpnn_out = self.mpnn_model.score_sequence(
                    ops.convert_to_tensor(np.repeat(self._target_bb[None, ...], n, axis=0)),
                    ops.convert_to_tensor(s_toks),
                    mask=ops.convert_to_tensor(
                        np.repeat(self._target_mask[None, ...], n, axis=0)
                    ),
                    residue_idx=ops.convert_to_tensor(
                        np.repeat(self._target_res_idx[None, :], n, axis=0)
                    ),
                )
                mpnn_nll = ops.convert_to_numpy(mpnn_out["score"]).astype(np.float64)
                for i, nll in enumerate(mpnn_nll):
                    enriched[i]["zero_shot_scores"]["mpnn_nll"] = float(nll)
                score_components.append(_zscore(-mpnn_nll))
                pareto_cols.append(-mpnn_nll)
                pareto_dirs.append("maximize")

        # 4. ProGen2 causal fitness (-NLL)
        if self.progen2_model is not None and hasattr(self.progen2_model, "score_sequence"):
            pg_nlls = np.array(
                [self.progen2_model.score_sequence(s)["mean_nll"] for s in seqs],
                dtype=np.float64,
            )
            for i, nll in enumerate(pg_nlls):
                enriched[i]["zero_shot_scores"]["progen2_nll"] = float(nll)
            score_components.append(_zscore(-pg_nlls))
            pareto_cols.append(-pg_nlls)
            pareto_dirs.append("maximize")

        # 5. Liability & developability objective (always active)
        score_components.append(-0.5 * _zscore(liab_penalties))
        pareto_cols.append(-liab_penalties)
        pareto_dirs.append("maximize")

        consensus = np.mean(np.stack(score_components, axis=0), axis=0)
        p_ranks = compute_pareto_ranks(np.stack(pareto_cols, axis=-1), pareto_dirs)

        for i in range(n):
            enriched[i]["acquisition"] = float(consensus[i])
            enriched[i]["pareto_rank"] = int(p_ranks[i])

        return enriched

    def _top_observed_seeds(self, k: int = 8) -> List[str]:
        """Returns top-k previously assayed sequences by weighted normalized objective sum."""
        if not self.assay_sequences:
            return [self.profile.wildtype_sequence]

        n = len(self.assay_sequences)
        total = np.zeros((n,), dtype=np.float64)
        for obj in self.config.objectives:
            arr = np.asarray(self.assay_measurements[obj.name], dtype=np.float64)
            sign = 1.0 if obj.direction == "maximize" else -1.0
            total += float(obj.weight) * sign * _zscore(arr)

        order = np.argsort(-total)
        top_seqs: List[str] = []
        seen = set()
        for idx in order:
            s = self.assay_sequences[int(idx)]
            if s not in seen:
                seen.add(s)
                top_seqs.append(s)
                if len(top_seqs) >= k:
                    break
        return top_seqs

    def design_round(self, round_id: Optional[int] = None) -> Dict[str, Any]:
        """Executes one complete design round (Round 0 zero-shot OR Round 1+ active learning).

        Returns:
            Dictionary containing `round_id`, `mode` (`"zero_shot"` or `"active_learning"`),
            `selected_leads`, `surrogate_cv`, `pool_size`, and `summary`.
        """
        r_id = round_id if round_id is not None else len(self.round_history)
        round_seed = self.config.seed + r_id * 1009

        has_enough_data = len(self.assay_sequences) >= 4
        surrogate_report = None

        if has_enough_data:
            if not self.surrogate.is_fitted or self._surrogate_dirty:
                surrogate_report = self.fit_surrogates(run_cv=True)
            mode = "active_learning"
            seed_seqs = self._top_observed_seeds(k=8)
            base_pool = propose_candidates_multi_model(
                self.profile,
                pool_size=self.config.proposal_pool_size,
                esm2_mlm_model=self.esm2_model if (self.esm2_model and hasattr(self.esm2_model, "lm_head")) else None,
                mpnn_model=self.mpnn_model,
                progen2_model=self.progen2_model if (self.progen2_model and hasattr(self.progen2_model, "score_sequence")) else None,
                seed_sequences=seed_seqs,
                seed=round_seed,
            )
            evo_pool = evolutionary_optimize_sequences(
                self.profile,
                surrogate=self.surrogate,
                seed_sequences=seed_seqs + [c["sequence"] for c in base_pool[:16]],
                num_generations=self.config.evo_generations,
                population_size=max(16, self.config.proposal_pool_size // 2),
                strategy=self.config.acquisition_strategy,
                beta=self.config.ucb_beta,
                seed=round_seed + 17,
            )
            # Attach profile metadata, mutations, liabilities, biophysical props
            scored_pool = []
            for item in evo_pool:
                val = self.profile.validate_variant(item["sequence"])
                if not val["valid"]:
                    continue
                item = dict(item)
                item["mutations"] = val["mutations"]
                item["num_mutations"] = val["num_mutations"]
                item["liability_severity"] = val["liabilities"]["severity_score"]
                item["liability_counts"] = val["liabilities"]["counts"]
                item["biophysical"] = compute_biophysical_properties(item["sequence"])
                scored_pool.append(item)
        else:
            mode = "zero_shot"
            raw_pool = propose_candidates_multi_model(
                self.profile,
                pool_size=self.config.proposal_pool_size,
                esm2_mlm_model=self.esm2_model if (self.esm2_model and hasattr(self.esm2_model, "lm_head")) else None,
                mpnn_model=self.mpnn_model,
                progen2_model=self.progen2_model if (self.progen2_model and hasattr(self.progen2_model, "score_sequence")) else None,
                seed=round_seed,
            )
            scored_pool = self._score_zero_shot_pool(raw_pool)

        # Select diverse, Pareto-optimal screening library excluding previously tested variants
        selected = select_pareto_diverse_library(
            scored_pool,
            objectives=self.config.objectives,
            library_size=self.config.library_size,
            min_hamming_distance=self.config.min_hamming_distance,
            exploration_fraction=self.config.exploration_fraction,
            max_liability_severity=self.config.max_liability_severity,
            exclude_sequences=self.assay_sequences,
        )

        # Optional forward-folding validation of top-k selected leads with ESMFold
        if self.esmfold_model is not None and self.config.fold_top_k > 0 and selected:
            k_fold = min(self.config.fold_top_k, len(selected))
            top_seqs = [c["sequence"] for c in selected[:k_fold]]
            val_out = validate_designed_sequences(
                top_seqs,
                esmfold_model=self.esmfold_model,
                target_backbone_coords=self._target_bb,
                target_mask=self._target_mask,
                num_recycles=self.config.fold_recycles,
                check_clashes=True,
                check_developability=False,
            )
            by_idx = {c["index"]: c for c in val_out["candidates"]}
            for i in range(k_fold):
                fc = by_idx[i]
                selected[i]["structure_validation"] = {
                    "mean_plddt": fc["mean_plddt"],
                    "ptm": fc["ptm"],
                    "sc_rmsd": fc["sc_rmsd"],
                    "sc_tm": fc["sc_tm"],
                    "clash_score": fc["clash_info"]["clash_score"] if fc["clash_info"] else None,
                }
                selected[i]["pdb"] = fc["pdb"]

        # Assign plate well IDs, variant IDs, and synthesis-ready DNA codons
        for i, lead in enumerate(selected):
            lead["well_id"] = _well_id(i)
            lead["variant_id"] = f"{self.profile.name}_R{r_id}_V{i + 1:03d}"
            if self.config.dna_host is not None:
                lead["dna_sequence"] = reverse_translate_to_dna(
                    lead["sequence"], host=self.config.dna_host
                )

        # Compute diversity summary across selected leads
        pairwise_dists = []
        for i in range(len(selected)):
            for j in range(i + 1, len(selected)):
                a, b = selected[i]["sequence"], selected[j]["sequence"]
                pairwise_dists.append(sum(x != y for x, y in zip(a, b)))

        round_result = {
            "round_id": r_id,
            "mode": mode,
            "protein_type": self.profile.protein_type,
            "engineering_goal": self.profile.engineering_goal,
            "pool_size": len(scored_pool),
            "selected_leads": selected,
            "surrogate_report": surrogate_report,
            "summary": {
                "num_selected": len(selected),
                "mean_mutations": (
                    float(np.mean([c["num_mutations"] for c in selected]))
                    if selected
                    else 0.0
                ),
                "mean_pairwise_hamming": (
                    float(np.mean(pairwise_dists)) if pairwise_dists else 0.0
                ),
                "min_pairwise_hamming": int(min(pairwise_dists)) if pairwise_dists else 0,
                "pareto_front_count": sum(1 for c in selected if c.get("pareto_rank") == 0),
                "sources": {
                    src: sum(1 for c in selected if c.get("source") == src)
                    for src in sorted({c.get("source", "unknown") for c in selected})
                },
            },
        }
        self.round_history.append(round_result)
        return round_result

    def get_campaign_summary(self) -> Dict[str, Any]:
        """Returns round-by-round best observed assay metrics and surrogate CV quality."""
        best_by_obj: Dict[str, Any] = {}
        for obj in self.config.objectives:
            vals = self.assay_measurements[obj.name]
            if not vals:
                best_by_obj[obj.name] = None
                continue
            arr = np.asarray(vals, dtype=np.float64)
            best_idx = int(np.argmax(arr) if obj.direction == "maximize" else np.argmin(arr))
            best_by_obj[obj.name] = {
                "value": float(arr[best_idx]),
                "sequence": self.assay_sequences[best_idx],
                "round_id": self.assay_rounds[best_idx],
            }

        return {
            "campaign_name": self.profile.name,
            "protein_type": self.profile.protein_type,
            "engineering_goal": self.profile.engineering_goal,
            "rounds_completed": len(self.round_history),
            "total_assayed": len(self.assay_sequences),
            "best_observed": best_by_obj,
            "last_cv_metrics": self.last_cv_metrics,
        }

    @staticmethod
    def export_round(round_result: Dict[str, Any], output_dir: str) -> Dict[str, str]:
        """Exports a design round to plate-ready CSV, FASTA, JSON summary, and PDBs."""
        os.makedirs(output_dir, exist_ok=True)
        leads = round_result.get("selected_leads", [])
        csv_path = os.path.join(output_dir, "library.csv")
        fasta_path = os.path.join(output_dir, "library.fasta")
        json_path = os.path.join(output_dir, "round_summary.json")

        # Determine dynamic objective columns
        pred_obj_names = sorted(
            {k for c in leads for k in c.get("pred_mean", {}).keys()}
        )

        fieldnames = [
            "well_id",
            "variant_id",
            "sequence",
            "mutations",
            "num_mutations",
            "source",
            "selection_bucket",
            "pareto_rank",
            "acquisition",
            "liability_severity",
            "pI",
            "gravy",
        ]
        for obj_name in pred_obj_names:
            fieldnames.extend([f"pred_{obj_name}_mean", f"pred_{obj_name}_std"])
        fieldnames.append("dna_sequence")

        fasta_lines: List[str] = []
        json_leads: List[Dict[str, Any]] = []

        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for lead in leads:
                mut_str = ":".join(lead.get("mutations", []))
                bio = lead.get("biophysical", {})
                row = {
                    "well_id": lead.get("well_id", ""),
                    "variant_id": lead.get("variant_id", ""),
                    "sequence": lead["sequence"],
                    "mutations": mut_str,
                    "num_mutations": lead.get("num_mutations", 0),
                    "source": lead.get("source", ""),
                    "selection_bucket": lead.get("selection_bucket", ""),
                    "pareto_rank": lead.get("pareto_rank", 0),
                    "acquisition": f"{lead.get('acquisition', 0.0):.4f}",
                    "liability_severity": f"{lead.get('liability_severity', 0.0):.2f}",
                    "pI": f"{bio.get('isoelectric_point', 0.0):.2f}",
                    "gravy": f"{bio.get('gravy', 0.0):.3f}",
                    "dna_sequence": lead.get("dna_sequence", ""),
                }
                for obj_name in pred_obj_names:
                    row[f"pred_{obj_name}_mean"] = f"{lead.get('pred_mean', {}).get(obj_name, 0.0):.4f}"
                    row[f"pred_{obj_name}_std"] = f"{lead.get('pred_std', {}).get(obj_name, 0.0):.4f}"
                writer.writerow(row)

                fasta_lines.append(
                    f">{lead.get('variant_id', 'variant')} well={lead.get('well_id', '')} "
                    f"muts={mut_str} pareto={lead.get('pareto_rank', 0)}\n{lead['sequence']}"
                )

                if "pdb" in lead and lead["pdb"]:
                    struct_dir = os.path.join(output_dir, "structures")
                    os.makedirs(struct_dir, exist_ok=True)
                    with open(
                        os.path.join(struct_dir, f"{lead['variant_id']}.pdb"),
                        "w",
                        encoding="utf-8",
                    ) as pf:
                        pf.write(lead["pdb"])

                json_leads.append({k: v for k, v in lead.items() if k != "pdb"})

        with open(fasta_path, "w", encoding="utf-8") as f:
            f.write("\n".join(fasta_lines) + ("\n" if fasta_lines else ""))

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "round_id": round_result["round_id"],
                    "mode": round_result["mode"],
                    "protein_type": round_result["protein_type"],
                    "engineering_goal": round_result["engineering_goal"],
                    "summary": round_result["summary"],
                    "selected_leads": json_leads,
                },
                f,
                indent=2,
            )

        return {
            "csv": csv_path,
            "fasta": fasta_path,
            "json": json_path,
            "output_dir": output_dir,
        }


__all__ = [
    "CampaignConfig",
    "ProteinEngineeringCampaign",
]
