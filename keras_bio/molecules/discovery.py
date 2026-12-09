"""Small-molecule multi-round Design-Build-Test-Learn (DBTL) drug discovery engine.

Brings Cradle-style multi-objective active learning and diverse lead generation
to medicinal chemistry, fusing diverse foundation and graph models:
- **ChemBERTa** (`ChemBERTaModel`, `ChemBERTaForMaskedLM`, `ChemBERTaForMultiTaskRegression`)
- **MolFormer** (`MolFormerModel`, `MolFormerForMaskedLM`)
- **2D Graph MPNN** (`MPNNModel`)
- **Circular Morgan Fingerprints + Physicochemical Descriptors** (QED, Ro5, Veber, PAINS)

Workflow:
1. Define a `DrugDiscoveryProfile` (oral drug, CNS drug, fragment hit, or custom)
   and `DrugObjectiveSpec` list (e.g. potency pIC50, solubility logS, hERG safety).
2. Run **Round 0 (Zero-Shot)**: proposes diverse medicinal-chemistry bioisosteres,
   R-group analogs, and ChemBERTa/MolFormer MLM-infilled candidates filtered by
   Lipinski/Veber/PAINS and Tanimoto diversity.
3. Ingest wet-lab SAR assay results (`add_assay_results` / `load_assay_csv`).
4. Run **Rounds 1..N (Active Learning)**: fits a multi-modal `MolecularSurrogateEnsemble`
   with k-fold CV, performs multi-generation surrogate-guided evolutionary analog
   optimization, selects a Pareto-optimal exploit/explore diverse plate via
   NSGA-II + Tanimoto cutoff, and exports synthesis-ready 96-well CSV/SMI/JSON.
"""

import csv
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from keras import ops
import numpy as np

from keras_bio.design.lead_gen import compute_pareto_ranks
from keras_bio.design.surrogate import FitnessSurrogateEnsemble, ObjectiveSpec
from keras_bio.molecules.chemberta import ChemBERTaTokenizer
from keras_bio.molecules.featurizer import (
    compute_molecular_properties,
    compute_morgan_fingerprint,
    is_valid_smiles,
    tanimoto_similarity,
)
from keras_bio.molecules.molformer import MolFormerTokenizer

# Public medicinal-chemistry aliases for the shared multi-backend surrogate engine
DrugObjectiveSpec = ObjectiveSpec
MolecularSurrogateEnsemble = FitnessSurrogateEnsemble


# Common medicinal-chemistry R-group / bioisostere transforms on SMILES
_MEDCHEM_SUBSTITUTIONS: Tuple[Tuple[str, str], ...] = (
    # Halogen / fluorine scans (metabolic stability & potency)
    ("c1ccccc1", "c1ccc(F)cc1"),
    ("c1ccccc1", "c1ccc(Cl)cc1"),
    ("c1ccccc1", "c1ccc(C)cc1"),
    ("c1ccccc1", "c1ccc(OC)cc1"),
    ("c1ccccc1", "c1ccc(O)cc1"),
    ("c1ccccc1", "c1ccc(C#N)cc1"),
    ("c1ccccc1", "c1ccc(C(F)(F)F)cc1"),
    ("c1ccccc1", "c1ccncc1"),  # phenyl -> pyridine bioisostere
    ("c1ccccc1", "c1cnccn1"),  # phenyl -> pyrazine bioisostere
    ("c1ccccc1", "c1cc(F)ccc1F"),
    # Halogen swaps
    ("Cl", "F"),
    ("F", "Cl"),
    ("Cl", "C"),
    ("Br", "Cl"),
    # Ester / amide / acid bioisosteres
    ("C(=O)O", "C(=O)N"),
    ("C(=O)O", "C(=O)NC"),
    ("C(=O)O", "C(=O)OC"),
    ("C(=O)N", "C(=O)NC"),
    ("C(=O)N", "C(=O)N(C)C"),
    ("OC(=O)C", "NC(=O)C"),
    ("C(=O)Oc", "C(=O)Nc"),
    # Polar / solubilizing group swaps
    ("c1ccc(O)cc1", "c1ccc(OC)cc1"),
    ("c1ccc(O)cc1", "c1ccc(N)cc1"),
    ("c1ccc(O)cc1", "c1ccc(F)cc1"),
    ("c1ccc(O)cc1", "c1ccc(C#N)cc1"),
    ("c1ccc(C)cc1", "c1ccc(CC)cc1"),
    ("c1ccc(C)cc1", "c1ccc(OC)cc1"),
    ("c1ccc(C)cc1", "c1ccc(F)cc1"),
    # Chain homologation / methyl walk
    ("CC(=O)", "CCC(=O)"),
    ("CC(=O)", "FC(=O)"),
    ("CC(C)", "CC(C)(C)"),
    ("CC(C)", "CCC"),
    ("N(C)", "N(CC)"),
    ("N(C)", "NH"),
)


@dataclass
class DrugDiscoveryProfile:
    """Medicinal chemistry guardrails and target product profile (TPP).

    Args:
        name: Profile name (e.g. `"oral_drug"`, `"cns_drug"`, `"fragment_hit"`).
        min_mw: Minimum molecular weight (Da).
        max_mw: Maximum molecular weight (Da).
        min_clogp: Minimum estimated cLogP.
        max_clogp: Maximum estimated cLogP.
        max_tpsa: Maximum topological polar surface area (Angstrom^2).
        max_hbd: Maximum H-bond donor count.
        max_hba: Maximum H-bond acceptor count.
        max_rotatable_bonds: Maximum rotatable bond count.
        max_lipinski_violations: Maximum allowed Lipinski Ro5 violations.
        min_qed: Minimum Quantitative Estimate of Drug-likeness (QED).
        allow_structural_alerts: If False, rejects molecules triggering PAINS/reactive alerts.
        required_substrings: Optional SMILES fragments that every analog must retain.
    """

    name: str = "oral_drug"
    min_mw: float = 100.0
    max_mw: float = 500.0
    min_clogp: float = -1.5
    max_clogp: float = 5.0
    max_tpsa: float = 140.0
    max_hbd: int = 5
    max_hba: int = 10
    max_rotatable_bonds: int = 10
    max_lipinski_violations: int = 1
    min_qed: float = 0.30
    allow_structural_alerts: bool = False
    required_substrings: Tuple[str, ...] = ()

    @classmethod
    def oral_drug(cls, **overrides: Any) -> "DrugDiscoveryProfile":
        """Standard oral small-molecule drug profile (Lipinski Ro5 + Veber)."""
        return cls(name="oral_drug", **overrides)

    @classmethod
    def cns_drug(cls, **overrides: Any) -> "DrugDiscoveryProfile":
        """Stricter blood-brain barrier / CNS drug profile (Wager CNS MPO guidelines)."""
        defaults = dict(
            name="cns_drug",
            min_mw=120.0,
            max_mw=420.0,
            min_clogp=0.5,
            max_clogp=4.5,
            max_tpsa=90.0,
            max_hbd=3,
            max_hba=7,
            max_rotatable_bonds=7,
            max_lipinski_violations=0,
            min_qed=0.45,
        )
        defaults.update(overrides)
        return cls(**defaults)

    @classmethod
    def fragment_hit(cls, **overrides: Any) -> "DrugDiscoveryProfile":
        """Fragment-based drug discovery (FBDD) Rule-of-3 profile."""
        defaults = dict(
            name="fragment_hit",
            min_mw=80.0,
            max_mw=300.0,
            min_clogp=-1.0,
            max_clogp=3.0,
            max_tpsa=60.0,
            max_hbd=3,
            max_hba=6,
            max_rotatable_bonds=3,
            max_lipinski_violations=0,
            min_qed=0.35,
        )
        defaults.update(overrides)
        return cls(**defaults)

    def evaluate(self, smiles: str) -> Dict[str, Any]:
        """Evaluates a SMILES candidate against all TPP guardrails."""
        if not is_valid_smiles(smiles):
            return {"passes": False, "reasons": ["invalid_smiles"], "properties": {}}

        props = compute_molecular_properties(smiles)
        reasons: List[str] = []
        if props["mw"] < self.min_mw or props["mw"] > self.max_mw:
            reasons.append(f"mw={props['mw']:.1f} outside [{self.min_mw}, {self.max_mw}]")
        if props["clogp"] < self.min_clogp or props["clogp"] > self.max_clogp:
            reasons.append(
                f"clogp={props['clogp']:.2f} outside [{self.min_clogp}, {self.max_clogp}]"
            )
        if props["tpsa"] > self.max_tpsa:
            reasons.append(f"tpsa={props['tpsa']:.1f} > {self.max_tpsa}")
        if props["hbd"] > self.max_hbd:
            reasons.append(f"hbd={props['hbd']} > {self.max_hbd}")
        if props["hba"] > self.max_hba:
            reasons.append(f"hba={props['hba']} > {self.max_hba}")
        if props["rotatable_bonds"] > self.max_rotatable_bonds:
            reasons.append(
                f"rotatable_bonds={props['rotatable_bonds']} > {self.max_rotatable_bonds}"
            )
        if props["lipinski_violations"] > self.max_lipinski_violations:
            reasons.append(
                f"lipinski_violations={props['lipinski_violations']} > {self.max_lipinski_violations}"
            )
        if props["qed"] < self.min_qed:
            reasons.append(f"qed={props['qed']:.2f} < {self.min_qed}")
        if not self.allow_structural_alerts and props["num_alerts"] > 0:
            reasons.append(f"structural_alerts={props['structural_alerts']}")
        for sub in self.required_substrings:
            if sub not in smiles:
                reasons.append(f"missing_required_fragment={sub}")

        return {"passes": len(reasons) == 0, "reasons": reasons, "properties": props}


class MultiModalMoleculeFeaturizer:
    """Fuses multi-model representations for small-molecule SAR surrogate modeling.

    Combines any subset of:
    - Circular Morgan/ECFP4 fingerprints (`fp_bits`)
    - Physicochemical descriptors (MW, cLogP, TPSA, HBD, HBA, RotB, Rings, Fsp3, QED)
    - **ChemBERTa** encoder embeddings (`chemberta_model`) and/or 199-task MTR predictions (`chemberta_mtr_model`)
    - **MolFormer** linear-attention encoder embeddings (`molformer_model`)
    - **2D Graph MPNN** structural embeddings (`mpnn_model`)

    Exposes `.featurize(smiles_list) -> np.ndarray` for direct compatibility with
    `MolecularSurrogateEnsemble` (`FitnessSurrogateEnsemble`).
    """

    def __init__(
        self,
        chemberta_model: Optional[Any] = None,
        chemberta_tokenizer: Optional[ChemBERTaTokenizer] = None,
        chemberta_mtr_model: Optional[Any] = None,
        molformer_model: Optional[Any] = None,
        molformer_tokenizer: Optional[MolFormerTokenizer] = None,
        mpnn_model: Optional[Any] = None,
        use_morgan_fp: bool = True,
        fp_radius: int = 2,
        fp_bits: int = 256,
        use_descriptors: bool = True,
        batch_size: int = 32,
    ):
        self.chemberta_model = chemberta_model
        self.chemberta_tokenizer = chemberta_tokenizer or ChemBERTaTokenizer()
        self.chemberta_mtr_model = chemberta_mtr_model
        self.molformer_model = molformer_model
        self.molformer_tokenizer = molformer_tokenizer or MolFormerTokenizer()
        self.mpnn_model = mpnn_model
        self.use_morgan_fp = use_morgan_fp
        self.fp_radius = fp_radius
        self.fp_bits = fp_bits
        self.use_descriptors = use_descriptors
        self.batch_size = batch_size
        self._cache: Dict[str, np.ndarray] = {}

    @staticmethod
    def _l2_norm(arr: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(arr, axis=-1, keepdims=True)
        return arr / np.maximum(norm, 1e-8)

    def _descriptor_features(self, smiles_list: List[str]) -> np.ndarray:
        rows = []
        for s in smiles_list:
            p = compute_molecular_properties(s)
            rows.append(
                [
                    p["mw"] / 500.0,
                    p["heavy_atoms"] / 40.0,
                    p["hbd"] / 5.0,
                    p["hba"] / 10.0,
                    p["tpsa"] / 140.0,
                    p["clogp"] / 5.0,
                    p["rotatable_bonds"] / 10.0,
                    p["num_rings"] / 5.0,
                    p["fraction_csp3"],
                    p["qed"],
                    float(p["num_alerts"]),
                ]
            )
        return np.asarray(rows, dtype=np.float32)

    def _morgan_features(self, smiles_list: List[str]) -> np.ndarray:
        return np.stack(
            [
                compute_morgan_fingerprint(s, radius=self.fp_radius, n_bits=self.fp_bits)
                for s in smiles_list
            ],
            axis=0,
        ).astype(np.float32)

    def _embed_chemberta(self, smiles_list: List[str]) -> np.ndarray:
        chunks = []
        backbone = getattr(self.chemberta_model, "roberta", self.chemberta_model)
        for i in range(0, len(smiles_list), self.batch_size):
            sub = smiles_list[i : i + self.batch_size]
            emb = backbone.embed(
                sub, tokenizer=self.chemberta_tokenizer, pooling="mean", normalize=True
            )
            chunks.append(ops.convert_to_numpy(emb))
        return np.concatenate(chunks, axis=0).astype(np.float32)

    def _embed_chemberta_mtr(self, smiles_list: List[str]) -> np.ndarray:
        chunks = []
        for i in range(0, len(smiles_list), self.batch_size):
            sub = smiles_list[i : i + self.batch_size]
            preds = self.chemberta_mtr_model.predict_properties(
                sub, tokenizer=self.chemberta_tokenizer, denormalize=False
            )
            chunks.append(self._l2_norm(preds))
        return np.concatenate(chunks, axis=0).astype(np.float32)

    def _embed_molformer(self, smiles_list: List[str]) -> np.ndarray:
        chunks = []
        backbone = getattr(self.molformer_model, "molformer", self.molformer_model)
        for i in range(0, len(smiles_list), self.batch_size):
            sub = smiles_list[i : i + self.batch_size]
            emb = backbone.embed(
                sub, tokenizer=self.molformer_tokenizer, pooling="mean", normalize=True
            )
            chunks.append(ops.convert_to_numpy(emb))
        return np.concatenate(chunks, axis=0).astype(np.float32)

    def _embed_mpnn(self, smiles_list: List[str]) -> np.ndarray:
        chunks = []
        for i in range(0, len(smiles_list), self.batch_size):
            sub = smiles_list[i : i + self.batch_size]
            emb = self.mpnn_model.embed_smiles(sub, normalize=True)
            chunks.append(ops.convert_to_numpy(emb))
        return np.concatenate(chunks, axis=0).astype(np.float32)

    def featurize(self, smiles_list: Sequence[str]) -> np.ndarray:
        """Returns cached float32 feature matrix `(N, D_total)` for SMILES inputs."""
        clean = [s.strip() for s in smiles_list]
        missing = [s for s in dict.fromkeys(clean) if s not in self._cache]

        if missing:
            blocks: List[np.ndarray] = []
            if self.use_descriptors:
                blocks.append(self._descriptor_features(missing))
            if self.use_morgan_fp:
                blocks.append(self._morgan_features(missing))
            if self.chemberta_model is not None:
                blocks.append(self._embed_chemberta(missing))
            if self.chemberta_mtr_model is not None:
                blocks.append(self._embed_chemberta_mtr(missing))
            if self.molformer_model is not None:
                blocks.append(self._embed_molformer(missing))
            if self.mpnn_model is not None:
                blocks.append(self._embed_mpnn(missing))

            fused = np.concatenate(blocks, axis=-1).astype(np.float32)
            for s, vec in zip(missing, fused):
                self._cache[s] = vec

        return np.stack([self._cache[s] for s in clean], axis=0)


def _generate_medchem_analogs(
    seed_smiles: Sequence[str],
    max_per_seed: int = 24,
    rng: Optional[np.random.Generator] = None,
) -> List[str]:
    """Generates chemically valid bioisostere & R-group analogs from seed SMILES."""
    rng = rng if rng is not None else np.random.default_rng(42)
    analogs: List[str] = []
    seen = set(seed_smiles)

    for seed in seed_smiles:
        produced = 0
        # 1. Single-step medicinal chemistry bioisostere & halogen/R-group transforms
        idxs = list(range(len(_MEDCHEM_SUBSTITUTIONS)))
        rng.shuffle(idxs)
        for idx in idxs:
            src, dst = _MEDCHEM_SUBSTITUTIONS[idx]
            if src in seed:
                cand = seed.replace(src, dst, 1)
                if cand not in seen and is_valid_smiles(cand):
                    seen.add(cand)
                    analogs.append(cand)
                    produced += 1
                    if produced >= max_per_seed:
                        break

        # 2. Aromatic ring nitrogen walk (`c` -> `n` on aromatic carbons)
        if produced < max_per_seed:
            c_positions = [i for i, ch in enumerate(seed) if ch == "c"]
            rng.shuffle(c_positions)
            for pos in c_positions[:4]:
                cand = seed[:pos] + "n" + seed[pos + 1 :]
                if cand not in seen and is_valid_smiles(cand):
                    seen.add(cand)
                    analogs.append(cand)
                    produced += 1

        # 3. Peripheral substituent attachment on aromatic rings (`cc` -> `c(R)c`)
        if produced < max_per_seed and "cc" in seed:
            for r_group in ("F", "Cl", "C", "OC", "O", "C#N"):
                cand = seed.replace("cc", f"c({r_group})c", 1)
                if cand not in seen and is_valid_smiles(cand):
                    seen.add(cand)
                    analogs.append(cand)
                    produced += 1
                    if produced >= max_per_seed:
                        break
    return analogs


def _generate_mlm_infill_analogs(
    seed_smiles: Sequence[str],
    mlm_model: Any,
    tokenizer: Any,
    mask_token: str,
    top_k: int = 4,
    max_positions_per_seed: int = 4,
    rng: Optional[np.random.Generator] = None,
) -> List[str]:
    """Generates valid SMILES analogs via masked language model atom/group infilling."""
    rng = rng if rng is not None else np.random.default_rng(42)
    analogs: List[str] = []
    seen = set(seed_smiles)

    for seed in seed_smiles:
        tokens = tokenizer.tokenize(seed)
        # Prefer masking heteroatoms, halogens, and aromatic carbons (avoid structural parens/digits)
        candidate_pos = [
            i
            for i, t in enumerate(tokens)
            if t in ("C", "c", "N", "n", "O", "o", "F", "Cl", "S", "Br")
        ]
        if not candidate_pos:
            continue
        rng.shuffle(candidate_pos)
        for pos in candidate_pos[:max_positions_per_seed]:
            masked_smi = "".join(tokens[:pos] + [mask_token] + tokens[pos + 1 :])
            preds = mlm_model.predict_masked(masked_smi, tokenizer=tokenizer, top_k=top_k)
            if not preds:
                continue
            for tok_str, _ in preds[0]:
                if tok_str in tokenizer.special_tokens or tok_str == tokens[pos]:
                    continue
                if tok_str not in (
                    "C", "c", "N", "n", "O", "o", "S", "s", "F", "Cl", "Br", "P",
                    "[nH]", "[O-]", "[C@H]", "[C@@H]",
                ):
                    continue
                cand = "".join(tokens[:pos] + [tok_str] + tokens[pos + 1 :])
                if cand not in seen and is_valid_smiles(cand):
                    seen.add(cand)
                    analogs.append(cand)
    return analogs


def propose_analog_candidates(
    seed_smiles: Sequence[str],
    profile: Optional[DrugDiscoveryProfile] = None,
    chemberta_mlm: Optional[Any] = None,
    chemberta_tokenizer: Optional[ChemBERTaTokenizer] = None,
    molformer_mlm: Optional[Any] = None,
    molformer_tokenizer: Optional[MolFormerTokenizer] = None,
    max_candidates: int = 64,
    exclude_smiles: Optional[Sequence[str]] = None,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Proposes chemically valid, TPP-compliant small-molecule analogs from multiple models.

    Combines medicinal-chemistry bioisostere/R-group edits with **ChemBERTa MLM**
    and **MolFormer MLM** masked infilling, annotating each candidate with its
    origin source, physicochemical descriptors, and zero-shot PLL consensus score.
    """
    rng = np.random.default_rng(seed)
    excluded = set(exclude_smiles or ())
    proposals: Dict[str, str] = {}

    # 1. Med-chem bioisosteres & R-group analogs (1-step and 2-step combinations)
    step1 = _generate_medchem_analogs(seed_smiles, max_per_seed=16, rng=rng)
    for s in step1:
        if s not in excluded:
            proposals.setdefault(s, "medchem_bioisostere")

    if step1:
        step2 = _generate_medchem_analogs(
            step1[: min(8, len(step1))], max_per_seed=6, rng=rng
        )
        for s in step2:
            if s not in excluded:
                proposals.setdefault(s, "medchem_combinatorial")

    # 2. ChemBERTa MLM masked SMILES infilling
    if chemberta_mlm is not None:
        cb_tok = chemberta_tokenizer or ChemBERTaTokenizer()
        cb_analogs = _generate_mlm_infill_analogs(
            seed_smiles,
            chemberta_mlm,
            cb_tok,
            mask_token=cb_tok.mask_token,
            top_k=4,
            max_positions_per_seed=3,
            rng=rng,
        )
        for s in cb_analogs:
            if s not in excluded:
                proposals.setdefault(s, "chemberta_mlm")

    # 3. MolFormer MLM masked SMILES infilling
    if molformer_mlm is not None:
        mf_tok = molformer_tokenizer or MolFormerTokenizer()
        mf_analogs = _generate_mlm_infill_analogs(
            seed_smiles,
            molformer_mlm,
            mf_tok,
            mask_token=mf_tok.mask_token,
            top_k=4,
            max_positions_per_seed=3,
            rng=rng,
        )
        for s in mf_analogs:
            if s not in excluded:
                proposals.setdefault(s, "molformer_mlm")

    # Filter & score candidates
    results: List[Dict[str, Any]] = []
    for smi, source in proposals.items():
        if profile is not None:
            check = profile.evaluate(smi)
            if not check["passes"]:
                continue
            props = check["properties"]
        else:
            if not is_valid_smiles(smi):
                continue
            props = compute_molecular_properties(smi)

        scores: List[float] = [props["qed"]]
        cb_pll = None
        mf_pll = None
        if chemberta_mlm is not None:
            cb_tok = chemberta_tokenizer or ChemBERTaTokenizer()
            cb_pll = chemberta_mlm.score_smiles(smi, tokenizer=cb_tok)
            scores.append(cb_pll)
        if molformer_mlm is not None:
            mf_tok = molformer_tokenizer or MolFormerTokenizer()
            mf_pll = molformer_mlm.score_smiles(smi, tokenizer=mf_tok)
            scores.append(mf_pll)

        results.append(
            {
                "smiles": smi,
                "source": source,
                "properties": props,
                "chemberta_pll": cb_pll,
                "molformer_pll": mf_pll,
                "zero_shot_score": float(np.mean(scores)),
            }
        )

    results.sort(key=lambda r: r["zero_shot_score"], reverse=True)
    return results[:max_candidates]


def select_diverse_drug_library(
    candidates: Sequence[Dict[str, Any]],
    objective_matrix: np.ndarray,
    acquisition_scores: np.ndarray,
    library_size: int = 16,
    explore_fraction: float = 0.25,
    max_tanimoto: float = 0.85,
) -> List[Dict[str, Any]]:
    """Selects a Pareto-optimal, chemically diverse synthesis library.

    Uses exact NSGA-II non-dominated sorting on `objective_matrix` (higher is
    better along every column), splits budget between Pareto-front exploitation
    and high-acquisition exploration, and enforces chemical diversity via a
    Morgan/ECFP4 Tanimoto ceiling (`max_tanimoto`).
    """
    n = len(candidates)
    if n == 0:
        return []

    ranks = compute_pareto_ranks(
        objective_matrix,
        directions=["maximize"] * objective_matrix.shape[1],
    )
    fps = [compute_morgan_fingerprint(c["smiles"], radius=2, n_bits=512) for c in candidates]

    n_explore = int(round(library_size * explore_fraction))
    n_exploit = max(1, library_size - n_explore)

    # Exploit order: lowest Pareto rank first, then highest acquisition score
    exploit_order = sorted(
        range(n), key=lambda i: (int(ranks[i]), -float(acquisition_scores[i]))
    )
    explore_order = sorted(range(n), key=lambda i: -float(acquisition_scores[i]))

    selected_indices: List[int] = []
    selected_fps: List[np.ndarray] = []
    buckets: Dict[int, str] = {}

    def _try_add(idx: int, bucket: str, enforce_tanimoto: bool) -> bool:
        if idx in buckets:
            return False
        if enforce_tanimoto and selected_fps:
            max_sim = max(tanimoto_similarity(fps[idx], fp) for fp in selected_fps)
            if max_sim > max_tanimoto:
                return False
        selected_indices.append(idx)
        selected_fps.append(fps[idx])
        buckets[idx] = bucket
        return True

    for idx in exploit_order:
        if len(selected_indices) >= n_exploit:
            break
        _try_add(idx, "exploit_pareto", enforce_tanimoto=True)

    for idx in explore_order:
        if len(selected_indices) >= library_size:
            break
        _try_add(idx, "explore_acquisition", enforce_tanimoto=True)

    # Relax Tanimoto cap if pool is small so caller still gets requested count
    if len(selected_indices) < min(library_size, n):
        for idx in exploit_order:
            if len(selected_indices) >= library_size:
                break
            _try_add(idx, "exploit_relaxed", enforce_tanimoto=False)

    out: List[Dict[str, Any]] = []
    for idx in selected_indices:
        item = dict(candidates[idx])
        item["pareto_rank"] = int(ranks[idx])
        item["acquisition_score"] = float(acquisition_scores[idx])
        item["selection_bucket"] = buckets[idx]
        out.append(item)
    return out


@dataclass
class DrugCampaignConfig:
    """Configuration for a multi-round small-molecule DBTL drug discovery campaign."""

    campaign_name: str = "SmallMoleculeLeadOpt"
    library_size: int = 12
    explore_fraction: float = 0.25
    max_tanimoto: float = 0.85
    acquisition: str = "ucb"
    ucb_beta: float = 1.5
    ensemble_size: int = 4
    surrogate_hidden_dim: int = 64
    surrogate_epochs: int = 40
    evolution_generations: int = 2
    candidate_pool_size: int = 64
    seed: int = 42


class DrugDiscoveryCampaign:
    """End-to-end multi-round DBTL small-molecule lead optimization campaign.

    Supports:
    - **Round 0 (Zero-Shot)**: multi-model candidate proposal (MedChem bioisosteres +
      ChemBERTa MLM + MolFormer MLM) ranked by QED + language-model consensus.
    - **Wet-Lab Assay Ingestion**: `add_assay_results(...)` / `load_assay_csv(...)`.
    - **Rounds 1..N (Active Learning)**: multi-modal surrogate ensemble fusing
      ChemBERTa + MolFormer + 2D MPNN + Morgan fingerprints + descriptors,
      evolutionary analog search, NSGA-II Pareto + Tanimoto-diverse plate selection.
    - **Synthesis-Ready Export**: 96-well plate CSV, `.smi` file, and JSON summary.
    """

    def __init__(
        self,
        lead_smiles: Sequence[str],
        objectives: Sequence[DrugObjectiveSpec],
        profile: Optional[DrugDiscoveryProfile] = None,
        config: Optional[DrugCampaignConfig] = None,
        featurizer: Optional[MultiModalMoleculeFeaturizer] = None,
        chemberta_mlm: Optional[Any] = None,
        chemberta_tokenizer: Optional[ChemBERTaTokenizer] = None,
        molformer_mlm: Optional[Any] = None,
        molformer_tokenizer: Optional[MolFormerTokenizer] = None,
    ):
        self.lead_smiles = [s.strip() for s in lead_smiles]
        if not self.lead_smiles:
            raise ValueError("lead_smiles must contain at least one starting SMILES.")
        self.objectives = list(objectives)
        self.profile = profile or DrugDiscoveryProfile.oral_drug()
        self.config = config or DrugCampaignConfig()
        self.featurizer = featurizer or MultiModalMoleculeFeaturizer()
        self.chemberta_mlm = chemberta_mlm
        self.chemberta_tokenizer = chemberta_tokenizer or ChemBERTaTokenizer()
        self.molformer_mlm = molformer_mlm
        self.molformer_tokenizer = molformer_tokenizer or MolFormerTokenizer()

        self.assay_smiles: List[str] = []
        self.assay_targets: Dict[str, List[float]] = {
            obj.name: [] for obj in self.objectives
        }
        self.round_history: List[Dict[str, Any]] = []
        self.surrogate: Optional[MolecularSurrogateEnsemble] = None

    def add_assay_results(
        self,
        smiles_list: Sequence[str],
        measurements: Dict[str, Sequence[float]],
    ) -> None:
        """Ingests wet-lab SAR assay measurements for one or more tested compounds."""
        n = len(smiles_list)
        for obj in self.objectives:
            if obj.name not in measurements:
                raise KeyError(f"Missing assay measurements for objective '{obj.name}'.")
            if len(measurements[obj.name]) != n:
                raise ValueError(
                    f"Length mismatch for objective '{obj.name}': expected {n}, "
                    f"got {len(measurements[obj.name])}."
                )

        for i, smi in enumerate(smiles_list):
            self.assay_smiles.append(smi.strip())
            for obj in self.objectives:
                self.assay_targets[obj.name].append(float(measurements[obj.name][i]))

    def load_assay_csv(
        self,
        csv_path: str,
        smiles_column: str = "smiles",
    ) -> int:
        """Loads wet-lab assay data from a CSV file with `smiles` and objective columns."""
        smiles_list: List[str] = []
        meas: Dict[str, List[float]] = {obj.name: [] for obj in self.objectives}
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                smi = row[smiles_column].strip()
                if not smi or not is_valid_smiles(smi):
                    continue
                smiles_list.append(smi)
                for obj in self.objectives:
                    meas[obj.name].append(float(row[obj.name]))
        self.add_assay_results(smiles_list, meas)
        return len(smiles_list)

    def _assign_plate_wells(
        self, selected: List[Dict[str, Any]], round_idx: int
    ) -> List[Dict[str, Any]]:
        lead_fps = [compute_morgan_fingerprint(s, radius=2, n_bits=512) for s in self.lead_smiles]
        rows = "ABCDEFGH"
        for i, item in enumerate(selected):
            row_ch = rows[(i // 12) % 8]
            col_num = (i % 12) + 1
            item["well_id"] = f"{row_ch}{col_num:02d}"
            item["compound_id"] = f"{self.config.campaign_name}_R{round_idx}_C{i + 1:03d}"
            fp = compute_morgan_fingerprint(item["smiles"], radius=2, n_bits=512)
            item["max_tanimoto_to_lead"] = round(
                max(tanimoto_similarity(fp, lfp) for lfp in lead_fps), 4
            )
        return selected

    def run_round(self) -> Dict[str, Any]:
        """Executes the next DBTL round (zero-shot if no assay data, active learning otherwise)."""
        round_idx = len(self.round_history)
        tested_set = set(self.assay_smiles)
        seed_val = self.config.seed + round_idx * 101

        if len(self.assay_smiles) < 4:
            # Round 0: Zero-Shot Multi-Model Lead Generation
            pool = propose_analog_candidates(
                self.lead_smiles,
                profile=self.profile,
                chemberta_mlm=self.chemberta_mlm,
                chemberta_tokenizer=self.chemberta_tokenizer,
                molformer_mlm=self.molformer_mlm,
                molformer_tokenizer=self.molformer_tokenizer,
                max_candidates=self.config.candidate_pool_size,
                exclude_smiles=tested_set,
                seed=seed_val,
            )
            if not pool:
                raise RuntimeError("No valid candidates passed DrugDiscoveryProfile filters.")

            # Multi-objective zero-shot Pareto matrix: [QED, -MW_penalty, zero_shot_score]
            obj_mat = np.stack(
                [
                    np.array([c["properties"]["qed"] for c in pool], dtype=np.float32),
                    np.array(
                        [-abs(c["properties"]["clogp"] - 2.5) for c in pool],
                        dtype=np.float32,
                    ),
                    np.array([c["zero_shot_score"] for c in pool], dtype=np.float32),
                ],
                axis=-1,
            )
            acq = np.array([c["zero_shot_score"] for c in pool], dtype=np.float32)

            selected = select_diverse_drug_library(
                pool,
                objective_matrix=obj_mat,
                acquisition_scores=acq,
                library_size=self.config.library_size,
                explore_fraction=self.config.explore_fraction,
                max_tanimoto=self.config.max_tanimoto,
            )
            selected = self._assign_plate_wells(selected, round_idx)
            summary = {
                "round": round_idx,
                "mode": "zero_shot",
                "num_assay_samples": len(self.assay_smiles),
                "candidate_pool_size": len(pool),
                "selected": selected,
                "surrogate_cv": None,
            }
            self.round_history.append(summary)
            return summary

        # Rounds 1..N: Fit Multi-Modal Surrogate Ensemble + Active Learning
        self.surrogate = MolecularSurrogateEnsemble(
            objectives=self.objectives,
            featurizer=self.featurizer,
            num_members=self.config.ensemble_size,
            hidden_dim=self.config.surrogate_hidden_dim,
        )
        y_dict = {
            k: np.asarray(v, dtype=np.float32) for k, v in self.assay_targets.items()
        }
        cv_folds = min(3, max(2, len(self.assay_smiles) // 2))
        cv_metrics = self.surrogate.cross_validate(
            self.assay_smiles,
            y_dict,
            k_folds=cv_folds,
            epochs=self.config.surrogate_epochs,
            seed=seed_val,
        )
        self.surrogate.fit(
            self.assay_smiles,
            y_dict,
            epochs=self.config.surrogate_epochs,
            seed=seed_val,
        )

        # Pick top measured compounds as evolutionary parents via standardized desirability
        measured_desir = np.zeros((len(self.assay_smiles),), dtype=np.float64)
        for obj in self.objectives:
            vals = y_dict[obj.name].astype(np.float64)
            z = (vals - vals.mean()) / max(float(vals.std()), 1e-6)
            sign = 1.0 if obj.direction == "maximize" else -1.0
            measured_desir += float(obj.weight) * sign * z
        top_parent_idx = np.argsort(measured_desir)[::-1][: min(6, len(self.assay_smiles))]
        parents = [self.assay_smiles[int(i)] for i in top_parent_idx]

        # Multi-generation surrogate-guided evolutionary analog exploration
        pool_map: Dict[str, Dict[str, Any]] = {}
        current_parents = list(dict.fromkeys(parents + self.lead_smiles[:2]))
        for gen in range(self.config.evolution_generations):
            gen_cands = propose_analog_candidates(
                current_parents,
                profile=self.profile,
                chemberta_mlm=self.chemberta_mlm if gen == 0 else None,
                chemberta_tokenizer=self.chemberta_tokenizer,
                molformer_mlm=self.molformer_mlm if gen == 0 else None,
                molformer_tokenizer=self.molformer_tokenizer,
                max_candidates=self.config.candidate_pool_size,
                exclude_smiles=tested_set,
                seed=seed_val + gen * 17,
            )
            for c in gen_cands:
                pool_map.setdefault(c["smiles"], c)
            if not pool_map:
                break
            all_smis = list(pool_map.keys())
            acq_vals = self.surrogate.compute_acquisition(
                all_smis,
                strategy=self.config.acquisition,
                beta=self.config.ucb_beta,
                seed=seed_val + gen,
            )["acquisition"]
            best_gen = np.argsort(acq_vals)[::-1][: min(6, len(all_smis))]
            current_parents = [all_smis[int(i)] for i in best_gen]

        pool = list(pool_map.values())
        if not pool:
            raise RuntimeError("Evolutionary search produced no valid unseen candidates.")

        pool_smiles = [c["smiles"] for c in pool]
        acq_res = self.surrogate.compute_acquisition(
            pool_smiles,
            strategy=self.config.acquisition,
            beta=self.config.ucb_beta,
            seed=seed_val,
        )
        pred_mean = acq_res["mean"]
        pred_std = acq_res["std"]
        acq_scores = acq_res["acquisition"]

        # Build maximize-oriented objective matrix for NSGA-II Pareto ranking
        obj_cols: List[np.ndarray] = []
        for obj in self.objectives:
            vals = pred_mean[obj.name]
            if obj.direction == "maximize":
                obj_cols.append(vals)
            else:
                obj_cols.append(-vals)
        obj_matrix = np.stack(obj_cols, axis=-1)

        for i, c in enumerate(pool):
            c["predicted_mean"] = {
                obj.name: round(float(pred_mean[obj.name][i]), 4)
                for obj in self.objectives
            }
            c["predicted_std"] = {
                obj.name: round(float(pred_std[obj.name][i]), 4)
                for obj in self.objectives
            }

        selected = select_diverse_drug_library(
            pool,
            objective_matrix=obj_matrix,
            acquisition_scores=acq_scores,
            library_size=self.config.library_size,
            explore_fraction=self.config.explore_fraction,
            max_tanimoto=self.config.max_tanimoto,
        )
        selected = self._assign_plate_wells(selected, round_idx)
        summary = {
            "round": round_idx,
            "mode": "active_learning",
            "num_assay_samples": len(self.assay_smiles),
            "candidate_pool_size": len(pool),
            "selected": selected,
            "surrogate_cv": cv_metrics,
        }
        self.round_history.append(summary)
        return summary

    def export_round(
        self,
        round_summary: Dict[str, Any],
        output_dir: str,
    ) -> Dict[str, str]:
        """Exports synthesis-ready 96-well plate CSV, SMILES `.smi`, and JSON summary."""
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        selected = round_summary["selected"]

        # 1. Plate CSV
        csv_file = out_path / "library.csv"
        fieldnames = [
            "well_id",
            "compound_id",
            "smiles",
            "source",
            "selection_bucket",
            "pareto_rank",
            "acquisition_score",
            "max_tanimoto_to_lead",
            "mw",
            "clogp",
            "tpsa",
            "hbd",
            "hba",
            "qed",
            "passes_ro5",
            "num_alerts",
        ]
        for obj in self.objectives:
            fieldnames.extend([f"pred_{obj.name}_mean", f"pred_{obj.name}_std"])

        with open(csv_file, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for item in selected:
                props = item["properties"]
                row: Dict[str, Any] = {
                    "well_id": item["well_id"],
                    "compound_id": item["compound_id"],
                    "smiles": item["smiles"],
                    "source": item["source"],
                    "selection_bucket": item["selection_bucket"],
                    "pareto_rank": item["pareto_rank"],
                    "acquisition_score": round(float(item["acquisition_score"]), 4),
                    "max_tanimoto_to_lead": item["max_tanimoto_to_lead"],
                    "mw": props["mw"],
                    "clogp": props["clogp"],
                    "tpsa": props["tpsa"],
                    "hbd": props["hbd"],
                    "hba": props["hba"],
                    "qed": props["qed"],
                    "passes_ro5": props["passes_ro5"],
                    "num_alerts": props["num_alerts"],
                }
                pm = item.get("predicted_mean", {})
                ps = item.get("predicted_std", {})
                for obj in self.objectives:
                    row[f"pred_{obj.name}_mean"] = pm.get(obj.name, "")
                    row[f"pred_{obj.name}_std"] = ps.get(obj.name, "")
                writer.writerow(row)

        # 2. SMILES file (.smi)
        smi_file = out_path / "library.smi"
        with open(smi_file, "w", encoding="utf-8") as f:
            for item in selected:
                f.write(f"{item['smiles']}\t{item['compound_id']}\n")

        # 3. JSON summary
        json_file = out_path / "round_summary.json"
        with open(json_file, "w", encoding="utf-8") as f:
            json.dump(round_summary, f, indent=2, default=str)

        return {
            "library_csv": str(csv_file),
            "library_smi": str(smi_file),
            "round_summary_json": str(json_file),
        }
