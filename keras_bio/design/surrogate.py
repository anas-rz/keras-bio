"""Multi-backend, multi-objective Keras 3 fitness surrogate ensemble & Bayesian acquisition.

Supports fusing embeddings from diverse protein foundation models (ESM-2, ProtT5,
ProGen2) together with site-specific mutation and biophysical features to train
uncertainty-aware Deep Ensembles for multi-round active learning (DBTL).
"""

from dataclasses import asdict, dataclass
import json
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import keras
from keras import layers, ops
import numpy as np

from keras_bio.design.scoring import compute_biophysical_properties
from keras_bio.protein.esm2.tokenizer import ESMTokenizer
from keras_bio.protein.progen2.tokenizer import ProGen2Tokenizer
from keras_bio.protein.prot_t5.tokenizer import ProtT5Tokenizer

_AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
_AA_INDEX = {aa: i for i, aa in enumerate(_AA_ORDER)}
# Per-residue biophysical embedding: (normalized hydropathy, charge, aromaticity, relative volume)
_AA_PHYSCHEM: Dict[str, Tuple[float, float, float, float]] = {
    "A": (0.40, 0.0, 0.0, 0.25), "R": (-1.00, 1.0, 0.0, 0.85),
    "N": (-0.78, 0.0, 0.0, 0.45), "D": (-0.78, -1.0, 0.0, 0.45),
    "C": (0.56, 0.0, 0.0, 0.35), "Q": (-0.78, 0.0, 0.0, 0.60),
    "E": (-0.78, -1.0, 0.0, 0.60), "G": (-0.09, 0.0, 0.0, 0.10),
    "H": (-0.71, 0.5, 0.5, 0.65), "I": (1.00, 0.0, 0.0, 0.70),
    "L": (0.84, 0.0, 0.0, 0.70), "K": (-0.87, 1.0, 0.0, 0.75),
    "M": (0.42, 0.0, 0.0, 0.70), "F": (0.62, 0.0, 1.0, 0.85),
    "P": (-0.36, 0.0, 0.0, 0.40), "S": (-0.18, 0.0, 0.0, 0.25),
    "T": (-0.16, 0.0, 0.0, 0.40), "W": (-0.20, 0.0, 1.0, 1.00),
    "Y": (-0.29, 0.0, 1.0, 0.85), "V": (0.93, 0.0, 0.0, 0.55),
}


@dataclass
class ObjectiveSpec:
    """Defines a single optimization objective or constraint in a protein design campaign.

    Args:
        name: Assay/property name (e.g. `"activity"`, `"thermostability"`, `"solubility"`).
        direction: `"maximize"` or `"minimize"`.
        weight: Relative scalarization weight for multi-objective acquisition (default `1.0`).
        threshold: Optional minimum (if maximizing) or maximum (if minimizing) target threshold
            acting as a constraint penalty.
    """

    name: str
    direction: str = "maximize"
    weight: float = 1.0
    threshold: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ObjectiveSpec":
        return cls(**d)


def _spearman_corr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Pure NumPy Spearman rank correlation (handles ties via average ranks)."""
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    n = y_true.shape[0]
    if n < 2:
        return 0.0

    def _rankdata(a: np.ndarray) -> np.ndarray:
        order = np.argsort(a, kind="mergesort")
        ranks = np.empty(n, dtype=np.float64)
        sorted_a = a[order]
        i = 0
        while i < n:
            j = i + 1
            while j < n and sorted_a[j] == sorted_a[i]:
                j += 1
            avg_rank = 0.5 * (i + j - 1) + 1.0
            ranks[order[i:j]] = avg_rank
            i = j
        return ranks

    rt = _rankdata(y_true)
    rp = _rankdata(y_pred)
    return _pearson_corr(rt, rp)


def _pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    if a.shape[0] < 2:
        return 0.0
    da = a - np.mean(a)
    db = b - np.mean(b)
    denom = float(np.sqrt(np.sum(da * da) * np.sum(db * db)))
    if denom < 1e-12:
        return 0.0
    return float(np.sum(da * db) / denom)


def _normal_pdf(z: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def _normal_cdf(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.vectorize(math.erf)(z / math.sqrt(2.0)))


class MultiModelSequenceFeaturizer:
    """Extracts fused, L2-normalized multi-model representations for protein variants.

    Combines any available subset of:
    - `esm2_model` (`ESM2Model` or `ESM2ForMaskedLM`)
    - `prott5_model` (`ProtT5EncoderModel`)
    - `progen2_model` (`ProGen2Model` or `ProGen2ForCausalLM`)
    with site-specific mutation encodings (relative to `wildtype_sequence` at
    `mutable_positions`) and physicochemical descriptors.
    """

    def __init__(
        self,
        wildtype_sequence: Optional[str] = None,
        mutable_positions: Optional[Sequence[int]] = None,
        esm2_model: Optional[Any] = None,
        prott5_model: Optional[Any] = None,
        progen2_model: Optional[Any] = None,
        batch_size: int = 16,
    ):
        self.wildtype_sequence = wildtype_sequence.strip().upper() if wildtype_sequence else None
        self.mutable_positions = list(mutable_positions) if mutable_positions is not None else None
        self.esm2_model = esm2_model
        self.prott5_model = prott5_model
        self.progen2_model = progen2_model
        self.batch_size = int(batch_size)
        self._esm_tok = ESMTokenizer() if esm2_model is not None else None
        self._t5_tok = ProtT5Tokenizer() if prott5_model is not None else None
        self._pg_tok = ProGen2Tokenizer() if progen2_model is not None else None
        self._cache: Dict[str, np.ndarray] = {}

    @staticmethod
    def _l2_norm(arr: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(arr, axis=-1, keepdims=True)
        return (arr / np.maximum(norms, 1e-8)).astype(np.float32)

    def _physicochemical_features(self, sequences: Sequence[str]) -> np.ndarray:
        feats = []
        for seq in sequences:
            s = seq.strip().upper()
            n = max(len(s), 1)
            comp = np.zeros((20,), dtype=np.float32)
            for ch in s:
                idx = _AA_INDEX.get(ch)
                if idx is not None:
                    comp[idx] += 1.0 / n
            props = compute_biophysical_properties(s)
            scalar = np.array(
                [
                    props["gravy"] / 4.5,
                    (props["isoelectric_point"] - 7.0) / 7.0,
                    props["net_charge_ph74"] / max(n, 1),
                    props["aromaticity"],
                    props["cysteine_count"] / max(n, 1),
                    props["max_hydrophobic_stretch"] / 10.0,
                ],
                dtype=np.float32,
            )
            feats.append(np.concatenate([comp, scalar], axis=0))
        return np.stack(feats, axis=0)

    def _site_mutation_features(self, sequences: Sequence[str]) -> Optional[np.ndarray]:
        """Site-specific one-hot + physicochemical encoding over mutable positions."""
        if self.wildtype_sequence is None:
            return None
        wt_len = len(self.wildtype_sequence)
        positions = (
            self.mutable_positions
            if self.mutable_positions is not None
            else list(range(wt_len))
        )
        # Keep feature dimension compact for very long proteins (cap at 64 focus positions)
        if len(positions) > 64:
            positions = positions[:64]

        out = np.zeros((len(sequences), len(positions) * 24), dtype=np.float32)
        for bi, seq in enumerate(sequences):
            s = seq.strip().upper()
            s_len = len(s)
            for pi, pos in enumerate(positions):
                if pos >= s_len:
                    continue
                ch = s[pos]
                aa_idx = _AA_INDEX.get(ch)
                base = pi * 24
                if aa_idx is not None:
                    out[bi, base + aa_idx] = 1.0
                if ch in _AA_PHYSCHEM:
                    out[bi, base + 20 : base + 24] = _AA_PHYSCHEM[ch]
        return out

    def _embed_esm2(self, sequences: List[str]) -> np.ndarray:
        chunks = []
        for i in range(0, len(sequences), self.batch_size):
            sub = sequences[i : i + self.batch_size]
            enc = self._esm_tok(sub, padding=True, return_tensors="np")
            ids = ops.convert_to_tensor(enc["input_ids"])
            mask = ops.convert_to_tensor(enc["attention_mask"])
            if hasattr(self.esm2_model, "esm"):
                out = self.esm2_model.esm({"input_ids": ids, "attention_mask": mask}, training=False)
            else:
                out = self.esm2_model({"input_ids": ids, "attention_mask": mask}, training=False)
            hidden = ops.convert_to_numpy(out["last_hidden_state"])  # [B, L, D]
            m = enc["attention_mask"].astype(np.float32)
            # Strip BOS / EOS by excluding first token and masking padded tokens
            m[:, 0] = 0.0
            denom = np.maximum(np.sum(m, axis=1, keepdims=True), 1.0)
            pooled = np.sum(hidden * m[:, :, None], axis=1) / denom
            chunks.append(pooled)
        return self._l2_norm(np.concatenate(chunks, axis=0))

    def _embed_prott5(self, sequences: List[str]) -> np.ndarray:
        chunks = []
        for i in range(0, len(sequences), self.batch_size):
            sub = sequences[i : i + self.batch_size]
            pooled = ops.convert_to_numpy(
                self.prott5_model.embed(sub, tokenizer=self._t5_tok, pool="mean")
            )
            chunks.append(pooled)
        return self._l2_norm(np.concatenate(chunks, axis=0))

    def _embed_progen2(self, sequences: List[str]) -> np.ndarray:
        chunks = []
        for i in range(0, len(sequences), self.batch_size):
            sub = sequences[i : i + self.batch_size]
            enc = self._pg_tok(sub, padding=True, return_tensors="np")
            ids = ops.convert_to_tensor(enc["input_ids"])
            mask = ops.convert_to_tensor(enc["attention_mask"])
            if hasattr(self.progen2_model, "transformer"):
                out = self.progen2_model.transformer(
                    {"input_ids": ids, "attention_mask": mask}, training=False
                )
            else:
                out = self.progen2_model(
                    {"input_ids": ids, "attention_mask": mask}, training=False
                )
            hidden = ops.convert_to_numpy(out["last_hidden_state"])
            m = enc["attention_mask"].astype(np.float32)
            denom = np.maximum(np.sum(m, axis=1, keepdims=True), 1.0)
            pooled = np.sum(hidden * m[:, :, None], axis=1) / denom
            chunks.append(pooled)
        return self._l2_norm(np.concatenate(chunks, axis=0))

    def featurize(self, sequences: Sequence[str]) -> np.ndarray:
        """Returns a float32 feature matrix `[N, D_total]` (cached per sequence)."""
        clean_seqs = [s.strip().upper() for s in sequences]
        missing = [s for s in dict.fromkeys(clean_seqs) if s not in self._cache]

        if missing:
            blocks = [self._physicochemical_features(missing)]
            site_f = self._site_mutation_features(missing)
            if site_f is not None:
                blocks.append(site_f)
            if self.esm2_model is not None:
                blocks.append(self._embed_esm2(missing))
            if self.prott5_model is not None:
                blocks.append(self._embed_prott5(missing))
            if self.progen2_model is not None:
                blocks.append(self._embed_progen2(missing))

            fused = np.concatenate(blocks, axis=-1).astype(np.float32)
            for s, vec in zip(missing, fused):
                self._cache[s] = vec

        return np.stack([self._cache[s] for s in clean_seqs], axis=0)


@keras.saving.register_keras_serializable(package="keras_bio")
class MultiObjectiveSurrogateMember(keras.Model):
    """Single Keras 3 residual MLP member predicting multiple protein fitness objectives."""

    def __init__(
        self,
        input_dim: int,
        num_objectives: int,
        hidden_dim: int = 128,
        dropout_rate: float = 0.15,
        l2_reg: float = 1e-3,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.input_dim = int(input_dim)
        self.num_objectives = int(num_objectives)
        self.hidden_dim = int(hidden_dim)
        self.dropout_rate = float(dropout_rate)
        self.l2_reg = float(l2_reg)

        reg = keras.regularizers.L2(self.l2_reg) if self.l2_reg > 0 else None
        self.in_proj = layers.Dense(self.hidden_dim, kernel_regularizer=reg, name="in_proj")
        self.in_norm = layers.LayerNormalization(axis=-1, epsilon=1e-5, name="in_norm")
        self.res_dense1 = layers.Dense(
            self.hidden_dim, activation="gelu", kernel_regularizer=reg, name="res_dense1"
        )
        self.res_drop = layers.Dropout(self.dropout_rate, name="res_drop")
        self.res_dense2 = layers.Dense(self.hidden_dim, kernel_regularizer=reg, name="res_dense2")
        self.out_norm = layers.LayerNormalization(axis=-1, epsilon=1e-5, name="out_norm")
        self.head = layers.Dense(self.num_objectives, name="head")

    def build(self, input_shape: Any = None) -> None:
        self.in_proj.build((None, self.input_dim))
        self.in_norm.build((None, self.hidden_dim))
        self.res_dense1.build((None, self.hidden_dim))
        self.res_dense2.build((None, self.hidden_dim))
        self.out_norm.build((None, self.hidden_dim))
        self.head.build((None, self.hidden_dim))
        super().build(input_shape)

    def call(self, x, training: Optional[bool] = None):
        h = ops.gelu(self.in_norm(self.in_proj(x)))
        r = self.res_dense2(self.res_drop(self.res_dense1(h), training=training))
        h = self.out_norm(h + r)
        return self.head(h)

    def get_config(self) -> Dict[str, Any]:
        cfg = super().get_config()
        cfg.update(
            {
                "input_dim": self.input_dim,
                "num_objectives": self.num_objectives,
                "hidden_dim": self.hidden_dim,
                "dropout_rate": self.dropout_rate,
                "l2_reg": self.l2_reg,
            }
        )
        return cfg

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "MultiObjectiveSurrogateMember":
        model = cls(**config)
        model.build((None, model.input_dim))
        return model


class FitnessSurrogateEnsemble:
    """Multi-backend Deep Ensemble surrogate predicting multi-objective fitness + uncertainty.

    Provides:
    - Multi-objective supervised training on wet-lab assay datasets
    - Epistemic uncertainty estimation across ensemble members
    - K-fold cross-validation reporting Spearman rho, Pearson r, and RMSE
    - Bayesian optimization acquisition functions (`ucb`, `ei`, `thompson`)
    - Native `.keras` directory serialization
    """

    def __init__(
        self,
        objectives: Sequence[ObjectiveSpec],
        featurizer: Optional[MultiModelSequenceFeaturizer] = None,
        num_members: int = 5,
        hidden_dim: int = 128,
        dropout_rate: float = 0.15,
        l2_reg: float = 1e-3,
    ):
        self.objectives = list(objectives)
        self.objective_names = [o.name for o in self.objectives]
        self.featurizer = featurizer or MultiModelSequenceFeaturizer()
        self.num_members = int(num_members)
        self.hidden_dim = int(hidden_dim)
        self.dropout_rate = float(dropout_rate)
        self.l2_reg = float(l2_reg)

        self.members: List[MultiObjectiveSurrogateMember] = []
        self.x_mean: Optional[np.ndarray] = None
        self.x_std: Optional[np.ndarray] = None
        self.y_mean: Optional[np.ndarray] = None
        self.y_std: Optional[np.ndarray] = None
        self.best_observed: Dict[str, float] = {}
        self.is_fitted: bool = False

    def _pack_targets(self, targets: Dict[str, Sequence[float]]) -> np.ndarray:
        cols = []
        for name in self.objective_names:
            if name not in targets:
                raise KeyError(f"Missing target objective '{name}' in assay measurements.")
            cols.append(np.asarray(targets[name], dtype=np.float32).reshape(-1))
        return np.stack(cols, axis=-1)  # [N, M]

    def _build_and_train_member(
        self,
        X_norm: np.ndarray,
        Y_norm: np.ndarray,
        epochs: int,
        batch_size: int,
        learning_rate: float,
        seed: int,
    ) -> MultiObjectiveSurrogateMember:
        keras.utils.set_random_seed(seed)
        member = MultiObjectiveSurrogateMember(
            input_dim=X_norm.shape[1],
            num_objectives=Y_norm.shape[1],
            hidden_dim=self.hidden_dim,
            dropout_rate=self.dropout_rate,
            l2_reg=self.l2_reg,
        )
        member.compile(
            optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
            loss="mse",
        )
        member.fit(
            X_norm,
            Y_norm,
            epochs=epochs,
            batch_size=min(batch_size, max(1, X_norm.shape[0])),
            shuffle=True,
            verbose=0,
        )
        return member

    def fit(
        self,
        sequences: Sequence[str],
        targets: Dict[str, Sequence[float]],
        epochs: int = 50,
        batch_size: int = 16,
        learning_rate: float = 3e-3,
        bootstrap: bool = True,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Fits the multi-objective Keras 3 surrogate ensemble on wet-lab assay data."""
        X = self.featurizer.featurize(sequences)
        Y = self._pack_targets(targets)
        n = X.shape[0]

        self.x_mean = np.mean(X, axis=0, keepdims=True).astype(np.float32)
        self.x_std = np.maximum(np.std(X, axis=0, keepdims=True), 0.25).astype(np.float32)
        self.y_mean = np.mean(Y, axis=0, keepdims=True).astype(np.float32)
        self.y_std = np.maximum(np.std(Y, axis=0, keepdims=True), 1e-5).astype(np.float32)

        X_norm = (X - self.x_mean) / self.x_std
        Y_norm = (Y - self.y_mean) / self.y_std

        for j, obj in enumerate(self.objectives):
            vals = Y[:, j]
            self.best_observed[obj.name] = (
                float(np.max(vals)) if obj.direction == "maximize" else float(np.min(vals))
            )

        rng = np.random.default_rng(seed)
        self.members = []
        for m in range(self.num_members):
            if bootstrap and n >= 8:
                # 85% subsampling + bootstrap keeps each member diverse without dropping coverage
                idx = rng.choice(n, size=n, replace=True)
                Xm, Ym = X_norm[idx], Y_norm[idx]
            else:
                Xm, Ym = X_norm, Y_norm
            member = self._build_and_train_member(
                Xm,
                Ym,
                epochs=epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
                seed=seed + m * 17,
            )
            self.members.append(member)

        self.is_fitted = True

        # Training fit diagnostics
        preds = self.predict(sequences)["mean"]
        metrics = {}
        for j, name in enumerate(self.objective_names):
            yt = Y[:, j]
            yp = preds[name]
            metrics[name] = {
                "train_spearman": _spearman_corr(yt, yp),
                "train_pearson": _pearson_corr(yt, yp),
                "train_rmse": float(np.sqrt(np.mean((yt - yp) ** 2))),
            }
        return {"num_samples": n, "num_members": self.num_members, "metrics": metrics}

    def predict(self, sequences: Sequence[str]) -> Dict[str, Dict[str, np.ndarray]]:
        """Predicts per-objective mean and epistemic std across the ensemble."""
        if not self.is_fitted or not self.members:
            raise RuntimeError("Surrogate ensemble must be fitted before calling `predict`.")

        X = self.featurizer.featurize(sequences)
        X_norm = (X - self.x_mean) / self.x_std
        X_t = ops.convert_to_tensor(X_norm, dtype="float32")

        member_preds = []
        for member in self.members:
            p_norm = ops.convert_to_numpy(member(X_t, training=False))
            p = p_norm * self.y_std + self.y_mean
            member_preds.append(p)

        stacked = np.stack(member_preds, axis=0)  # [M, N, K]
        mean_all = np.mean(stacked, axis=0)  # [N, K]
        std_all = np.std(stacked, axis=0)  # [N, K]

        return {
            "mean": {
                name: mean_all[:, j].astype(np.float32)
                for j, name in enumerate(self.objective_names)
            },
            "std": {
                name: std_all[:, j].astype(np.float32)
                for j, name in enumerate(self.objective_names)
            },
        }

    def cross_validate(
        self,
        sequences: Sequence[str],
        targets: Dict[str, Sequence[float]],
        k_folds: int = 5,
        epochs: int = 40,
        batch_size: int = 16,
        learning_rate: float = 3e-3,
        seed: int = 42,
    ) -> Dict[str, Dict[str, float]]:
        """Runs k-fold cross-validation returning out-of-fold Spearman rho, Pearson r, and RMSE."""
        X = self.featurizer.featurize(sequences)
        Y = self._pack_targets(targets)
        n = X.shape[0]
        k = max(2, min(k_folds, n))

        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)
        folds = np.array_split(perm, k)
        oof_preds = np.zeros_like(Y, dtype=np.float32)

        for fold_idx in range(k):
            val_idx = folds[fold_idx]
            tr_idx = np.concatenate([folds[j] for j in range(k) if j != fold_idx])
            if tr_idx.size == 0 or val_idx.size == 0:
                continue

            x_mu = np.mean(X[tr_idx], axis=0, keepdims=True)
            x_sd = np.maximum(np.std(X[tr_idx], axis=0, keepdims=True), 0.25)
            y_mu = np.mean(Y[tr_idx], axis=0, keepdims=True)
            y_sd = np.maximum(np.std(Y[tr_idx], axis=0, keepdims=True), 1e-5)

            member = self._build_and_train_member(
                (X[tr_idx] - x_mu) / x_sd,
                (Y[tr_idx] - y_mu) / y_sd,
                epochs=epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
                seed=seed + fold_idx * 31,
            )
            pv = ops.convert_to_numpy(
                member(ops.convert_to_tensor((X[val_idx] - x_mu) / x_sd), training=False)
            )
            oof_preds[val_idx] = pv * y_sd + y_mu

        cv_metrics: Dict[str, Dict[str, float]] = {}
        for j, name in enumerate(self.objective_names):
            yt = Y[:, j]
            yp = oof_preds[:, j]
            cv_metrics[name] = {
                "cv_spearman": _spearman_corr(yt, yp),
                "cv_pearson": _pearson_corr(yt, yp),
                "cv_rmse": float(np.sqrt(np.mean((yt - yp) ** 2))),
            }
        return cv_metrics

    def compute_acquisition(
        self,
        sequences: Sequence[str],
        strategy: str = "ucb",
        beta: float = 1.5,
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Scores candidate sequences via multi-objective Bayesian acquisition (`ucb`, `ei`, `thompson`)."""
        pred = self.predict(sequences)
        n = len(sequences)
        rng = np.random.default_rng(seed)
        total_acq = np.zeros((n,), dtype=np.float64)
        per_obj_acq: Dict[str, np.ndarray] = {}

        for j, obj in enumerate(self.objectives):
            mu = pred["mean"][obj.name].astype(np.float64)
            sd = np.maximum(pred["std"][obj.name].astype(np.float64), 1e-6)
            scale = float(self.y_std[0, j]) if self.y_std is not None else 1.0
            sign = 1.0 if obj.direction == "maximize" else -1.0

            if strategy == "ucb":
                acq = sign * (mu - float(self.y_mean[0, j])) / scale + float(beta) * (sd / scale)
            elif strategy == "ei":
                best = self.best_observed.get(obj.name, float(np.mean(mu)))
                imp = sign * (mu - best)
                z = imp / sd
                ei = imp * _normal_cdf(z) + sd * _normal_pdf(z)
                acq = ei / scale
            elif strategy == "thompson":
                draw = rng.normal(mu, sd)
                acq = sign * (draw - float(self.y_mean[0, j])) / scale
            else:
                raise ValueError(
                    f"Unknown acquisition strategy '{strategy}'. Choose 'ucb', 'ei', or 'thompson'."
                )

            # Apply soft constraint penalty if threshold is specified
            if obj.threshold is not None:
                violation = np.maximum(0.0, sign * (obj.threshold - mu)) / scale
                acq = acq - 2.0 * violation

            per_obj_acq[obj.name] = acq.astype(np.float32)
            total_acq += float(obj.weight) * acq

        return {
            "acquisition": total_acq.astype(np.float32),
            "per_objective_acquisition": per_obj_acq,
            "mean": pred["mean"],
            "std": pred["std"],
        }

    def save(self, directory: str) -> None:
        """Saves the ensemble members (`.keras` files) and standardization stats to `directory`."""
        os.makedirs(directory, exist_ok=True)
        for i, member in enumerate(self.members):
            member.save(os.path.join(directory, f"member_{i}.keras"))

        meta = {
            "objectives": [o.to_dict() for o in self.objectives],
            "num_members": len(self.members),
            "hidden_dim": self.hidden_dim,
            "dropout_rate": self.dropout_rate,
            "l2_reg": self.l2_reg,
            "best_observed": self.best_observed,
            "x_mean": self.x_mean.tolist() if self.x_mean is not None else None,
            "x_std": self.x_std.tolist() if self.x_std is not None else None,
            "y_mean": self.y_mean.tolist() if self.y_mean is not None else None,
            "y_std": self.y_std.tolist() if self.y_std is not None else None,
        }
        with open(os.path.join(directory, "surrogate_meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    @classmethod
    def load(
        cls,
        directory: str,
        featurizer: Optional[MultiModelSequenceFeaturizer] = None,
    ) -> "FitnessSurrogateEnsemble":
        """Reloads a saved `FitnessSurrogateEnsemble` from `directory`."""
        with open(os.path.join(directory, "surrogate_meta.json"), "r", encoding="utf-8") as f:
            meta = json.load(f)

        objectives = [ObjectiveSpec.from_dict(d) for d in meta["objectives"]]
        ens = cls(
            objectives=objectives,
            featurizer=featurizer,
            num_members=meta["num_members"],
            hidden_dim=meta["hidden_dim"],
            dropout_rate=meta["dropout_rate"],
            l2_reg=meta["l2_reg"],
        )
        ens.best_observed = meta["best_observed"]
        ens.x_mean = np.array(meta["x_mean"], dtype=np.float32)
        ens.x_std = np.array(meta["x_std"], dtype=np.float32)
        ens.y_mean = np.array(meta["y_mean"], dtype=np.float32)
        ens.y_std = np.array(meta["y_std"], dtype=np.float32)
        ens.members = [
            keras.models.load_model(os.path.join(directory, f"member_{i}.keras"))
            for i in range(meta["num_members"])
        ]
        ens.is_fitted = True
        return ens


__all__ = [
    "ObjectiveSpec",
    "MultiModelSequenceFeaturizer",
    "MultiObjectiveSurrogateMember",
    "FitnessSurrogateEnsemble",
]
