"""Single-cell gene expression binning and tokenization for scGPT.

Implements the scGPT preprocessing pipeline (Cui et al., *Nature Methods* 2024):
1. Optional library-size normalization (`target_sum=1e4`) and `log1p`.
2. Per-cell quantile binning of non-zero expression values into `n_bins`
   discrete bins (`0` = unexpressed, `1..n_bins-1` = quantile bins,
   `mask_value=-1.0`, `pad_value=-2.0`).
3. Prepends `<cls>` token with value `0.0`, filters/truncates to `max_length`,
   and pads batches into `(gene_ids, values, attention_mask)`.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np


def bin_expression_values(
    counts: np.ndarray,
    n_bins: int = 51,
    normalize_total: Optional[float] = 1e4,
    log1p: bool = True,
) -> np.ndarray:
    """Bins per-cell gene expression into `[0, n_bins - 1]` quantile bins.

    Zero counts stay `0.0`; positive counts are mapped to `[1, n_bins - 1]`
    via per-cell quantile edges matching official scGPT preprocessing.
    """
    mat = np.asarray(counts, dtype=np.float64)
    single = mat.ndim == 1
    if single:
        mat = mat[None, :]

    x = np.maximum(mat, 0.0)
    if normalize_total is not None:
        row_sums = np.sum(x, axis=1, keepdims=True)
        row_sums = np.where(row_sums > 0, row_sums, 1.0)
        x = (x / row_sums) * float(normalize_total)
    if log1p:
        x = np.log1p(x)

    binned = np.zeros_like(x, dtype=np.float32)
    n_pos_bins = max(1, int(n_bins) - 1)
    for i in range(x.shape[0]):
        row = x[i]
        nz = np.where(row > 0.0)[0]
        if nz.size == 0:
            continue
        vals = row[nz]
        if n_pos_bins == 1 or np.allclose(vals, vals[0]):
            binned[i, nz] = float(n_pos_bins)
        else:
            edges = np.quantile(vals, np.linspace(0.0, 1.0, n_pos_bins))
            # digitize onto 1..n_pos_bins
            bins = np.searchsorted(edges[1:], vals, side="right") + 1
            binned[i, nz] = np.clip(bins, 1, n_pos_bins).astype(np.float32)

    return binned[0] if single else binned


class ScGPTTokenizer:
    """Gene vocabulary and binned expression tokenizer for scGPT models.

    Args:
        vocab: Mapping from gene symbol (e.g. `"CD3D"`, `"MS4A1"`) to integer ID.
            Includes `<pad>`, `<cls>`, and `<eoc>`.
        n_bins: Number of expression value bins (default 51: 0..50).
        pad_token: Pad token string (`"<pad>"`).
        cls_token: Cell CLS token string (`"<cls>"`).
        eoc_token: End-of-cell token string (`"<eoc>"`).
        pad_value: Expression sentinel for padded positions (`-2.0`).
        mask_value: Expression sentinel for masked genes (`-1.0`).
        max_length: Default maximum gene sequence length per cell (`1200`).
    """

    def __init__(
        self,
        vocab: Dict[str, int],
        n_bins: int = 51,
        pad_token: str = "<pad>",
        cls_token: str = "<cls>",
        eoc_token: str = "<eoc>",
        pad_value: float = -2.0,
        mask_value: float = -1.0,
        max_length: int = 1200,
    ):
        self.token_to_id: Dict[str, int] = {str(k): int(v) for k, v in vocab.items()}
        self.id_to_token: Dict[int, str] = {
            int(v): str(k) for k, v in self.token_to_id.items()
        }
        self._upper_lookup: Dict[str, str] = {
            k.upper(): k for k in self.token_to_id
        }
        self.n_bins = int(n_bins)
        self.pad_token = pad_token
        self.cls_token = cls_token
        self.eoc_token = eoc_token
        self.pad_token_id = self.token_to_id[pad_token]
        self.cls_token_id = self.token_to_id[cls_token]
        self.eoc_token_id = self.token_to_id.get(eoc_token, self.pad_token_id)
        self.pad_value = float(pad_value)
        self.mask_value = float(mask_value)
        self.max_length = int(max_length)

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    def resolve_gene(self, gene: str) -> Optional[int]:
        g = str(gene).strip()
        if g in self.token_to_id:
            return self.token_to_id[g]
        u = g.upper()
        if u in self._upper_lookup:
            return self.token_to_id[self._upper_lookup[u]]
        return None

    @classmethod
    def from_gene_list(
        cls,
        genes: Sequence[str],
        n_bins: int = 51,
        max_length: int = 1200,
    ) -> "ScGPTTokenizer":
        """Builds an scGPT vocabulary from a custom list of gene symbols."""
        vocab: Dict[str, int] = {}
        idx = 0
        for g in genes:
            gs = str(g).strip()
            if gs not in vocab:
                vocab[gs] = idx
                idx += 1
        vocab["<pad>"] = idx
        vocab["<cls>"] = idx + 1
        vocab["<eoc>"] = idx + 2
        return cls(vocab=vocab, n_bins=n_bins, max_length=max_length)

    @classmethod
    def from_vocab_file(
        cls, vocab_path: Union[str, Path], n_bins: int = 51, max_length: int = 1200
    ) -> "ScGPTTokenizer":
        with open(vocab_path, "r", encoding="utf-8") as f:
            vocab = json.load(f)
        return cls(vocab=vocab, n_bins=n_bins, max_length=max_length)

    @classmethod
    def from_pretrained(
        cls,
        hf_id: str = "kaichenxu/cape_scgpt",
        vocab_filename: str = "vocab.json",
        n_bins: int = 51,
        max_length: int = 1200,
    ) -> "ScGPTTokenizer":
        """Downloads the official 60,697-gene human scGPT `vocab.json` from HF Hub."""
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(hf_id, vocab_filename)
        return cls.from_vocab_file(path, n_bins=n_bins, max_length=max_length)

    def encode_matrix(
        self,
        expression_matrix: np.ndarray,
        gene_names: Sequence[str],
        bin_values: bool = True,
        normalize_total: Optional[float] = 1e4,
        log1p: bool = True,
        include_zero_genes: bool = False,
        append_cls: bool = True,
        max_length: Optional[int] = None,
        return_tensors: str = "np",
    ) -> Dict[str, Any]:
        """Encodes a `(n_cells, n_genes)` expression matrix into scGPT inputs.

        Args:
            expression_matrix: Raw or normalized count matrix `(n_cells, n_genes)`.
            gene_names: Gene symbols matching columns of `expression_matrix`.
            bin_values: If True, quantile-bins expression values into `[0, n_bins - 1]`.
            normalize_total: Target library-size total before log1p/binning (`1e4`).
            log1p: Whether to apply `log1p` prior to binning.
            include_zero_genes: Whether to include zero-count genes in each cell's sequence.
            append_cls: Whether to prepend `<cls>` with value `0.0` (standard scGPT).
            max_length: Optional max sequence length per cell.
            return_tensors: `"np"` for NumPy arrays or `"list"` for Python lists.

        Returns:
            Dict with `"gene_ids"` `(B, L)`, `"values"` `(B, L)`, and `"attention_mask"` `(B, L)`.
        """
        mat = np.asarray(expression_matrix, dtype=np.float32)
        if mat.ndim == 1:
            mat = mat[None, :]
        if mat.shape[1] != len(gene_names):
            raise ValueError(
                f"Column mismatch: matrix has {mat.shape[1]} genes, gene_names has {len(gene_names)}."
            )

        if bin_values:
            proc = bin_expression_values(
                mat, n_bins=self.n_bins, normalize_total=normalize_total, log1p=log1p
            )
        else:
            proc = mat.astype(np.float32)

        resolved_cols: List[tuple] = []
        for col_idx, g in enumerate(gene_names):
            tid = self.resolve_gene(g)
            if tid is not None:
                resolved_cols.append((col_idx, tid))

        limit = max_length if max_length is not None else self.max_length
        gene_budget = max(1, limit - (1 if append_cls else 0))

        cell_ids: List[List[int]] = []
        cell_vals: List[List[float]] = []

        for i in range(proc.shape[0]):
            row = proc[i]
            ids_i: List[int] = []
            vals_i: List[float] = []
            for col_idx, tid in resolved_cols:
                v = float(row[col_idx])
                if not include_zero_genes and v <= 0.0:
                    continue
                ids_i.append(tid)
                vals_i.append(v)

            if len(ids_i) > gene_budget:
                # Keep highest-expressed genes deterministically when truncating
                top = np.argsort(vals_i)[::-1][:gene_budget]
                top_sorted = sorted(int(k) for k in top)
                ids_i = [ids_i[k] for k in top_sorted]
                vals_i = [vals_i[k] for k in top_sorted]

            if append_cls:
                ids_i = [self.cls_token_id] + ids_i
                vals_i = [0.0] + vals_i

            cell_ids.append(ids_i)
            cell_vals.append(vals_i)

        target_len = max((len(s) for s in cell_ids), default=1)
        padded_ids: List[List[int]] = []
        padded_vals: List[List[float]] = []
        masks: List[List[int]] = []

        for ids_i, vals_i in zip(cell_ids, cell_vals):
            pad_n = target_len - len(ids_i)
            padded_ids.append(ids_i + [self.pad_token_id] * pad_n)
            padded_vals.append(vals_i + [self.pad_value] * pad_n)
            masks.append([1] * len(ids_i) + [0] * pad_n)

        if return_tensors == "np":
            return {
                "gene_ids": np.asarray(padded_ids, dtype=np.int32),
                "values": np.asarray(padded_vals, dtype=np.float32),
                "attention_mask": np.asarray(masks, dtype=np.int32),
            }
        return {
            "gene_ids": padded_ids,
            "values": padded_vals,
            "attention_mask": masks,
        }

    def __call__(
        self,
        expression_matrix: np.ndarray,
        gene_names: Sequence[str],
        **kwargs: Any,
    ) -> Dict[str, Any]:
        return self.encode_matrix(expression_matrix, gene_names, **kwargs)
