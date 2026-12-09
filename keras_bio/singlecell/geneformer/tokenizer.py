"""Rank-value encoding tokenizer for Geneformer single-cell transcriptomics models.

Converts single-cell gene expression count matrices (cells x genes) into
median-normalized rank-ordered gene token sequences following Theodoris et al.
(*Nature* 2023):
1. Normalize each cell's gene counts to `target_sum` (default 10,000 TP10K).
2. Scale each expressed gene by its corpus-wide non-zero median expression so
   housekeeping genes do not dominate cell-type-specific regulators.
3. Sort expressed (`count > 0`) genes in descending rank order.
4. Optionally wrap with `[<cls>, ..., <eos>]` (Geneformer V2) and pad batches.

Also provides `perturb_cell_tokens(...)` for *in silico* gene knockout and
overexpression perturbation experiments, and `from_pretrained(...)` to load
official Geneformer V1 (30M) or V2 (104M) Ensembl & symbol dictionaries from
Hugging Face Hub.
"""

import pickle
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np


class GeneformerTokenizer:
    """Rank-value encoder for single-cell RNA-seq expression profiles.

    Args:
        gene_to_id: Mapping from gene identifier (Ensembl ID or gene symbol) to
            integer token ID. Must include `<pad>` (0) and `<mask>` (1), plus
            `<cls>` (2) and `<eos>` (3) for V2 models.
        gene_medians: Optional mapping from gene identifier to corpus-wide
            non-zero median expression (defaults to `1.0` for unlisted genes).
        gene_name_to_id: Optional mapping from HGNC gene symbol (e.g. `"CD3D"`)
            to Ensembl gene ID (e.g. `"ENSG00000167286"`).
        max_length: Maximum number of tokens per cell (2048 for V1, 4096 for V2).
        target_sum: Total counts target per cell for library-size normalization.
        use_special_tokens: If True (V2), wraps ranked genes in `[<cls>, ..., <eos>]`.
    """

    def __init__(
        self,
        gene_to_id: Optional[Dict[str, int]] = None,
        gene_medians: Optional[Dict[str, float]] = None,
        gene_name_to_id: Optional[Dict[str, str]] = None,
        max_length: int = 2048,
        target_sum: float = 10_000.0,
        use_special_tokens: bool = False,
    ):
        if gene_to_id is None:
            gene_to_id = {"<pad>": 0, "<mask>": 1}
            if use_special_tokens:
                gene_to_id["<cls>"] = 2
                gene_to_id["<eos>"] = 3

        self.token_to_id: Dict[str, int] = {
            str(k): int(v) for k, v in gene_to_id.items()
        }
        self.id_to_token: Dict[int, str] = {
            int(v): str(k) for k, v in self.token_to_id.items()
        }
        self.gene_medians: Dict[str, float] = (
            {str(k): float(v) for k, v in gene_medians.items()}
            if gene_medians is not None
            else {}
        )
        self.gene_name_to_id: Dict[str, str] = (
            {str(k).upper(): str(v) for k, v in gene_name_to_id.items()}
            if gene_name_to_id is not None
            else {}
        )
        self.max_length = int(max_length)
        self.target_sum = float(target_sum)
        self.use_special_tokens = bool(use_special_tokens)

        self.pad_token = "<pad>"
        self.mask_token = "<mask>"
        self.cls_token = "<cls>" if "<cls>" in self.token_to_id else None
        self.eos_token = "<eos>" if "<eos>" in self.token_to_id else None

        self.pad_token_id = self.token_to_id.get("<pad>", 0)
        self.mask_token_id = self.token_to_id.get("<mask>", 1)
        self.cls_token_id = (
            self.token_to_id["<cls>"] if "<cls>" in self.token_to_id else None
        )
        self.eos_token_id = (
            self.token_to_id["<eos>"] if "<eos>" in self.token_to_id else None
        )

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    def resolve_gene(self, gene: str) -> Optional[str]:
        """Resolves an Ensembl ID or HGNC gene symbol to a vocabulary key."""
        g = str(gene).strip()
        if g in self.token_to_id:
            return g
        upper = g.upper()
        if upper in self.token_to_id:
            return upper
        if upper in self.gene_name_to_id:
            mapped = self.gene_name_to_id[upper]
            if mapped in self.token_to_id:
                return mapped
        return None

    def gene_to_token_id(self, gene: str) -> Optional[int]:
        """Returns the integer token ID for a gene symbol or Ensembl ID, or None."""
        resolved = self.resolve_gene(gene)
        return self.token_to_id[resolved] if resolved is not None else None

    @classmethod
    def from_gene_list(
        cls,
        genes: Sequence[str],
        gene_medians: Optional[Dict[str, float]] = None,
        max_length: int = 2048,
        use_special_tokens: bool = False,
    ) -> "GeneformerTokenizer":
        """Builds a tokenizer vocabulary directly from a custom panel of gene names."""
        vocab: Dict[str, int] = {"<pad>": 0, "<mask>": 1}
        offset = 2
        if use_special_tokens:
            vocab["<cls>"] = 2
            vocab["<eos>"] = 3
            offset = 4
        for g in genes:
            gs = str(g).strip()
            if gs not in vocab:
                vocab[gs] = offset
                offset += 1
        return cls(
            gene_to_id=vocab,
            gene_medians=gene_medians,
            max_length=max_length,
            use_special_tokens=use_special_tokens,
        )

    @classmethod
    def from_pretrained(
        cls,
        hf_id: str = "ctheodoris/Geneformer",
        model_version: str = "V1",
    ) -> "GeneformerTokenizer":
        """Downloads official Geneformer V1 (30M) or V2 (104M) dictionaries from HF Hub."""
        from huggingface_hub import hf_hub_download

        ver = model_version.upper()
        if ver == "V1":
            td_file = "geneformer/gene_dictionaries_30m/token_dictionary_gc30M.pkl"
            md_file = "geneformer/gene_dictionaries_30m/gene_median_dictionary_gc30M.pkl"
            gn_file = "geneformer/gene_dictionaries_30m/gene_name_id_dict_gc30M.pkl"
            max_len = 2048
            use_special = False
        elif ver == "V2":
            td_file = "geneformer/token_dictionary_gc104M.pkl"
            md_file = "geneformer/gene_median_dictionary_gc104M.pkl"
            gn_file = "geneformer/gene_name_id_dict_gc104M.pkl"
            max_len = 4096
            use_special = True
        else:
            raise ValueError(f"Unsupported model_version '{model_version}'. Choose 'V1' or 'V2'.")

        with open(hf_hub_download(hf_id, td_file), "rb") as f:
            token_dict = pickle.load(f)
        with open(hf_hub_download(hf_id, md_file), "rb") as f:
            median_dict = pickle.load(f)
        with open(hf_hub_download(hf_id, gn_file), "rb") as f:
            name_dict = pickle.load(f)

        return cls(
            gene_to_id=token_dict,
            gene_medians=median_dict,
            gene_name_to_id=name_dict,
            max_length=max_len,
            use_special_tokens=use_special,
        )

    def encode_cell(
        self,
        counts: Union[np.ndarray, Sequence[float]],
        gene_names: Sequence[str],
        max_length: Optional[int] = None,
    ) -> List[int]:
        """Rank-value encodes a single cell's gene expression vector into token IDs.

        Args:
            counts: 1D array of raw or library-normalized expression counts `(n_genes,)`.
            gene_names: Sequence of gene names / Ensembl IDs matching `counts`.
            max_length: Optional sequence length override.

        Returns:
            List of integer token IDs sorted in descending median-normalized rank order.
        """
        vec = np.asarray(counts, dtype=np.float64).reshape(-1)
        if len(vec) != len(gene_names):
            raise ValueError(
                f"Length mismatch: counts has {len(vec)} entries, gene_names has {len(gene_names)}."
            )

        total = float(np.sum(np.maximum(vec, 0.0)))
        if total <= 0.0:
            tokens: List[int] = []
        else:
            norm = (vec / total) * self.target_sum
            scored: List[Tuple[float, int]] = []
            for expr, g in zip(norm, gene_names):
                if expr <= 0.0:
                    continue
                resolved = self.resolve_gene(g)
                if resolved is None:
                    continue
                med = self.gene_medians.get(resolved, 1.0)
                if med <= 0.0:
                    med = 1.0
                scored.append((float(expr / med), self.token_to_id[resolved]))

            # Sort descending by median-normalized expression (deterministic tie-break by ID)
            scored.sort(key=lambda item: (-item[0], item[1]))
            tokens = [tid for _, tid in scored]

        limit = max_length if max_length is not None else self.max_length
        if self.use_special_tokens and self.cls_token_id is not None and self.eos_token_id is not None:
            tokens = tokens[: max(0, limit - 2)]
            return [self.cls_token_id] + tokens + [self.eos_token_id]
        return tokens[:limit]

    def encode_matrix(
        self,
        expression_matrix: np.ndarray,
        gene_names: Sequence[str],
        padding: bool = True,
        max_length: Optional[int] = None,
        return_tensors: str = "np",
    ) -> Dict[str, Any]:
        """Rank-value encodes a 2D cells-by-genes expression matrix into a padded batch.

        Args:
            expression_matrix: 2D array `(n_cells, n_genes)` of expression counts.
            gene_names: Sequence of `n_genes` Ensembl IDs or HGNC gene symbols.
            padding: Whether to pad all cells to uniform sequence length.
            max_length: Optional maximum token sequence length per cell.
            return_tensors: `"np"` for NumPy int32 arrays or `"list"` for Python lists.

        Returns:
            Dict with `"input_ids"` and `"attention_mask"`.
        """
        mat = np.asarray(expression_matrix, dtype=np.float64)
        if mat.ndim == 1:
            mat = mat[None, :]
        encoded = [
            self.encode_cell(mat[i], gene_names, max_length=max_length)
            for i in range(mat.shape[0])
        ]
        return self.pad_sequences(
            encoded, padding=padding, max_length=max_length, return_tensors=return_tensors
        )

    def pad_sequences(
        self,
        token_lists: Sequence[Sequence[int]],
        padding: bool = True,
        max_length: Optional[int] = None,
        return_tensors: str = "np",
    ) -> Dict[str, Any]:
        """Pads pre-encoded cell token lists into `(input_ids, attention_mask)`."""
        limit = max_length if max_length is not None else self.max_length
        trimmed = [list(seq)[:limit] for seq in token_lists]

        if not padding:
            masks = [[1] * len(seq) for seq in trimmed]
            return {"input_ids": trimmed, "attention_mask": masks}

        target_len = max((len(seq) for seq in trimmed), default=1)
        target_len = max(1, target_len)
        padded_ids: List[List[int]] = []
        masks: List[List[int]] = []
        for seq in trimmed:
            pad_n = target_len - len(seq)
            padded_ids.append(seq + [self.pad_token_id] * pad_n)
            masks.append([1] * len(seq) + [0] * pad_n)

        if return_tensors == "np":
            return {
                "input_ids": np.asarray(padded_ids, dtype=np.int32),
                "attention_mask": np.asarray(masks, dtype=np.int32),
            }
        return {"input_ids": padded_ids, "attention_mask": masks}

    def perturb_cell_tokens(
        self,
        token_ids: Sequence[int],
        delete_genes: Optional[Sequence[Union[str, int]]] = None,
        overexpress_genes: Optional[Sequence[Union[str, int]]] = None,
        max_length: Optional[int] = None,
    ) -> List[int]:
        """Applies *in silico* gene knockout and/or overexpression to a ranked cell.

        - `delete_genes`: removes those gene tokens from the cell's ranked list.
        - `overexpress_genes`: moves (or inserts) those gene tokens to the highest
          expression rank (immediately after `<cls>` for V2, or index 0 for V1).
        """
        del_ids = set()
        for g in delete_genes or ():
            tid = int(g) if isinstance(g, (int, np.integer)) else self.gene_to_token_id(str(g))
            if tid is not None:
                del_ids.add(tid)

        oe_ids: List[int] = []
        for g in overexpress_genes or ():
            tid = int(g) if isinstance(g, (int, np.integer)) else self.gene_to_token_id(str(g))
            if tid is not None and tid not in oe_ids:
                oe_ids.append(tid)

        oe_set = set(oe_ids)
        seq = [int(t) for t in token_ids if int(t) != self.pad_token_id]

        has_cls = (
            self.cls_token_id is not None and len(seq) > 0 and seq[0] == self.cls_token_id
        )
        has_eos = (
            self.eos_token_id is not None and len(seq) > 0 and seq[-1] == self.eos_token_id
        )
        core = seq[1 if has_cls else 0 : len(seq) - (1 if has_eos else 0)]

        # Remove knocked-out genes and any existing copy of overexpressed genes
        core = [t for t in core if t not in del_ids and t not in oe_set]
        # Prepend overexpressed genes at top rank
        core = oe_ids + core

        limit = max_length if max_length is not None else self.max_length
        if has_cls or has_eos:
            core = core[: max(0, limit - int(has_cls) - int(has_eos))]
            out: List[int] = []
            if has_cls:
                out.append(self.cls_token_id)
            out.extend(core)
            if has_eos:
                out.append(self.eos_token_id)
            return out
        return core[:limit]

    def decode(
        self, token_ids: Union[Sequence[int], np.ndarray], skip_special_tokens: bool = True
    ) -> List[str]:
        """Decodes a cell's token IDs back into ranked gene identifiers."""
        special = {
            tid
            for tid in (
                self.pad_token_id,
                self.mask_token_id,
                self.cls_token_id,
                self.eos_token_id,
            )
            if tid is not None
        }
        ids = [int(i) for i in np.asarray(token_ids).reshape(-1)]
        return [
            self.id_to_token.get(i, f"<unk:{i}>")
            for i in ids
            if not (skip_special_tokens and i in special)
        ]

    def __call__(
        self,
        expression_matrix: np.ndarray,
        gene_names: Sequence[str],
        padding: bool = True,
        max_length: Optional[int] = None,
        return_tensors: str = "np",
    ) -> Dict[str, Any]:
        return self.encode_matrix(
            expression_matrix,
            gene_names=gene_names,
            padding=padding,
            max_length=max_length,
            return_tensors=return_tensors,
        )
