"""Zero-dependency SMILES tokenizer for IBM MoLFormer models.

Reproduces the exact WordLevel SMILES regex tokenization and 2,362-token
vocabulary of `ibm/MoLFormer-XL-both-10pct` without requiring Hugging Face
`transformers`, `tokenizers`, or any external C/Rust binaries.
"""

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

from keras_bio.molecules.molformer._vocab import MOLFORMER_VOCAB

# Exact Schwaller SMILES regex used in IBM MoLFormer `tokenizer.json`.
MOLFORMER_SMILES_REGEX: str = (
    r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])"
)
_MOLFORMER_RE = re.compile(MOLFORMER_SMILES_REGEX)


class MolFormerTokenizer:
    """Pure-Python SMILES regex tokenizer matching `ibm/MoLFormer-XL-both-10pct`.

    Special tokens:
        - `<bos>`: 0
        - `<eos>`: 1
        - `<pad>`: 2
        - `<mask>`: 3
        - `<unk>`: 2361

    Args:
        vocab: Optional mapping from token string to integer ID. Defaults to
            the built-in 2,362-token MoLFormer-XL vocabulary.
        bos_token: Beginning-of-sequence token string.
        eos_token: End-of-sequence token string.
        pad_token: Padding token string.
        mask_token: Mask token string.
        unk_token: Unknown token string.
    """

    def __init__(
        self,
        vocab: Optional[Dict[str, int]] = None,
        bos_token: str = "<bos>",
        eos_token: str = "<eos>",
        pad_token: str = "<pad>",
        mask_token: str = "<mask>",
        unk_token: str = "<unk>",
    ):
        if vocab is None:
            self.token_to_id: Dict[str, int] = {
                tok: idx for idx, tok in enumerate(MOLFORMER_VOCAB)
            }
        else:
            self.token_to_id = {str(k): int(v) for k, v in vocab.items()}

        self.id_to_token: Dict[int, str] = {
            idx: tok for tok, idx in self.token_to_id.items()
        }
        self.vocab: List[str] = [
            tok for tok, _ in sorted(self.token_to_id.items(), key=lambda x: x[1])
        ]

        self.bos_token = bos_token
        self.eos_token = eos_token
        self.pad_token = pad_token
        self.mask_token = mask_token
        self.unk_token = unk_token

        self.bos_token_id = self.token_to_id[bos_token]
        self.eos_token_id = self.token_to_id[eos_token]
        self.pad_token_id = self.token_to_id[pad_token]
        self.mask_token_id = self.token_to_id[mask_token]
        self.unk_token_id = self.token_to_id[unk_token]

        self.special_tokens = {
            bos_token,
            eos_token,
            pad_token,
            mask_token,
            unk_token,
        }
        self.special_token_ids = {
            self.bos_token_id,
            self.eos_token_id,
            self.pad_token_id,
            self.mask_token_id,
            self.unk_token_id,
        }

        escaped = [
            re.escape(t) for t in sorted(self.special_tokens, key=len, reverse=True)
        ]
        self._special_re = re.compile("(" + "|".join(escaped) + ")")

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    def get_vocab(self) -> Dict[str, int]:
        return dict(self.token_to_id)

    def tokenize(self, smiles: str) -> List[str]:
        """Splits a SMILES string into atom/bond tokens matching IBM MoLFormer."""
        smiles = smiles.strip()
        if not smiles:
            return []
        tokens: List[str] = []
        for part in self._special_re.split(smiles):
            if not part:
                continue
            if part in self.special_tokens:
                tokens.append(part)
            else:
                tokens.extend(_MOLFORMER_RE.findall(part))
        return tokens

    def convert_tokens_to_ids(self, tokens: Sequence[str]) -> List[int]:
        return [self.token_to_id.get(t, self.unk_token_id) for t in tokens]

    def convert_ids_to_tokens(self, ids: Sequence[int]) -> List[str]:
        return [self.id_to_token.get(int(i), self.unk_token) for i in ids]

    def encode(
        self,
        smiles: str,
        add_special_tokens: bool = True,
        max_length: Optional[int] = None,
        truncation: bool = False,
    ) -> List[int]:
        """Encodes a single SMILES string into MolFormer token IDs."""
        tokens = self.tokenize(smiles)
        ids = self.convert_tokens_to_ids(tokens)

        if add_special_tokens:
            if truncation and max_length is not None:
                ids = ids[: max(0, max_length - 2)]
            ids = [self.bos_token_id] + ids + [self.eos_token_id]
        elif truncation and max_length is not None:
            ids = ids[:max_length]
        return ids

    def decode(
        self,
        token_ids: Union[Sequence[int], np.ndarray],
        skip_special_tokens: bool = True,
    ) -> str:
        """Decodes token IDs back into a SMILES string."""
        ids = [int(i) for i in np.asarray(token_ids).reshape(-1)]
        tokens: List[str] = []
        for i in ids:
            if skip_special_tokens and i in self.special_token_ids:
                continue
            tokens.append(self.id_to_token.get(i, self.unk_token))
        return "".join(tokens)

    def batch_encode(
        self,
        smiles_list: Sequence[str],
        padding: Union[bool, str] = True,
        truncation: bool = False,
        max_length: Optional[int] = None,
        add_special_tokens: bool = True,
        return_attention_mask: bool = True,
        return_tensors: str = "np",
    ) -> Dict[str, Any]:
        """Encodes a batch of SMILES strings with padding and attention masks."""
        if isinstance(smiles_list, str):
            smiles_list = [smiles_list]

        encoded = [
            self.encode(
                s,
                add_special_tokens=add_special_tokens,
                max_length=max_length,
                truncation=truncation,
            )
            for s in smiles_list
        ]

        if padding == "max_length":
            if max_length is None:
                raise ValueError("max_length must be specified when padding='max_length'.")
            target_len = max_length
        elif padding:
            target_len = max((len(seq) for seq in encoded), default=0)
            if max_length is not None and truncation:
                target_len = min(target_len, max_length)
        else:
            target_len = None

        padded_ids: List[List[int]] = []
        masks: List[List[int]] = []
        for seq in encoded:
            if target_len is not None:
                if len(seq) > target_len:
                    seq = seq[:target_len]
                pad_len = target_len - len(seq)
                padded_ids.append(seq + [self.pad_token_id] * pad_len)
                masks.append([1] * len(seq) + [0] * pad_len)
            else:
                padded_ids.append(seq)
                masks.append([1] * len(seq))

        if return_tensors == "np" and target_len is not None:
            result: Dict[str, Any] = {
                "input_ids": np.asarray(padded_ids, dtype=np.int32)
            }
            if return_attention_mask:
                result["attention_mask"] = np.asarray(masks, dtype=np.int32)
            return result

        result = {"input_ids": padded_ids}
        if return_attention_mask:
            result["attention_mask"] = masks
        return result

    def __call__(
        self,
        smiles: Union[str, Sequence[str]],
        padding: Union[bool, str] = True,
        truncation: bool = False,
        max_length: Optional[int] = None,
        add_special_tokens: bool = True,
        return_attention_mask: bool = True,
        return_tensors: str = "np",
    ) -> Dict[str, Any]:
        return self.batch_encode(
            smiles,
            padding=padding,
            truncation=truncation,
            max_length=max_length,
            add_special_tokens=add_special_tokens,
            return_attention_mask=return_attention_mask,
            return_tensors=return_tensors,
        )

    @classmethod
    def from_tokenizer_json(
        cls, tokenizer_json_path: Union[str, Path]
    ) -> "MolFormerTokenizer":
        """Loads vocabulary from a Hugging Face `tokenizer.json` file."""
        with open(tokenizer_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        vocab = data["model"]["vocab"]
        return cls(vocab=vocab)

    @classmethod
    def from_pretrained(
        cls, hf_id: str = "ibm/MoLFormer-XL-both-10pct"
    ) -> "MolFormerTokenizer":
        """Downloads `tokenizer.json` from HF Hub and loads a `MolFormerTokenizer`."""
        from huggingface_hub import hf_hub_download

        tok_path = hf_hub_download(hf_id, "tokenizer.json")
        return cls.from_tokenizer_json(tok_path)
