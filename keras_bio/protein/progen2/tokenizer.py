"""Zero-dependency character-level tokenizer for ProGen2.

Reproduces the exact token vocabulary of `hugohrban/progen2-*` (`Nijkamp et al.`)
including N-to-C (`"1"`) and C-to-N (`"2"`) terminus directional markers.
"""

from typing import Dict, Iterable, List, Optional, Union

import numpy as np

PROGEN2_VOCAB: Dict[str, int] = {
    "<|pad|>": 0,
    "<|bos|>": 1,
    "<|eos|>": 2,
    "1": 3,
    "2": 4,
    "A": 5,
    "B": 6,
    "C": 7,
    "D": 8,
    "E": 9,
    "F": 10,
    "G": 11,
    "H": 12,
    "I": 13,
    "K": 14,
    "L": 15,
    "M": 16,
    "N": 17,
    "O": 18,
    "P": 19,
    "Q": 20,
    "R": 21,
    "S": 22,
    "T": 23,
    "U": 24,
    "V": 25,
    "W": 26,
    "X": 27,
    "Y": 28,
    "Z": 29,
}


class ProGen2Tokenizer:
    """Zero-dependency protein tokenizer matching official ProGen2 checkpoints."""

    def __init__(self):
        self.token_to_id: Dict[str, int] = dict(PROGEN2_VOCAB)
        self.id_to_token: Dict[int, str] = {v: k for k, v in PROGEN2_VOCAB.items()}
        self.pad_token: str = "<|pad|>"
        self.bos_token: str = "<|bos|>"
        self.eos_token: str = "<|eos|>"
        self.pad_token_id: int = 0
        self.bos_token_id: int = 1
        self.eos_token_id: int = 2
        self.n_term_token_id: int = 3  # "1"
        self.c_term_token_id: int = 4  # "2"
        self.vocab_size: int = 32

    def encode(
        self,
        sequence: str,
        add_special_tokens: bool = True,
    ) -> List[int]:
        """Encodes a single protein string into ProGen2 token IDs.

        When `add_special_tokens=True`, wraps bare amino acid sequences with
        `1` (N-terminus) and `2` (C-terminus) if not already present.
        """
        seq = sequence.strip()
        ids: List[int] = []
        if add_special_tokens and not seq.startswith("1"):
            ids.append(self.n_term_token_id)

        for ch in seq:
            if ch in self.token_to_id:
                ids.append(self.token_to_id[ch])
            elif ch.upper() in self.token_to_id:
                ids.append(self.token_to_id[ch.upper()])
            else:
                ids.append(self.token_to_id["X"])

        if add_special_tokens and not seq.endswith("2"):
            ids.append(self.c_term_token_id)
        return ids

    def decode(
        self,
        token_ids: Union[np.ndarray, Iterable[int]],
        skip_special_tokens: bool = True,
    ) -> str:
        """Decodes token IDs back into a protein sequence string."""
        special = {0, 1, 2, 3, 4}
        chars: List[str] = []
        for tid in np.asarray(token_ids).reshape(-1):
            t = int(tid)
            if skip_special_tokens and t in special:
                continue
            chars.append(self.id_to_token.get(t, ""))
        return "".join(chars)

    def __call__(
        self,
        sequences: Union[str, List[str]],
        add_special_tokens: bool = True,
        padding: bool = True,
        max_length: Optional[int] = None,
        return_tensors: str = "np",
    ) -> Dict[str, np.ndarray]:
        if isinstance(sequences, str):
            sequences = [sequences]

        encoded = [
            self.encode(s, add_special_tokens=add_special_tokens) for s in sequences
        ]
        if max_length is not None:
            encoded = [e[:max_length] for e in encoded]

        max_len = max(len(e) for e in encoded) if padding else len(encoded[0])
        input_ids = np.full((len(encoded), max_len), self.pad_token_id, dtype=np.int32)
        attention_mask = np.zeros((len(encoded), max_len), dtype=np.int32)

        for i, e in enumerate(encoded):
            input_ids[i, : len(e)] = e
            attention_mask[i, : len(e)] = 1

        return {"input_ids": input_ids, "attention_mask": attention_mask}


__all__ = ["PROGEN2_VOCAB", "ProGen2Tokenizer"]
