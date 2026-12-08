"""ProteinMPNN amino acid alphabet and sequence encoding utilities.

Note: ProteinMPNN orders the 20 standard amino acids alphabetically by 1-letter
code (`ACDEFGHIKLMNPQRSTVWYX`), which differs from AlphaFold/ESMFold's 3-letter
alphabetical ordering (`ARNDCQEGHILKMFPSTWYVX`).
"""

from typing import Iterable, Union

from keras import ops
import numpy as np

from keras_bio.structure.esmfold import residue_constants as rc

ALPHABET: str = "ACDEFGHIKLMNPQRSTVWYX"
AA_TO_IDX = {aa: i for i, aa in enumerate(ALPHABET)}
IDX_TO_AA = {i: aa for i, aa in enumerate(ALPHABET)}
UNK_IDX: int = AA_TO_IDX["X"]


def encode_sequence(seq: str) -> np.ndarray:
    """Encodes a 1-letter amino acid string into ProteinMPNN token indices `[L]`."""
    return np.array(
        [AA_TO_IDX.get(ch.upper(), UNK_IDX) for ch in seq],
        dtype=np.int32,
    )


def decode_sequence(tokens: Union[np.ndarray, Iterable[int]]) -> str:
    """Decodes ProteinMPNN token indices into a 1-letter amino acid string."""
    if not isinstance(tokens, (list, tuple, np.ndarray)):
        tokens = ops.convert_to_numpy(tokens)
    arr = np.asarray(tokens).reshape(-1)
    return "".join(IDX_TO_AA.get(int(i), "X") for i in arr)


def af2_aatype_to_mpnn_tokens(aatype: np.ndarray) -> np.ndarray:
    """Converts AlphaFold/ESMFold `aatype` indices to ProteinMPNN token indices."""
    restypes = rc.restypes_with_x
    seq = "".join(
        restypes[int(i)] if 0 <= int(i) < len(restypes) else "X"
        for i in np.asarray(aatype).reshape(-1)
    )
    return encode_sequence(seq)


def build_omit_aa_mask(omit_aas: str = "X") -> np.ndarray:
    """Builds a `[21]` float32 mask with `1.0` at amino acids to omit."""
    omit_set = set(omit_aas.upper())
    return np.array(
        [1.0 if aa in omit_set else 0.0 for aa in ALPHABET],
        dtype=np.float32,
    )


__all__ = [
    "ALPHABET",
    "AA_TO_IDX",
    "IDX_TO_AA",
    "UNK_IDX",
    "encode_sequence",
    "decode_sequence",
    "af2_aatype_to_mpnn_tokens",
    "build_omit_aa_mask",
]
