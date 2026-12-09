"""Zero-dependency SMILES & BPE tokenizer for ChemBERTa models.

Supports:
1. ChemBERTa-2 SMILES regex tokenization (`mode="smiles"`, default) using the
   built-in 591-token DeepChem ChemBERTa-2 vocabulary (no downloads required).
   Properly preserves multi-character SMILES atoms and bracketed environments
   such as `Cl`, `Br`, `[C@H]`, `[O-]`, `[nH]`, and reaction arrows `>>`.
2. ChemBERTa-2 HuggingFace compatibility mode (`mode="hf_compat"`) matching
   `transformers.AutoTokenizer.from_pretrained("DeepChem/ChemBERTa-77M-MLM")`
   byte-level zero-merge behavior when exact HF token ID parity is needed.
3. Byte-level BPE tokenization (`mode="bpe"`) loaded from `vocab.json` +
   `merges.txt`, matching ChemBERTa-1 (`seyonec/ChemBERTa-zinc-base-v1`)
   token-for-token without requiring `transformers` or `tokenizers`.
"""

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from keras_bio.molecules.chemberta._vocab import CHEMBERTA2_VOCAB

# Standard Schwaller SMILES atom-level regex extended with reaction arrow `>>`.
SMILES_REGEX_PATTERN: str = (
    r"(>>|\[[^\]]+\]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])"
)
_SMILES_REGEX = re.compile(SMILES_REGEX_PATTERN)

# GPT-2 / RoBERTa byte-level BPE pre-tokenization regex (pure stdlib `re` equivalent).
_BPE_WORD_REGEX = re.compile(
    r"'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"
)


def _bytes_to_unicode() -> Dict[int, str]:
    """Builds the standard GPT-2 / RoBERTa byte-to-unicode mapping table."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


_BYTE_ENCODER: Dict[int, str] = _bytes_to_unicode()
_BYTE_DECODER: Dict[str, int] = {v: k for k, v in _BYTE_ENCODER.items()}


def _get_pairs(word: Tuple[str, ...]) -> set:
    """Returns the set of adjacent symbol pairs in a tuple of symbols."""
    pairs = set()
    if len(word) < 2:
        return pairs
    prev = word[0]
    for ch in word[1:]:
        pairs.add((prev, ch))
        prev = ch
    return pairs


def _extract_token_str(val: Any, default: str) -> str:
    if val is None:
        return default
    if isinstance(val, dict):
        return str(val.get("content", default))
    return str(val)


class ChemBERTaTokenizer:
    """Pure-Python SMILES and BPE tokenizer for ChemBERTa-1 and ChemBERTa-2.

    By default, initializes with the built-in ChemBERTa-2 591-token SMILES
    vocabulary in `"smiles"` mode (regex atom-level tokenization) with zero
    external dependencies.

    Args:
        vocab: Optional mapping from token string to integer ID. Defaults to
            the built-in ChemBERTa-2 vocabulary.
        merges: Optional list of `(token_a, token_b)` BPE merge pairs.
        mode: Tokenization mode: `"smiles"` (regex SMILES tokenizer),
            `"hf_compat"` (single-char byte-level fallback matching HF's
            ChemBERTa-2 `RobertaTokenizer`), or `"bpe"` (byte-level BPE for
            ChemBERTa-1 checkpoints).
        cls_token: Beginning-of-sequence / CLS token string.
        sep_token: End-of-sequence / SEP token string.
        pad_token: Padding token string.
        unk_token: Unknown token string.
        mask_token: Mask token string.
        add_prefix_space: Whether to prepend a space before BPE tokenization.
    """

    def __init__(
        self,
        vocab: Optional[Dict[str, int]] = None,
        merges: Optional[Sequence[Tuple[str, str]]] = None,
        mode: str = "smiles",
        cls_token: str = "[CLS]",
        sep_token: str = "[SEP]",
        pad_token: str = "[PAD]",
        unk_token: str = "[UNK]",
        mask_token: str = "[MASK]",
        add_prefix_space: bool = False,
    ):
        if mode not in ("smiles", "hf_compat", "bpe"):
            raise ValueError(
                f"Invalid mode '{mode}'. Expected one of 'smiles', 'hf_compat', or 'bpe'."
            )
        self.mode = mode
        self.add_prefix_space = add_prefix_space

        if vocab is None:
            self.token_to_id: Dict[str, int] = {
                tok: idx for idx, tok in enumerate(CHEMBERTA2_VOCAB)
            }
        else:
            self.token_to_id = {str(k): int(v) for k, v in vocab.items()}

        self.id_to_token: Dict[int, str] = {
            idx: tok for tok, idx in self.token_to_id.items()
        }
        self.vocab: List[str] = [
            tok for tok, _ in sorted(self.token_to_id.items(), key=lambda x: x[1])
        ]

        self.cls_token = cls_token
        self.sep_token = sep_token
        self.pad_token = pad_token
        self.unk_token = unk_token
        self.mask_token = mask_token

        self.cls_token_id = self.token_to_id[cls_token]
        self.sep_token_id = self.token_to_id[sep_token]
        self.pad_token_id = self.token_to_id[pad_token]
        self.unk_token_id = self.token_to_id[unk_token]
        self.mask_token_id = self.token_to_id[mask_token]

        self.special_tokens = {
            cls_token,
            sep_token,
            pad_token,
            unk_token,
            mask_token,
        }
        self.special_token_ids = {
            self.cls_token_id,
            self.sep_token_id,
            self.pad_token_id,
            self.unk_token_id,
            self.mask_token_id,
        }

        self.bpe_ranks: Dict[Tuple[str, str], int] = (
            {tuple(pair): i for i, pair in enumerate(merges)} if merges else {}
        )
        self._bpe_cache: Dict[str, Tuple[str, ...]] = {}

        # Compile special token splitter so literal `[MASK]` / `<mask>` in SMILES
        # strings are preserved intact before regex or BPE tokenization.
        escaped = [re.escape(t) for t in sorted(self.special_tokens, key=len, reverse=True)]
        self._special_re = re.compile("(" + "|".join(escaped) + ")")

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    def get_vocab(self) -> Dict[str, int]:
        return dict(self.token_to_id)

    def _bpe(self, token: str) -> Tuple[str, ...]:
        if token in self._bpe_cache:
            return self._bpe_cache[token]
        word: Tuple[str, ...] = tuple(token)
        pairs = _get_pairs(word)
        if not pairs:
            return (token,)

        while True:
            bigram = min(pairs, key=lambda pair: self.bpe_ranks.get(pair, float("inf")))
            if bigram not in self.bpe_ranks:
                break
            first, second = bigram
            new_word: List[str] = []
            i = 0
            while i < len(word):
                try:
                    j = word.index(first, i)
                except ValueError:
                    new_word.extend(word[i:])
                    break
                new_word.extend(word[i:j])
                i = j
                if i < len(word) - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
            pairs = _get_pairs(word)

        self._bpe_cache[token] = word
        return word

    def _tokenize_chunk(self, chunk: str) -> List[str]:
        if not chunk:
            return []
        if self.mode == "smiles":
            tokens: List[str] = []
            pos = 0
            for match in _SMILES_REGEX.finditer(chunk):
                if match.start() > pos:
                    for ch in chunk[pos : match.start()]:
                        if not ch.isspace():
                            tokens.append(ch)
                tokens.append(match.group(0))
                pos = match.end()
            if pos < len(chunk):
                for ch in chunk[pos:]:
                    if not ch.isspace():
                        tokens.append(ch)
            return tokens

        if self.mode == "hf_compat":
            # Matches HF ChemBERTa-2 zero-merge ByteLevel BPE behavior.
            out: List[str] = []
            for word in _BPE_WORD_REGEX.findall(chunk):
                encoded = "".join(_BYTE_ENCODER[b] for b in word.encode("utf-8"))
                for ch in encoded:
                    if ch in self.token_to_id:
                        out.append(ch)
            return out

        # mode == "bpe"
        text = f" {chunk}" if self.add_prefix_space and not chunk.startswith(" ") else chunk
        bpe_tokens: List[str] = []
        for word in _BPE_WORD_REGEX.findall(text):
            encoded = "".join(_BYTE_ENCODER[b] for b in word.encode("utf-8"))
            bpe_tokens.extend(self._bpe(encoded))
        return bpe_tokens

    def tokenize(self, smiles: str) -> List[str]:
        """Tokenizes a SMILES string into token strings.

        Preserves inline special tokens such as `[MASK]` or `<mask>`.
        """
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
                tokens.extend(self._tokenize_chunk(part))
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
        """Encodes a single SMILES string into token IDs."""
        tokens = self.tokenize(smiles)
        ids = self.convert_tokens_to_ids(tokens)

        if add_special_tokens:
            if truncation and max_length is not None:
                ids = ids[: max(0, max_length - 2)]
            ids = [self.cls_token_id] + ids + [self.sep_token_id]
        elif truncation and max_length is not None:
            ids = ids[:max_length]

        return ids

    def decode(
        self,
        token_ids: Union[Sequence[int], np.ndarray],
        skip_special_tokens: bool = True,
    ) -> str:
        """Decodes a sequence of token IDs back into a SMILES string."""
        ids = [int(i) for i in np.asarray(token_ids).reshape(-1)]
        tokens: List[str] = []
        for i in ids:
            if skip_special_tokens and i in self.special_token_ids:
                continue
            tok = self.id_to_token.get(i, self.unk_token)
            tokens.append(tok)

        joined = "".join(tokens)
        if self.mode == "bpe":
            byte_vals = bytearray(
                _BYTE_DECODER[ch] for ch in joined if ch in _BYTE_DECODER
            )
            return byte_vals.decode("utf-8", errors="replace").strip()
        return joined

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
    def from_files(
        cls,
        vocab_file: Union[str, Path],
        merges_file: Optional[Union[str, Path]] = None,
        tokenizer_config_file: Optional[Union[str, Path]] = None,
        mode: Optional[str] = None,
    ) -> "ChemBERTaTokenizer":
        """Loads a ChemBERTaTokenizer from local `vocab.json` (and optional `merges.txt`)."""
        with open(vocab_file, "r", encoding="utf-8") as f:
            vocab = json.load(f)

        merges: List[Tuple[str, str]] = []
        if merges_file is not None and Path(merges_file).exists():
            with open(merges_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#version"):
                        continue
                    parts = line.split()
                    if len(parts) == 2:
                        merges.append((parts[0], parts[1]))

        tok_cfg: Dict[str, Any] = {}
        if tokenizer_config_file is not None and Path(tokenizer_config_file).exists():
            with open(tokenizer_config_file, "r", encoding="utf-8") as f:
                tok_cfg = json.load(f)

        if mode is None:
            mode = "bpe" if len(merges) > 0 else "smiles"

        default_cls = "[CLS]" if "[CLS]" in vocab else "<s>"
        default_sep = "[SEP]" if "[SEP]" in vocab else "</s>"
        default_pad = "[PAD]" if "[PAD]" in vocab else "<pad>"
        default_unk = "[UNK]" if "[UNK]" in vocab else "<unk>"
        default_mask = "[MASK]" if "[MASK]" in vocab else "<mask>"

        cls_token = _extract_token_str(tok_cfg.get("cls_token"), default_cls)
        sep_token = _extract_token_str(tok_cfg.get("sep_token"), default_sep)
        pad_token = _extract_token_str(tok_cfg.get("pad_token"), default_pad)
        unk_token = _extract_token_str(tok_cfg.get("unk_token"), default_unk)
        mask_token = _extract_token_str(tok_cfg.get("mask_token"), default_mask)

        # Fallback if a config token is absent from vocab.json
        if cls_token not in vocab:
            cls_token = default_cls
        if sep_token not in vocab:
            sep_token = default_sep
        if pad_token not in vocab:
            pad_token = default_pad
        if unk_token not in vocab:
            unk_token = default_unk
        if mask_token not in vocab:
            mask_token = default_mask

        return cls(
            vocab=vocab,
            merges=merges if merges else None,
            mode=mode,
            cls_token=cls_token,
            sep_token=sep_token,
            pad_token=pad_token,
            unk_token=unk_token,
            mask_token=mask_token,
            add_prefix_space=bool(tok_cfg.get("add_prefix_space", False)),
        )

    @classmethod
    def from_pretrained(
        cls,
        hf_id: str = "DeepChem/ChemBERTa-77M-MLM",
        mode: Optional[str] = None,
    ) -> "ChemBERTaTokenizer":
        """Downloads and loads a tokenizer from a Hugging Face ChemBERTa repository.

        Only requires `huggingface_hub` (imported lazily); does not require
        `transformers` or `torch`.
        """
        from huggingface_hub import hf_hub_download

        vocab_path = hf_hub_download(hf_id, "vocab.json")
        merges_path = None
        tok_cfg_path = None
        try:
            merges_path = hf_hub_download(hf_id, "merges.txt")
        except Exception:
            merges_path = None
        try:
            tok_cfg_path = hf_hub_download(hf_id, "tokenizer_config.json")
        except Exception:
            tok_cfg_path = None

        return cls.from_files(
            vocab_file=vocab_path,
            merges_file=merges_path,
            tokenizer_config_file=tok_cfg_path,
            mode=mode,
        )
