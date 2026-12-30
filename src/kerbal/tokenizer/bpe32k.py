"""32,768-vocab byte-level BPE tokenizer with pure-Python fallback."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

try:
    from tokenizers import Tokenizer
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import ByteLevel
    from tokenizers.trainers import BpeTrainer

    HAS_TOKENIZERS = True
except ImportError:
    Tokenizer = None  # type: ignore[assignment,misc]
    ByteLevelDecoder = None  # type: ignore[assignment,misc]
    BPE = None  # type: ignore[assignment,misc]
    ByteLevel = None  # type: ignore[assignment,misc]
    BpeTrainer = None  # type: ignore[assignment,misc]
    HAS_TOKENIZERS = False

SPECIAL_TOKENS: list[str] = [
    "<|bos|>",
    "<|eos|>",
    "<|pad|>",
    "<|user|>",
    "<|assistant|>",
    "<|system|>",
]

_FALLBACK_FORMAT = "kerbal_bpe_fallback_v1"
_SPECIAL_RE = re.compile("|".join(re.escape(tok) for tok in SPECIAL_TOKENS))


def _resolve_save_path(path: str | Path) -> Path:
    p = Path(path)
    if (p.exists() and p.is_dir()) or p.suffix == "":
        return p / "tokenizer.json"
    return p


def _resolve_load_path(path: str | Path) -> Path:
    p = Path(path)
    if p.is_dir():
        return p / "tokenizer.json"
    return p


class _FallbackBPE:
    """Minimal deterministic byte-level BPE for environments without ``tokenizers``."""

    def __init__(
        self,
        special_tokens: list[str],
        merges: list[tuple[int, int]],
    ) -> None:
        self.special_tokens = list(special_tokens)
        self.special_to_id = {tok: idx for idx, tok in enumerate(self.special_tokens)}
        self.id_to_special = {idx: tok for idx, tok in enumerate(self.special_tokens)}
        self.byte_offset = len(self.special_tokens)
        self.merges = list(merges)
        self.merge_ranks: dict[tuple[int, int], tuple[int, int]] = {}
        self.token_bytes: dict[int, bytes] = {
            self.byte_offset + b: bytes([b]) for b in range(256)
        }
        next_id = self.byte_offset + 256
        for rank, pair in enumerate(self.merges):
            self.merge_ranks[pair] = (rank, next_id)
            self.token_bytes[next_id] = self.token_bytes[pair[0]] + self.token_bytes[pair[1]]
            next_id += 1
        self._vocab_size = next_id

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    def token_to_id(self, token: str) -> int | None:
        return self.special_to_id.get(token)

    def _apply_merges(self, ids: list[int]) -> list[int]:
        if len(ids) < 2 or not self.merge_ranks:
            return ids
        work = list(ids)
        while len(work) >= 2:
            best_rank: int | None = None
            best_pair: tuple[int, int] | None = None
            best_new_id = -1
            for i in range(len(work) - 1):
                pair = (work[i], work[i + 1])
                info = self.merge_ranks.get(pair)
                if info is not None and (best_rank is None or info[0] < best_rank):
                    best_rank = info[0]
                    best_pair = pair
                    best_new_id = info[1]
            if best_pair is None:
                break
            merged: list[int] = []
            i = 0
            while i < len(work):
                if i + 1 < len(work) and work[i] == best_pair[0] and work[i + 1] == best_pair[1]:
                    merged.append(best_new_id)
                    i += 2
                else:
                    merged.append(work[i])
                    i += 1
            work = merged
        return work

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        pos = 0
        for match in _SPECIAL_RE.finditer(text):
            if match.start() > pos:
                chunk = text[pos : match.start()].encode("utf-8")
                ids.extend(self._apply_merges([b + self.byte_offset for b in chunk]))
            ids.append(self.special_to_id[match.group(0)])
            pos = match.end()
        if pos < len(text):
            chunk = text[pos:].encode("utf-8")
            ids.extend(self._apply_merges([b + self.byte_offset for b in chunk]))
        return ids

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        parts: list[str] = []
        byte_buf = bytearray()
        for tid in ids:
            tid_i = int(tid)
            if tid_i in self.id_to_special:
                if byte_buf:
                    parts.append(byte_buf.decode("utf-8", errors="replace"))
                    byte_buf.clear()
                if not skip_special_tokens:
                    parts.append(self.id_to_special[tid_i])
            elif tid_i in self.token_bytes:
                byte_buf.extend(self.token_bytes[tid_i])
            else:
                raise ValueError(f"Unknown token id in fallback tokenizer: {tid_i}")
        if byte_buf:
            parts.append(byte_buf.decode("utf-8", errors="replace"))
        return "".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": _FALLBACK_FORMAT,
            "special_tokens": self.special_tokens,
            "merges": [[a, b] for a, b in self.merges],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> _FallbackBPE:
        specials = list(data["special_tokens"])
        merges = [(int(pair[0]), int(pair[1])) for pair in data["merges"]]
        return cls(special_tokens=specials, merges=merges)

    @classmethod
    def train(
        cls,
        iterator: Iterable[str],
        vocab_size: int = 32768,
        min_frequency: int = 2,
    ) -> _FallbackBPE:
        base_size = len(SPECIAL_TOKENS) + 256
        if vocab_size < base_size:
            raise ValueError(f"vocab_size must be >= {base_size} for byte-level BPE, got {vocab_size}")
        target_merges = vocab_size - base_size
        offset = len(SPECIAL_TOKENS)

        sequences: list[list[int]] = []
        for text in iterator:
            pos = 0
            for match in _SPECIAL_RE.finditer(text):
                if match.start() > pos:
                    raw = text[pos : match.start()].encode("utf-8")
                    if raw:
                        sequences.append([b + offset for b in raw])
                pos = match.end()
            if pos < len(text):
                raw = text[pos:].encode("utf-8")
                if raw:
                    sequences.append([b + offset for b in raw])

        merges: list[tuple[int, int]] = []
        next_id = base_size
        for _ in range(target_merges):
            counts: Counter[tuple[int, int]] = Counter()
            for seq in sequences:
                for i in range(len(seq) - 1):
                    counts[(seq[i], seq[i + 1])] += 1
            if not counts:
                break
            best_pair, best_freq = counts.most_common(1)[0]
            if best_freq < min_frequency:
                break
            merges.append(best_pair)
            new_sequences: list[list[int]] = []
            a, b = best_pair
            for seq in sequences:
                merged: list[int] = []
                i = 0
                while i < len(seq):
                    if i + 1 < len(seq) and seq[i] == a and seq[i + 1] == b:
                        merged.append(next_id)
                        i += 2
                    else:
                        merged.append(seq[i])
                        i += 1
                new_sequences.append(merged)
            sequences = new_sequences
            next_id += 1

        return cls(special_tokens=SPECIAL_TOKENS, merges=merges)


class KerbalTokenizer:
    """Wrapper around a 32,768-vocab byte-level BPE tokenizer."""

    def __init__(self, backend: Any, is_fallback: bool = False) -> None:
        self._backend = backend
        self.is_fallback = is_fallback
        self.special_tokens: list[str] = list(SPECIAL_TOKENS)

        bos_id = self.token_to_id("<|bos|>")
        eos_id = self.token_to_id("<|eos|>")
        pad_id = self.token_to_id("<|pad|>")
        if bos_id is None or eos_id is None or pad_id is None:
            raise ValueError("Tokenizer is missing required special tokens (<|bos|>, <|eos|>, <|pad|>)")
        self._bos_id = bos_id
        self._eos_id = eos_id
        self._pad_id = pad_id

    @property
    def vocab_size(self) -> int:
        if self.is_fallback:
            return int(self._backend.vocab_size)
        return int(self._backend.get_vocab_size())

    @property
    def bos_id(self) -> int:
        return self._bos_id

    @property
    def eos_id(self) -> int:
        return self._eos_id

    @property
    def pad_id(self) -> int:
        return self._pad_id

    def token_to_id(self, token: str) -> int | None:
        tid = self._backend.token_to_id(token)
        return None if tid is None else int(tid)

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        """Encode ``text`` into token IDs with optional BOS/EOS markers."""
        if self.is_fallback:
            ids = list(self._backend.encode(text))
        else:
            ids = list(self._backend.encode(text).ids)
        if add_bos:
            ids = [self._bos_id, *ids]
        if add_eos:
            ids = [*ids, self._eos_id]
        return ids

    def decode(
        self,
        ids: Sequence[int],
        skip_special_tokens: bool = False,
    ) -> str:
        """Decode token IDs back into UTF-8 text."""
        int_ids = [int(i) for i in ids]
        if self.is_fallback:
            return str(self._backend.decode(int_ids, skip_special_tokens=skip_special_tokens))
        return str(self._backend.decode(int_ids, skip_special_tokens=skip_special_tokens))

    def save(self, path: str | Path) -> Path:
        """Save tokenizer state to a JSON file (or ``tokenizer.json`` inside a directory)."""
        out_path = _resolve_save_path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if self.is_fallback:
            out_path.write_text(json.dumps(self._backend.to_dict()), encoding="utf-8")
        else:
            self._backend.save(str(out_path))
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> KerbalTokenizer:
        """Load a saved tokenizer, auto-detecting fallback vs HF ``tokenizers`` format."""
        in_path = _resolve_load_path(path)
        raw = json.loads(in_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and raw.get("format") == _FALLBACK_FORMAT:
            return cls(_FallbackBPE.from_dict(raw), is_fallback=True)
        if not HAS_TOKENIZERS:
            raise RuntimeError(
                f"Cannot load HuggingFace tokenizers file {in_path} without the 'tokenizers' package"
            )
        return cls(Tokenizer.from_file(str(in_path)), is_fallback=False)

    @classmethod
    def train_from_iterator(
        cls,
        iterator: Iterable[str],
        vocab_size: int = 32768,
        min_frequency: int = 2,
        use_fallback: bool = False,
    ) -> KerbalTokenizer:
        """Train a byte-level BPE tokenizer from a text iterator."""
        if use_fallback or not HAS_TOKENIZERS:
            return cls(
                _FallbackBPE.train(
                    iterator=iterator,
                    vocab_size=vocab_size,
                    min_frequency=min_frequency,
                ),
                is_fallback=True,
            )

        tok = Tokenizer(BPE())
        tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
        tok.decoder = ByteLevelDecoder()
        trainer = BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=list(SPECIAL_TOKENS),
            initial_alphabet=ByteLevel.alphabet(),
        )
        tok.train_from_iterator(iterator, trainer=trainer)
        return cls(tok, is_fallback=False)
