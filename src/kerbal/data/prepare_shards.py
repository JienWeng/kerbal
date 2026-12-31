"""Streaming shard builder for Kerbal pre-training corpora.

Supports the locked Code-heavy data mix by default:
- ``starcoder2``: 50% (``OpenCoder-LLM/opc-fineweb-code-corpus``)
- ``fineweb_edu``: 35% (``HuggingFaceFW/fineweb-edu`` / ``sample-10BT``)
- ``finemath``: 15% (``HuggingFaceTB/finemath`` / ``finemath-4plus``)

Also includes ``anneal``, 6-source ``mini_diverse``, and 4-source ``mini_anneal``
presets with modular ``--chunk-index`` progression, plus automatic ``uint32``
shard support for large-vocabulary tokenizers (e.g. ``Qwen/Qwen3-4B-Base``).

Produces compact little-endian ``uint16`` or ``uint32`` ``.bin`` shards paired
with a SHA-256-verified ``manifest.json``. Includes a deterministic
``--synthetic`` mode for fast offline testing without downloading Hugging Face
datasets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

FORMAT_VERSION = 1
SHARD_DTYPE = "uint16"
MAX_UINT16 = 65535
MAX_UINT32 = 4294967295
SUPPORTED_SHARD_DTYPES: tuple[str, ...] = ("uint16", "uint32")
DEFAULT_SHARD_SIZE = 50_000_000
MULTI_B_SHARD_SIZE = 100_000_000
MULTI_B_TOKEN_THRESHOLD = 1_000_000_000
CHUNK_SEED_STRIDE = 1_000_003


def shard_dtype_info(dtype: str) -> tuple[str, int, int]:
    """Return ``(numpy_dtype, bytes_per_token, max_token_id)`` for ``dtype``."""
    norm = str(dtype).strip().lower()
    if norm == "uint16":
        return "<u2", 2, MAX_UINT16
    if norm == "uint32":
        return "<u4", 4, MAX_UINT32
    raise ValueError(
        f"Unsupported shard dtype {dtype!r}; expected one of {SUPPORTED_SHARD_DTYPES}."
    )


def resolve_shard_dtype(vocab_size: int, dtype: str | None = None) -> str:
    """Resolve shard dtype, auto-selecting ``uint32`` when ``vocab_size > 65535``."""
    if vocab_size <= 0:
        raise ValueError(f"vocab_size must be positive, got {vocab_size}")
    if dtype is None or str(dtype).strip().lower() == "auto":
        resolved = "uint32" if vocab_size > MAX_UINT16 else "uint16"
    else:
        resolved = str(dtype).strip().lower()
        shard_dtype_info(resolved)
    _, _, max_val = shard_dtype_info(resolved)
    if vocab_size - 1 > max_val:
        raise ValueError(
            f"Tokenizer vocab_size={vocab_size} exceeds {resolved} capacity ({max_val + 1})."
        )
    return resolved


def default_shard_size(max_tokens: int, shard_size: int | None = None) -> int:
    """Return explicit ``shard_size`` or default (100M for >=1B packs, else 50M)."""
    if shard_size is not None:
        return int(shard_size)
    if int(max_tokens) >= MULTI_B_TOKEN_THRESHOLD:
        return MULTI_B_SHARD_SIZE
    return DEFAULT_SHARD_SIZE


def effective_chunk_seed(seed: int, chunk_index: int = 0) -> int:
    """Derive a deterministic non-overlapping seed for modular chunk ``chunk_index``."""
    if chunk_index < 0:
        raise ValueError(f"chunk_index must be >= 0, got {chunk_index}")
    return int(seed) + int(chunk_index) * CHUNK_SEED_STRIDE

DEFAULT_DATA_MIX: dict[str, float] = {
    "starcoder2": 0.50,
    "fineweb_edu": 0.35,
    "finemath": 0.15,
}

DEFAULT_HF_SOURCES: dict[str, dict[str, Any]] = {
    "starcoder2": {
        "path": "OpenCoder-LLM/opc-fineweb-code-corpus",
        "name": None,
        "split": "train",
        "text_field": "text",
    },
    "fineweb_edu": {
        "path": "HuggingFaceFW/fineweb-edu",
        "name": "sample-10BT",
        "split": "train",
        "text_field": "text",
    },
    "finemath": {
        "path": "HuggingFaceTB/finemath",
        "name": "finemath-4plus",
        "split": "train",
        "text_field": "text",
    },
}

ANNEAL_DATA_MIX: dict[str, float] = {
    "cosmopedia_v2": 0.45,
    "opc_code": 0.35,
    "finemath": 0.20,
}

ANNEAL_DATA_SOURCES: dict[str, dict[str, Any]] = {
    "cosmopedia_v2": {
        "path": "HuggingFaceTB/smollm-corpus",
        "name": "cosmopedia-v2",
        "split": "train",
        "text_field": "text",
    },
    "opc_code": {
        "path": "OpenCoder-LLM/opc-fineweb-code-corpus",
        "name": None,
        "split": "train",
        "text_field": "text",
    },
    "finemath": {
        "path": "HuggingFaceTB/finemath",
        "name": "finemath-4plus",
        "split": "train",
        "text_field": "text",
    },
}

MINI_DIVERSE_DATA_MIX: dict[str, float] = {
    "opc_code": 0.30,
    "fineweb_edu": 0.25,
    "dclm": 0.15,
    "cosmopedia_v2": 0.15,
    "finemath": 0.10,
    "wikipedia": 0.05,
}

MINI_DIVERSE_DATA_SOURCES: dict[str, dict[str, Any]] = {
    "opc_code": {
        "path": "OpenCoder-LLM/opc-fineweb-code-corpus",
        "name": None,
        "split": "train",
        "text_field": "text",
    },
    "fineweb_edu": {
        "path": "HuggingFaceFW/fineweb-edu",
        "name": "sample-100BT",
        "split": "train",
        "text_field": "text",
    },
    "dclm": {
        "path": "mlfoundations/dclm-baseline-1.0",
        "name": None,
        "split": "train",
        "text_field": "text",
    },
    "cosmopedia_v2": {
        "path": "HuggingFaceTB/smollm-corpus",
        "name": "cosmopedia-v2",
        "split": "train",
        "text_field": "text",
    },
    "finemath": {
        "path": "HuggingFaceTB/finemath",
        "name": "finemath-4plus",
        "split": "train",
        "text_field": "text",
    },
    "wikipedia": {
        "path": "wikimedia/wikipedia",
        "name": "20231101.en",
        "split": "train",
        "text_field": "text",
    },
}

MINI_ANNEAL_DATA_MIX: dict[str, float] = {
    "cosmopedia_v2": 0.40,
    "opc_code": 0.25,
    "finemath": 0.20,
    "wikipedia": 0.15,
}

MINI_ANNEAL_DATA_SOURCES: dict[str, dict[str, Any]] = {
    "cosmopedia_v2": {
        "path": "HuggingFaceTB/smollm-corpus",
        "name": "cosmopedia-v2",
        "split": "train",
        "text_field": "text",
    },
    "opc_code": {
        "path": "OpenCoder-LLM/opc-fineweb-code-corpus",
        "name": None,
        "split": "train",
        "text_field": "text",
    },
    "finemath": {
        "path": "HuggingFaceTB/finemath",
        "name": "finemath-4plus",
        "split": "train",
        "text_field": "text",
    },
    "wikipedia": {
        "path": "wikimedia/wikipedia",
        "name": "20231101.en",
        "split": "train",
        "text_field": "text",
    },
}

DATA_PRESETS: dict[str, tuple[dict[str, float], dict[str, dict[str, Any]]]] = {
    "default": (DEFAULT_DATA_MIX, DEFAULT_HF_SOURCES),
    "anneal": (ANNEAL_DATA_MIX, ANNEAL_DATA_SOURCES),
    "mini_diverse": (MINI_DIVERSE_DATA_MIX, MINI_DIVERSE_DATA_SOURCES),
    "mini_anneal": (MINI_ANNEAL_DATA_MIX, MINI_ANNEAL_DATA_SOURCES),
}


@dataclass(frozen=True)
class ShardMetadata:
    """Metadata for a single ``uint16`` or ``uint32`` ``.bin`` shard file."""

    filename: str
    split: str
    num_tokens: int
    nbytes: int
    sha256: str


@dataclass
class ShardManifest:
    """Manifest describing a complete sharded dataset and SHA-256 digests."""

    format_version: int
    dtype: str
    vocab_size: int
    eos_id: int
    seed: int
    target_mix: dict[str, float]
    actual_mix: dict[str, float]
    source_token_counts: dict[str, int]
    total_tokens: int
    train_tokens: int
    val_tokens: int
    shards: list[ShardMetadata]
    chunk_index: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "format_version": self.format_version,
            "dtype": self.dtype,
            "vocab_size": self.vocab_size,
            "eos_id": self.eos_id,
            "seed": self.seed,
            "chunk_index": self.chunk_index,
            "target_mix": dict(self.target_mix),
            "actual_mix": dict(self.actual_mix),
            "source_token_counts": dict(self.source_token_counts),
            "total_tokens": self.total_tokens,
            "train_tokens": self.train_tokens,
            "val_tokens": self.val_tokens,
            "shards": [asdict(s) for s in self.shards],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ShardManifest:
        dtype = str(data.get("dtype", SHARD_DTYPE))
        shard_dtype_info(dtype)
        shards = [
            ShardMetadata(
                filename=str(s["filename"]),
                split=str(s["split"]),
                num_tokens=int(s["num_tokens"]),
                nbytes=int(s["nbytes"]),
                sha256=str(s["sha256"]),
            )
            for s in data["shards"]
        ]
        return cls(
            format_version=int(data["format_version"]),
            dtype=dtype,
            vocab_size=int(data["vocab_size"]),
            eos_id=int(data["eos_id"]),
            seed=int(data["seed"]),
            chunk_index=int(data.get("chunk_index", 0)),
            target_mix={str(k): float(v) for k, v in data["target_mix"].items()},
            actual_mix={str(k): float(v) for k, v in data["actual_mix"].items()},
            source_token_counts={
                str(k): int(v) for k, v in data["source_token_counts"].items()
            },
            total_tokens=int(data["total_tokens"]),
            train_tokens=int(data["train_tokens"]),
            val_tokens=int(data["val_tokens"]),
            shards=shards,
        )

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n")
        os.replace(tmp_path, out_path)
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> ShardManifest:
        manifest_path = Path(path)
        data = json.loads(manifest_path.read_text())
        return cls.from_dict(data)

    def shards_for_split(self, split: str) -> list[ShardMetadata]:
        return [s for s in self.shards if s.split == split]


class FallbackTokenizer:
    """Deterministic offline tokenizer for synthetic builds and tests.

    Maps special tokens to ``0=pad, 1=bos, 2=eos`` and encodes text deterministically
    into token IDs in ``[3, vocab_size - 1]``.
    """

    def __init__(self, vocab_size: int = 32000, *, eos_id: int = 2) -> None:
        if vocab_size < 260:
            raise ValueError(f"vocab_size must be >= 260, got {vocab_size}")
        if not (0 <= eos_id < vocab_size):
            raise ValueError(f"eos_id={eos_id} must be in [0, {vocab_size})")
        self.vocab_size = int(vocab_size)
        self.pad_id = 0
        self.bos_id = 1
        self.eos_id = int(eos_id)
        self._special_tokens: dict[str, int] = {
            "<|pad|>": 0,
            "<|bos|>": 1,
            "<|eos|>": self.eos_id,
            "<|system|>": 3,
            "<|user|>": 4,
            "<|assistant|>": 5,
            "<|end|>": 6,
        }
        self._id_to_special: dict[int, str] = {v: k for k, v in self._special_tokens.items()}
        self._byte_offset = 16
        self._word_offset = 272
        self._word_buckets = max(1, self.vocab_size - self._word_offset)

    def token_to_id(self, token: str) -> int | None:
        return self._special_tokens.get(token)

    def _hash_token(self, piece: str) -> int:
        digest = hashlib.blake2b(piece.encode("utf-8"), digest_size=4).digest()
        val = int.from_bytes(digest, "little")
        return self._word_offset + (val % self._word_buckets)

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        ids: list[int] = []
        i = 0
        n = len(text)
        while i < n:
            matched_special = False
            if text[i] == "<":
                for tok, tid in self._special_tokens.items():
                    if text.startswith(tok, i):
                        ids.append(tid)
                        i += len(tok)
                        matched_special = True
                        break
            if matched_special:
                continue
            j = i
            while j < n and not (text[j] == "<" and any(text.startswith(t, j) for t in self._special_tokens)):
                if text[j].isspace():
                    if j > i:
                        break
                    j += 1
                    break
                j += 1
            chunk = text[i:j]
            raw = chunk.encode("utf-8")
            if len(chunk) == 1 and len(raw) == 1:
                ids.append(self._byte_offset + raw[0])
            else:
                ids.append(self._hash_token(chunk))
            i = j
        return ids

    def decode(self, ids: Iterable[int]) -> str:
        parts: list[str] = []
        for raw_id in ids:
            tid = int(raw_id)
            if tid in self._id_to_special:
                parts.append(self._id_to_special[tid])
            elif self._byte_offset <= tid < self._byte_offset + 256:
                parts.append(bytes([tid - self._byte_offset]).decode("utf-8", errors="replace"))
            else:
                parts.append(f"<{tid}>")
        return "".join(parts)

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(
                {"type": "fallback", "vocab_size": self.vocab_size, "eos_id": self.eos_id},
                indent=2,
            )
        )
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> FallbackTokenizer:
        data = json.loads(Path(path).read_text())
        return cls(
            vocab_size=int(data.get("vocab_size", 32000)),
            eos_id=int(data.get("eos_id", 2)),
        )


class HFTokenizerAdapter:
    """Thin adapter around ``transformers.PreTrainedTokenizerBase`` for Kerbal pipelines.

    Dynamically reads ``eos_token_id`` (e.g. ``151643`` for ``Qwen/Qwen3-4B-Base``)
    and ``vocab_size`` without ever hardcoding special token IDs.
    """

    def __init__(self, hf_tokenizer: Any) -> None:
        self._tok = hf_tokenizer
        raw_eos = getattr(hf_tokenizer, "eos_token_id", None)
        if raw_eos is None:
            raise ValueError(
                "Hugging Face tokenizer does not define `eos_token_id`; "
                "cannot pack shards without a valid EOS token ID."
            )
        self.eos_id = int(raw_eos)
        raw_bos = getattr(hf_tokenizer, "bos_token_id", None)
        self.bos_id = int(raw_bos) if raw_bos is not None else self.eos_id
        raw_pad = getattr(hf_tokenizer, "pad_token_id", None)
        self.pad_id = int(raw_pad) if raw_pad is not None else self.eos_id

        base_vocab = int(getattr(hf_tokenizer, "vocab_size", 0) or 0)
        try:
            total_vocab = len(hf_tokenizer)
        except Exception:
            total_vocab = base_vocab
        self.vocab_size = max(base_vocab, total_vocab, self.eos_id + 1)

    def token_to_id(self, token: str) -> int | None:
        converter = getattr(self._tok, "convert_tokens_to_ids", None)
        if converter is None:
            return None
        tid = converter(token)
        if tid is None:
            return None
        unk_id = getattr(self._tok, "unk_token_id", None)
        unk_tok = getattr(self._tok, "unk_token", None)
        if unk_id is not None and int(tid) == int(unk_id) and token != unk_tok:
            return None
        return int(tid)

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        try:
            ids = self._tok.encode(text, add_special_tokens=False)
        except TypeError:
            ids = self._tok.encode(text)
        return [int(t) for t in ids]

    def decode(self, ids: Iterable[int]) -> str:
        id_list = [int(t) for t in ids]
        try:
            return str(self._tok.decode(id_list, skip_special_tokens=False))
        except TypeError:
            return str(self._tok.decode(id_list))


def _load_hf_tokenizer(name_or_path: str) -> HFTokenizerAdapter:
    try:
        from transformers import AutoTokenizer  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            f"Loading Hugging Face tokenizer {name_or_path!r} requires the 'transformers' "
            "package. Install it or provide a local tokenizer.json path."
        ) from exc
    hf_tok = AutoTokenizer.from_pretrained(name_or_path)
    return HFTokenizerAdapter(hf_tok)


def load_tokenizer(path: str | Path | None = None, *, vocab_size: int = 32000) -> Any:
    """Load a local ``KerbalTokenizer``, HF pretrained tokenizer, or ``FallbackTokenizer``.

    Resolution order when ``path`` is provided:
    1. Existing local file: ``KerbalTokenizer.load`` -> ``FallbackTokenizer.load``.
    2. Existing local directory: ``transformers.AutoTokenizer.from_pretrained`` ->
       ``KerbalTokenizer.load(<dir>/tokenizer.json)``.
    3. Non-existent local path (e.g. HF Hub repo ID like ``Qwen/Qwen3-4B-Base``):
       ``transformers.AutoTokenizer.from_pretrained``.
    """
    if path is None:
        return FallbackTokenizer(vocab_size=vocab_size)
    path_str = str(path)
    p = Path(path)

    if p.is_file():
        try:
            from kerbal.tokenizer.bpe32k import KerbalTokenizer  # type: ignore[import-not-found]

            return KerbalTokenizer.load(str(p))
        except Exception:
            try:
                return FallbackTokenizer.load(p)
            except Exception as exc:
                raise RuntimeError(
                    f"Could not load tokenizer from {p}: KerbalTokenizer unavailable and fallback load failed."
                ) from exc

    if p.is_dir():
        try:
            return _load_hf_tokenizer(str(p))
        except Exception as hf_exc:
            tok_json = p / "tokenizer.json"
            if tok_json.is_file():
                try:
                    from kerbal.tokenizer.bpe32k import KerbalTokenizer  # type: ignore[import-not-found]

                    return KerbalTokenizer.load(str(tok_json))
                except Exception:
                    pass
            raise RuntimeError(
                f"Could not load tokenizer from directory {p}: {hf_exc}"
            ) from hf_exc

    return _load_hf_tokenizer(path_str)


def parse_mix_spec(mix: str | Mapping[str, float]) -> dict[str, float]:
    """Parse and normalize a dataset mix specification to sum to ``1.0``."""
    parsed: dict[str, float] = {}
    if isinstance(mix, str):
        items = [part.strip() for part in mix.split(",") if part.strip()]
        if not items:
            raise ValueError("Mix specification string is empty.")
        for item in items:
            if "=" in item:
                name, weight_str = item.split("=", 1)
            elif ":" in item:
                name, weight_str = item.split(":", 1)
            else:
                raise ValueError(
                    f"Invalid mix entry {item!r}; expected 'source=weight' or 'source:weight'."
                )
            key = name.strip()
            if not key:
                raise ValueError(f"Empty source name in mix entry {item!r}.")
            weight = float(weight_str.strip())
            if weight < 0.0:
                raise ValueError(f"Negative weight {weight} for source {key!r}.")
            parsed[key] = parsed.get(key, 0.0) + weight
    elif isinstance(mix, Mapping):
        for name, weight in mix.items():
            key = str(name).strip()
            val = float(weight)
            if not key:
                raise ValueError("Empty source name in mix mapping.")
            if val < 0.0:
                raise ValueError(f"Negative weight {val} for source {key!r}.")
            parsed[key] = val
    else:
        raise TypeError(f"Unsupported mix type: {type(mix).__name__}")

    total = sum(parsed.values())
    if total <= 0.0:
        raise ValueError("Mix weights must sum to a positive value.")

    normalized = {k: v / total for k, v in parsed.items() if v > 0.0}
    if not normalized:
        raise ValueError("Mix contains no sources with positive weight.")
    return normalized


def hf_source_iterators(
    mix: Mapping[str, float],
    source_specs: Mapping[str, Mapping[str, Any]] | None = None,
    *,
    seed: int = 42,
    chunk_index: int = 0,
    skip_docs_per_chunk: int = 0,
) -> dict[str, Iterator[str]]:
    """Create streaming Hugging Face dataset text iterators for each source in ``mix``."""
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Streaming HF datasets requires the 'datasets' package. "
            "Install it or pass --synthetic for offline shard generation."
        ) from exc

    if skip_docs_per_chunk < 0:
        raise ValueError(f"skip_docs_per_chunk must be >= 0, got {skip_docs_per_chunk}")
    eff_seed = effective_chunk_seed(seed, chunk_index)

    specs = {
        **MINI_DIVERSE_DATA_SOURCES,
        **MINI_ANNEAL_DATA_SOURCES,
        **ANNEAL_DATA_SOURCES,
        **DEFAULT_HF_SOURCES,
    }
    if source_specs:
        for k, v in source_specs.items():
            specs[k] = dict(v)

    iterators: dict[str, Iterator[str]] = {}
    for idx, name in enumerate(mix):
        if name not in specs:
            raise ValueError(f"Unknown HF source {name!r}; provide source_specs for it.")
        spec = specs[name]
        ds = load_dataset(
            spec["path"],
            name=spec.get("name"),
            split=spec.get("split", "train"),
            streaming=True,
        )
        if hasattr(ds, "shuffle"):
            ds = ds.shuffle(seed=eff_seed + idx * 997, buffer_size=1024)
        if chunk_index > 0 and skip_docs_per_chunk > 0 and hasattr(ds, "skip"):
            ds = ds.skip(chunk_index * skip_docs_per_chunk)
        text_field = str(spec.get("text_field", "text"))

        def _gen(stream: Iterable[Mapping[str, Any]], field: str) -> Iterator[str]:
            for row in stream:
                text = row.get(field)
                if text is None:
                    text = row.get("content") if "content" in row else row.get("text")
                if isinstance(text, str) and text:
                    yield text

        iterators[name] = _gen(ds, text_field)
    return iterators


def synthetic_source_iterators(
    mix: Mapping[str, float],
    *,
    seed: int = 42,
    num_docs_per_source: int = 500,
    chunk_index: int = 0,
) -> dict[str, Iterator[str]]:
    """Generate deterministic offline synthetic documents for each mix source."""
    eff_seed = effective_chunk_seed(seed, chunk_index)
    doc_offset = int(chunk_index) * int(num_docs_per_source)
    rng = np.random.default_rng(eff_seed)

    def _code_docs(count: int) -> Iterator[str]:
        for j in range(count):
            i = doc_offset + j
            n = int(rng.integers(2, 16))
            yield (
                f"def kernel_{i}(x: list[float], scale: float = 0.{n}) -> list[float]:\n"
                f"    acc = 0.0\n"
                f"    out = []\n"
                f"    for idx, val in enumerate(x):\n"
                f"        acc += val * scale + (idx % {n})\n"
                f"        out.append(acc)\n"
                f"    return out\n"
                f"fn dot_{i}(a: &[i32], b: &[i32]) -> i32 {{ a.iter().zip(b).map(|(x, y)| x * y).sum() }}\n"
            )

    def _edu_docs(count: int) -> Iterator[str]:
        topics = [
            "linear attention",
            "ternary quantization",
            "memory bandwidth",
            "recurrent state updates",
            "numerical stability",
            "cache coherence",
        ]
        for j in range(count):
            i = doc_offset + j
            topic = topics[int(rng.integers(0, len(topics)))]
            yield (
                f"Article {i}: Understanding {topic} in modern language models. "
                f"Efficient inference relies on minimizing bytes moved per generated token while "
                f"preserving expressive capacity through normalization and residual pathways. "
                f"Researchers evaluate throughput, perplexity, and long-context retrieval jointly.\n"
            )

    def _math_docs(count: int) -> Iterator[str]:
        for j in range(count):
            i = doc_offset + j
            a = int(rng.integers(2, 20))
            b = int(rng.integers(1, 15))
            c = a * a + b
            yield (
                f"Problem {i}: Compute {a}^2 + {b} and verify the linear recurrence x_{{t+1}} = {a} x_t + {b}. "
                f"Solution: First note {a} * {a} = {a * a}. Adding {b} yields {c}. "
                f"By induction the closed form scales geometrically with ratio {a}.\n"
            )

    def _generic_docs(label: str, count: int) -> Iterator[str]:
        for j in range(count):
            i = doc_offset + j
            val = int(rng.integers(100, 9999))
            yield f"Source {label} document {i} payload token sequence {val} end.\n"

    iterators: dict[str, Iterator[str]] = {}
    for name in mix:
        if "code" in name or "star" in name:
            iterators[name] = _code_docs(num_docs_per_source)
        elif "edu" in name or "web" in name or "cosmo" in name or "textbook" in name:
            iterators[name] = _edu_docs(num_docs_per_source)
        elif "math" in name:
            iterators[name] = _math_docs(num_docs_per_source)
        else:
            iterators[name] = _generic_docs(name, num_docs_per_source)
    return iterators


def _write_shard_atomic(
    output_dir: Path,
    filename: str,
    split: str,
    tokens: np.ndarray,
    *,
    dtype: str = SHARD_DTYPE,
) -> ShardMetadata:
    np_dtype, _, _ = shard_dtype_info(dtype)
    arr = np.asarray(tokens, dtype=np_dtype)
    raw = arr.tobytes()
    digest = hashlib.sha256(raw).hexdigest()
    target = output_dir / filename
    tmp = output_dir / f".{filename}.tmp"
    with tmp.open("wb") as fh:
        fh.write(raw)
        fh.flush()
    os.replace(tmp, target)
    return ShardMetadata(
        filename=filename,
        split=split,
        num_tokens=int(arr.size),
        nbytes=len(raw),
        sha256=digest,
    )


def _compute_sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def build_shards(
    output_dir: str | Path,
    tokenizer: Any,
    sources: Mapping[str, Iterable[str]],
    *,
    mix: str | Mapping[str, float] = DEFAULT_DATA_MIX,
    max_tokens: int,
    shard_size: int | None = None,
    val_ratio: float = 0.01,
    seed: int = 42,
    chunk_index: int = 0,
    dtype: str | None = None,
    append_eos: bool = True,
) -> ShardManifest:
    """Tokenize streaming sources into ``uint16``/``uint32`` ``.bin`` shards and ``manifest.json``."""
    if max_tokens <= 0:
        raise ValueError(f"max_tokens must be positive, got {max_tokens}")
    resolved_shard_size = default_shard_size(max_tokens, shard_size)
    if resolved_shard_size <= 0:
        raise ValueError(f"shard_size must be positive, got {resolved_shard_size}")
    if not (0.0 <= val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in [0.0, 1.0), got {val_ratio}")

    eff_seed = effective_chunk_seed(seed, chunk_index)

    norm_mix = parse_mix_spec(mix)
    missing = [k for k in norm_mix if k not in sources]
    if missing:
        raise ValueError(f"Missing iterators for mix sources: {missing}")

    vocab_size = int(getattr(tokenizer, "vocab_size", 32000))
    eos_id = int(getattr(tokenizer, "eos_id", 2))
    resolved_dtype = resolve_shard_dtype(vocab_size, dtype)
    np_dtype, _, max_token_id = shard_dtype_info(resolved_dtype)
    if not (0 <= eos_id <= max_token_id):
        raise ValueError(f"eos_id={eos_id} out of {resolved_dtype} range [0, {max_token_id}].")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    active_names = list(norm_mix.keys())
    active_iters: dict[str, Iterator[str]] = {k: iter(sources[k]) for k in active_names}
    source_counts: dict[str, int] = {k: 0 for k in active_names}

    rng_src = np.random.default_rng(eff_seed)
    rng_split = np.random.default_rng(eff_seed + 101)

    target_val_tokens = round(max_tokens * val_ratio)
    target_train_tokens = max_tokens - target_val_tokens

    train_buf: list[int] = []
    val_buf: list[int] = []
    train_shard_idx = 0
    val_shard_idx = 0
    train_tokens = 0
    val_tokens = 0
    shards: list[ShardMetadata] = []

    def _flush_buf(split: str, buf: list[int], force: bool = False) -> None:
        nonlocal train_shard_idx, val_shard_idx
        while len(buf) >= resolved_shard_size or (force and buf):
            take = min(len(buf), resolved_shard_size)
            chunk = np.asarray(buf[:take], dtype=np_dtype)
            del buf[:take]
            if split == "train":
                fname = f"shard_{train_shard_idx:05d}.bin"
                train_shard_idx += 1
            else:
                fname = f"val_{val_shard_idx:05d}.bin"
                val_shard_idx += 1
            shards.append(
                _write_shard_atomic(out_dir, fname, split, chunk, dtype=resolved_dtype)
            )

    while (train_tokens + val_tokens) < max_tokens and active_names:
        total_so_far = train_tokens + val_tokens
        if total_so_far == 0:
            weights = np.asarray([norm_mix[k] for k in active_names], dtype=np.float64)
            weights /= weights.sum()
            chosen = str(rng_src.choice(active_names, p=weights))
        else:
            active_w_sum = sum(norm_mix[k] for k in active_names)
            # Token-level deficit scheduling guarantees exact token mix proportions
            # even when average document lengths differ sharply across corpora.
            chosen = max(
                active_names,
                key=lambda k: (
                    (norm_mix[k] / active_w_sum) * float(total_so_far) - float(source_counts[k]),
                    float(rng_src.random()),
                ),
            )

        try:
            text = next(active_iters[chosen])
        except StopIteration:
            active_names.remove(chosen)
            continue

        if not text:
            continue

        ids = [int(t) for t in tokenizer.encode(text)]
        if append_eos:
            ids.append(eos_id)
        if not ids:
            continue

        min_id = min(ids)
        max_id = max(ids)
        if min_id < 0 or max_id > max_token_id:
            raise ValueError(
                f"Token IDs from source {chosen!r} out of {resolved_dtype} range: [{min_id}, {max_id}]"
            )

        remaining_total = max_tokens - (train_tokens + val_tokens)
        if len(ids) > remaining_total:
            ids = ids[:remaining_total]

        need_val = target_val_tokens - val_tokens
        need_train = target_train_tokens - train_tokens
        if need_val <= 0:
            split = "train"
        elif need_train <= 0:
            split = "val"
        else:
            split = "val" if float(rng_split.random()) < (need_val / (need_val + need_train)) else "train"

        if split == "val":
            if len(ids) > need_val:
                val_part = ids[:need_val]
                train_part = ids[need_val:]
                val_buf.extend(val_part)
                val_tokens += len(val_part)
                source_counts[chosen] += len(val_part)
                _flush_buf("val", val_buf)
                if train_part:
                    train_buf.extend(train_part)
                    train_tokens += len(train_part)
                    source_counts[chosen] += len(train_part)
                    _flush_buf("train", train_buf)
            else:
                val_buf.extend(ids)
                val_tokens += len(ids)
                source_counts[chosen] += len(ids)
                _flush_buf("val", val_buf)
        else:
            if len(ids) > need_train:
                train_part = ids[:need_train]
                val_part = ids[need_train:]
                train_buf.extend(train_part)
                train_tokens += len(train_part)
                source_counts[chosen] += len(train_part)
                _flush_buf("train", train_buf)
                if val_part:
                    val_buf.extend(val_part)
                    val_tokens += len(val_part)
                    source_counts[chosen] += len(val_part)
                    _flush_buf("val", val_buf)
            else:
                train_buf.extend(ids)
                train_tokens += len(ids)
                source_counts[chosen] += len(ids)
                _flush_buf("train", train_buf)

    _flush_buf("train", train_buf, force=True)
    _flush_buf("val", val_buf, force=True)

    total_tokens = train_tokens + val_tokens
    if total_tokens == 0:
        raise ValueError("No tokens were produced from the provided sources.")

    actual_mix = {
        k: source_counts[k] / float(total_tokens) for k in norm_mix
    }
    manifest = ShardManifest(
        format_version=FORMAT_VERSION,
        dtype=resolved_dtype,
        vocab_size=vocab_size,
        eos_id=eos_id,
        seed=seed,
        chunk_index=int(chunk_index),
        target_mix=norm_mix,
        actual_mix=actual_mix,
        source_token_counts=source_counts,
        total_tokens=total_tokens,
        train_tokens=train_tokens,
        val_tokens=val_tokens,
        shards=shards,
    )
    manifest.save(out_dir / "manifest.json")
    return manifest


def build_synthetic_shards(
    output_dir: str | Path,
    *,
    max_tokens: int = 16384,
    shard_size: int | None = 4096,
    val_ratio: float = 0.1,
    mix: str | Mapping[str, float] | None = None,
    tokenizer: Any | None = None,
    seed: int = 42,
    chunk_index: int = 0,
    dtype: str | None = None,
) -> ShardManifest:
    """Build deterministic synthetic ``uint16``/``uint32`` shards for offline tests and smoke runs."""
    norm_mix = parse_mix_spec(DEFAULT_DATA_MIX if mix is None else mix)
    tok = FallbackTokenizer() if tokenizer is None else tokenizer
    est_docs = max(200, (max_tokens // 12) + 50)
    sources = synthetic_source_iterators(
        norm_mix, seed=seed, num_docs_per_source=est_docs, chunk_index=chunk_index
    )
    return build_shards(
        output_dir=output_dir,
        tokenizer=tok,
        sources=sources,
        mix=norm_mix,
        max_tokens=max_tokens,
        shard_size=shard_size,
        val_ratio=val_ratio,
        seed=seed,
        chunk_index=chunk_index,
        dtype=dtype,
        append_eos=True,
    )


def verify_shard_manifest(manifest_path: str | Path) -> ShardManifest:
    """Verify every shard listed in ``manifest.json`` exists with exact size and SHA-256."""
    path = Path(manifest_path)
    if path.is_dir():
        path = path / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"Shard manifest not found: {path}")

    manifest = ShardManifest.load(path)
    _, itemsize, _ = shard_dtype_info(manifest.dtype)
    base_dir = path.parent
    total_counted = 0
    for shard in manifest.shards:
        shard_path = base_dir / shard.filename
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing shard file: {shard_path}")
        actual_size = shard_path.stat().st_size
        expected_size = shard.num_tokens * itemsize
        if actual_size != shard.nbytes or actual_size != expected_size:
            raise ValueError(
                f"Shard size mismatch for {shard.filename}: got {actual_size} bytes, "
                f"expected manifest nbytes={shard.nbytes} and "
                f"num_tokens*{itemsize}={expected_size} (dtype={manifest.dtype})."
            )
        actual_sha = _compute_sha256_file(shard_path)
        if actual_sha != shard.sha256:
            raise ValueError(
                f"SHA-256 checksum mismatch for {shard.filename}: "
                f"expected {shard.sha256}, got {actual_sha}."
            )
        total_counted += shard.num_tokens

    if total_counted != manifest.total_tokens:
        raise ValueError(
            f"Total token mismatch in manifest: sum(shards)={total_counted}, "
            f"manifest.total_tokens={manifest.total_tokens}."
        )
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kerbal-prepare-data",
        description="Build SHA-256-verified uint16/uint32 .bin pre-training shards for Kerbal.",
    )
    parser.add_argument("--output-dir", type=str, required=True, help="Output shard directory.")
    parser.add_argument(
        "--preset",
        type=str,
        choices=sorted(DATA_PRESETS.keys()),
        default="default",
        help="Dataset mix preset ('default', 'anneal', 'mini_diverse', or 'mini_anneal').",
    )
    parser.add_argument(
        "--mix",
        type=str,
        default=None,
        help="Override source mix weights (e.g. 'starcoder2=0.50,fineweb_edu=0.35,finemath=0.15').",
    )
    parser.add_argument("--max-tokens", type=int, default=16384, help="Total tokens to emit.")
    parser.add_argument(
        "--shard-size",
        "--tokens-per-shard",
        dest="shard_size",
        type=int,
        default=None,
        help="Maximum tokens per .bin shard (default: 50M, or 100M when --max-tokens >= 1B).",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        choices=["auto", "uint16", "uint32"],
        default="auto",
        help="Shard token dtype ('auto' selects uint32 when vocab_size > 65535, else uint16).",
    )
    parser.add_argument(
        "--chunk-index",
        type=int,
        default=0,
        help="0-based modular chunk index for deterministic non-overlapping seed/offset progression.",
    )
    parser.add_argument(
        "--val-ratio", type=float, default=0.01, help="Fraction of tokens allocated to val."
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--tokenizer",
        type=str,
        default=None,
        help="Local tokenizer path or Hugging Face Hub model ID (e.g. 'Qwen/Qwen3-4B-Base').",
    )
    parser.add_argument("--vocab-size", type=int, default=32000, help="Fallback vocab size.")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use offline synthetic text generators instead of Hugging Face streaming.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify an existing manifest.json in --output-dir instead of building.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.verify:
        manifest = verify_shard_manifest(args.output_dir)
        print(
            f"Verified {len(manifest.shards)} shards ({manifest.dtype}, "
            f"{manifest.total_tokens} tokens: train={manifest.train_tokens}, val={manifest.val_tokens})."
        )
        return 0

    preset_mix, preset_sources = DATA_PRESETS[args.preset]
    mix = parse_mix_spec(preset_mix if args.mix is None else args.mix)
    tokenizer = load_tokenizer(args.tokenizer, vocab_size=args.vocab_size)
    shard_size = default_shard_size(args.max_tokens, args.shard_size)
    dtype = None if args.dtype == "auto" else args.dtype

    if args.synthetic:
        manifest = build_synthetic_shards(
            output_dir=args.output_dir,
            max_tokens=args.max_tokens,
            shard_size=shard_size,
            val_ratio=args.val_ratio,
            mix=mix,
            tokenizer=tokenizer,
            seed=args.seed,
            chunk_index=args.chunk_index,
            dtype=dtype,
        )
    else:
        sources = hf_source_iterators(
            mix,
            source_specs=preset_sources,
            seed=args.seed,
            chunk_index=args.chunk_index,
        )
        manifest = build_shards(
            output_dir=args.output_dir,
            tokenizer=tokenizer,
            sources=sources,
            mix=mix,
            max_tokens=args.max_tokens,
            shard_size=shard_size,
            val_ratio=args.val_ratio,
            seed=args.seed,
            chunk_index=args.chunk_index,
            dtype=dtype,
        )

    print(
        f"Built {len(manifest.shards)} shards in {args.output_dir} "
        f"(dtype={manifest.dtype}, chunk_index={manifest.chunk_index}, "
        f"total={manifest.total_tokens}, train={manifest.train_tokens}, val={manifest.val_tokens})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
