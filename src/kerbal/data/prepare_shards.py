"""Streaming shard builder for Kerbal pre-training corpora.

Supports the locked Code-heavy data mix by default:
- ``starcoder2``: 50% (``OpenCoder-LLM/opc-fineweb-code-corpus``)
- ``fineweb_edu``: 35% (``HuggingFaceFW/fineweb-edu`` / ``sample-10BT``)
- ``finemath``: 15% (``HuggingFaceTB/finemath`` / ``finemath-4plus``)

Produces compact little-endian ``uint16`` ``.bin`` shards paired with a
SHA-256-verified ``manifest.json``. Includes a deterministic ``--synthetic``
mode for fast offline testing without downloading Hugging Face datasets.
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

DATA_PRESETS: dict[str, tuple[dict[str, float], dict[str, dict[str, Any]]]] = {
    "default": (DEFAULT_DATA_MIX, DEFAULT_HF_SOURCES),
    "anneal": (ANNEAL_DATA_MIX, ANNEAL_DATA_SOURCES),
}


@dataclass(frozen=True)
class ShardMetadata:
    """Metadata for a single ``uint16`` ``.bin`` shard file."""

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

    def to_dict(self) -> dict[str, Any]:
        return {
            "format_version": self.format_version,
            "dtype": self.dtype,
            "vocab_size": self.vocab_size,
            "eos_id": self.eos_id,
            "seed": self.seed,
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
            dtype=str(data["dtype"]),
            vocab_size=int(data["vocab_size"]),
            eos_id=int(data["eos_id"]),
            seed=int(data["seed"]),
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

    def __init__(self, vocab_size: int = 32000) -> None:
        if vocab_size < 260:
            raise ValueError(f"vocab_size must be >= 260, got {vocab_size}")
        self.vocab_size = int(vocab_size)
        self.pad_id = 0
        self.bos_id = 1
        self.eos_id = 2
        self._special_tokens: dict[str, int] = {
            "<|pad|>": 0,
            "<|bos|>": 1,
            "<|eos|>": 2,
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
        out_path.write_text(json.dumps({"type": "fallback", "vocab_size": self.vocab_size}, indent=2))
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> FallbackTokenizer:
        data = json.loads(Path(path).read_text())
        return cls(vocab_size=int(data.get("vocab_size", 32000)))


def load_tokenizer(path: str | Path | None = None, *, vocab_size: int = 32000) -> Any:
    """Load ``KerbalTokenizer`` when available and ``path`` is given, else ``FallbackTokenizer``."""
    if path is None:
        return FallbackTokenizer(vocab_size=vocab_size)
    p = Path(path)
    try:
        from kerbal.tokenizer.bpe32k import KerbalTokenizer  # type: ignore[import-not-found]

        return KerbalTokenizer.load(str(p))
    except Exception:
        if p.exists():
            try:
                return FallbackTokenizer.load(p)
            except Exception as exc:
                raise RuntimeError(
                    f"Could not load tokenizer from {p}: KerbalTokenizer unavailable and fallback load failed."
                ) from exc
        raise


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
) -> dict[str, Iterator[str]]:
    """Create streaming Hugging Face dataset text iterators for each source in ``mix``."""
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Streaming HF datasets requires the 'datasets' package. "
            "Install it or pass --synthetic for offline shard generation."
        ) from exc

    specs = {**DEFAULT_HF_SOURCES, **ANNEAL_DATA_SOURCES}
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
            ds = ds.shuffle(seed=seed + idx * 997, buffer_size=1024)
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
) -> dict[str, Iterator[str]]:
    """Generate deterministic offline synthetic documents for each mix source."""
    rng = np.random.default_rng(seed)

    def _code_docs(count: int) -> Iterator[str]:
        for i in range(count):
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
        for i in range(count):
            topic = topics[int(rng.integers(0, len(topics)))]
            yield (
                f"Article {i}: Understanding {topic} in modern language models. "
                f"Efficient inference relies on minimizing bytes moved per generated token while "
                f"preserving expressive capacity through normalization and residual pathways. "
                f"Researchers evaluate throughput, perplexity, and long-context retrieval jointly.\n"
            )

    def _math_docs(count: int) -> Iterator[str]:
        for i in range(count):
            a = int(rng.integers(2, 20))
            b = int(rng.integers(1, 15))
            c = a * a + b
            yield (
                f"Problem {i}: Compute {a}^2 + {b} and verify the linear recurrence x_{{t+1}} = {a} x_t + {b}. "
                f"Solution: First note {a} * {a} = {a * a}. Adding {b} yields {c}. "
                f"By induction the closed form scales geometrically with ratio {a}.\n"
            )

    def _generic_docs(label: str, count: int) -> Iterator[str]:
        for i in range(count):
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
) -> ShardMetadata:
    arr = np.asarray(tokens, dtype="<u2")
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
    shard_size: int = 50_000_000,
    val_ratio: float = 0.01,
    seed: int = 42,
    append_eos: bool = True,
) -> ShardManifest:
    """Tokenize streaming sources into ``uint16`` ``.bin`` shards and ``manifest.json``."""
    if max_tokens <= 0:
        raise ValueError(f"max_tokens must be positive, got {max_tokens}")
    if shard_size <= 0:
        raise ValueError(f"shard_size must be positive, got {shard_size}")
    if not (0.0 <= val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in [0.0, 1.0), got {val_ratio}")

    norm_mix = parse_mix_spec(mix)
    missing = [k for k in norm_mix if k not in sources]
    if missing:
        raise ValueError(f"Missing iterators for mix sources: {missing}")

    vocab_size = int(getattr(tokenizer, "vocab_size", 32000))
    eos_id = int(getattr(tokenizer, "eos_id", 2))
    if vocab_size - 1 > MAX_UINT16:
        raise ValueError(
            f"Tokenizer vocab_size={vocab_size} exceeds uint16 capacity ({MAX_UINT16 + 1})."
        )
    if not (0 <= eos_id <= MAX_UINT16):
        raise ValueError(f"eos_id={eos_id} out of uint16 range.")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    active_names = list(norm_mix.keys())
    active_iters: dict[str, Iterator[str]] = {k: iter(sources[k]) for k in active_names}
    source_counts: dict[str, int] = {k: 0 for k in active_names}

    rng_src = np.random.default_rng(seed)
    rng_split = np.random.default_rng(seed + 101)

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
        while len(buf) >= shard_size or (force and buf):
            take = min(len(buf), shard_size)
            chunk = np.asarray(buf[:take], dtype="<u2")
            del buf[:take]
            if split == "train":
                fname = f"shard_{train_shard_idx:05d}.bin"
                train_shard_idx += 1
            else:
                fname = f"val_{val_shard_idx:05d}.bin"
                val_shard_idx += 1
            shards.append(_write_shard_atomic(out_dir, fname, split, chunk))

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
        if min_id < 0 or max_id > MAX_UINT16:
            raise ValueError(
                f"Token IDs from source {chosen!r} out of uint16 range: [{min_id}, {max_id}]"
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
        dtype=SHARD_DTYPE,
        vocab_size=vocab_size,
        eos_id=eos_id,
        seed=seed,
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
    shard_size: int = 4096,
    val_ratio: float = 0.1,
    mix: str | Mapping[str, float] | None = None,
    tokenizer: Any | None = None,
    seed: int = 42,
) -> ShardManifest:
    """Build deterministic synthetic ``uint16`` shards for offline tests and smoke runs."""
    norm_mix = parse_mix_spec(DEFAULT_DATA_MIX if mix is None else mix)
    tok = FallbackTokenizer() if tokenizer is None else tokenizer
    est_docs = max(200, (max_tokens // 12) + 50)
    sources = synthetic_source_iterators(norm_mix, seed=seed, num_docs_per_source=est_docs)
    return build_shards(
        output_dir=output_dir,
        tokenizer=tok,
        sources=sources,
        mix=norm_mix,
        max_tokens=max_tokens,
        shard_size=shard_size,
        val_ratio=val_ratio,
        seed=seed,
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
    base_dir = path.parent
    total_counted = 0
    for shard in manifest.shards:
        shard_path = base_dir / shard.filename
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing shard file: {shard_path}")
        actual_size = shard_path.stat().st_size
        expected_size = shard.num_tokens * 2
        if actual_size != shard.nbytes or actual_size != expected_size:
            raise ValueError(
                f"Shard size mismatch for {shard.filename}: got {actual_size} bytes, "
                f"expected manifest nbytes={shard.nbytes} and num_tokens*2={expected_size}."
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
        description="Build SHA-256-verified uint16 .bin pre-training shards for Kerbal.",
    )
    parser.add_argument("--output-dir", type=str, required=True, help="Output shard directory.")
    parser.add_argument(
        "--preset",
        type=str,
        choices=sorted(DATA_PRESETS.keys()),
        default="default",
        help="Dataset mix preset ('default' or 'anneal').",
    )
    parser.add_argument(
        "--mix",
        type=str,
        default=None,
        help="Override source mix weights (e.g. 'starcoder2=0.50,fineweb_edu=0.35,finemath=0.15').",
    )
    parser.add_argument("--max-tokens", type=int, default=16384, help="Total tokens to emit.")
    parser.add_argument(
        "--shard-size", type=int, default=50_000_000, help="Maximum tokens per .bin shard."
    )
    parser.add_argument(
        "--val-ratio", type=float, default=0.01, help="Fraction of tokens allocated to val."
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--tokenizer", type=str, default=None, help="Path to tokenizer file.")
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
            f"Verified {len(manifest.shards)} shards "
            f"({manifest.total_tokens} tokens: train={manifest.train_tokens}, val={manifest.val_tokens})."
        )
        return 0

    preset_mix, preset_sources = DATA_PRESETS[args.preset]
    mix = parse_mix_spec(preset_mix if args.mix is None else args.mix)
    tokenizer = load_tokenizer(args.tokenizer, vocab_size=args.vocab_size)
    if args.synthetic:
        manifest = build_synthetic_shards(
            output_dir=args.output_dir,
            max_tokens=args.max_tokens,
            shard_size=args.shard_size,
            val_ratio=args.val_ratio,
            mix=mix,
            tokenizer=tokenizer,
            seed=args.seed,
        )
    else:
        sources = hf_source_iterators(mix, source_specs=preset_sources, seed=args.seed)
        manifest = build_shards(
            output_dir=args.output_dir,
            tokenizer=tokenizer,
            sources=sources,
            mix=mix,
            max_tokens=args.max_tokens,
            shard_size=args.shard_size,
            val_ratio=args.val_ratio,
            seed=args.seed,
        )

    print(
        f"Built {len(manifest.shards)} shards in {args.output_dir} "
        f"(total={manifest.total_tokens}, train={manifest.train_tokens}, val={manifest.val_tokens})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
