"""Zero-copy memmap shard dataloader with deterministic step-level resume."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from kerbal.data.prepare_shards import (
    SHARD_DTYPE,
    ShardManifest,
    shard_dtype_info,
    verify_shard_manifest,
)

LOADER_STATE_VERSION = 1


@dataclass
class DataLoaderState:
    """Serializable cursor state for exact step-level checkpoint resume."""

    version: int
    split: str
    seed: int
    epoch: int
    block_cursor: int
    step: int
    batch_size: int
    seq_len: int
    shuffle: bool
    drop_last: bool
    total_blocks: int
    rank: int
    world_size: int


def _entries_from_manifest(
    manifest_path: Path,
    split: str,
    verify_checksums: bool,
    explicit_dtype: str | None,
) -> list[tuple[Path, str]]:
    manifest = (
        verify_shard_manifest(manifest_path)
        if verify_checksums
        else ShardManifest.load(manifest_path)
    )
    if explicit_dtype is not None and manifest.dtype != explicit_dtype:
        raise ValueError(
            f"Manifest {manifest_path} has dtype={manifest.dtype!r}, "
            f"which does not match requested dtype={explicit_dtype!r}."
        )
    metas = manifest.shards_for_split(split)
    return [(manifest_path.parent / m.filename, manifest.dtype) for m in metas]


def _resolve_single_source(
    item: str | Path,
    split: str,
    verify_checksums: bool,
    explicit_dtype: str | None,
) -> list[tuple[Path, str]]:
    p = Path(item)
    if p.is_file() and p.suffix == ".json":
        return _entries_from_manifest(p, split, verify_checksums, explicit_dtype)
    if p.is_dir():
        direct_manifest = p / "manifest.json"
        if direct_manifest.is_file():
            return _entries_from_manifest(direct_manifest, split, verify_checksums, explicit_dtype)
        chunk_manifests = sorted(p.glob("chunk_*/manifest.json"))
        if chunk_manifests:
            chained: list[tuple[Path, str]] = []
            for cm in chunk_manifests:
                chained.extend(_entries_from_manifest(cm, split, verify_checksums, explicit_dtype))
            return chained
        prefix = "val_" if split == "val" else "shard_"
        bins = sorted(p.glob(f"{prefix}*.bin"))
        if not bins:
            bins = sorted(p.glob("*.bin"))
        if not bins:
            raise FileNotFoundError(f"No .bin shards found in {p}")
        default_dtype = SHARD_DTYPE if explicit_dtype is None else explicit_dtype
        return [(b, default_dtype) for b in bins]
    if p.is_file() and p.suffix == ".bin":
        default_dtype = SHARD_DTYPE if explicit_dtype is None else explicit_dtype
        return [(p, default_dtype)]
    raise FileNotFoundError(f"Shard source not found: {p}")


def _resolve_shard_entries(
    source: str | Path | Sequence[str | Path],
    split: str,
    verify_checksums: bool,
    explicit_dtype: str | None = None,
) -> list[tuple[Path, str]]:
    if explicit_dtype is not None:
        shard_dtype_info(explicit_dtype)

    if isinstance(source, str) and "," in source and not Path(source).exists():
        parts = [part.strip() for part in source.split(",") if part.strip()]
        if not parts:
            raise ValueError("Shard source specification is empty.")
        entries: list[tuple[Path, str]] = []
        for part in parts:
            entries.extend(_resolve_single_source(part, split, verify_checksums, explicit_dtype))
        if not entries:
            raise ValueError(f"No shards found for split={split!r} in {source!r}")
        return entries

    if isinstance(source, (str, Path)):
        entries = _resolve_single_source(source, split, verify_checksums, explicit_dtype)
        if not entries:
            raise ValueError(f"No shards found for split={split!r} in {source}")
        return entries

    items = list(source)
    if not items:
        raise ValueError("Shard source sequence is empty.")
    entries = []
    for item in items:
        entries.extend(_resolve_single_source(item, split, verify_checksums, explicit_dtype))
    if not entries:
        raise ValueError(f"No shards found for split={split!r} across {len(items)} sources.")
    return entries


class ShardDataset:
    """Zero-copy view over one or more little-endian ``uint16``/``uint32`` ``.bin`` shards.

    Supports single ``manifest.json`` directories, raw ``.bin`` files, comma-separated
    manifest/directory lists, sequences of manifests/directories, or a parent directory
    containing modular ``chunk_*/manifest.json`` subdirectories.
    """

    def __init__(
        self,
        source: str | Path | Sequence[str | Path],
        *,
        split: str = "train",
        seq_len: int = 2048,
        verify_checksums: bool = False,
        use_torch_from_file: bool = False,
        dtype: str | None = None,
    ) -> None:
        if seq_len <= 0:
            raise ValueError(f"seq_len must be positive, got {seq_len}")
        self.split = split
        self.seq_len = int(seq_len)
        self.use_torch_from_file = bool(use_torch_from_file)
        entries = _resolve_shard_entries(
            source,
            split=split,
            verify_checksums=verify_checksums,
            explicit_dtype=dtype,
        )
        self.shard_paths = [p for p, _ in entries]
        self.shard_dtypes = [d for _, d in entries]
        unique_dtypes = set(self.shard_dtypes)
        self.dtype = next(iter(unique_dtypes)) if len(unique_dtypes) == 1 else "mixed"

        self._memmaps: list[np.memmap | Tensor] = []
        self.shard_lengths: list[int] = []
        self.blocks_per_shard: list[int] = []

        for path, shard_dtype in entries:
            _, itemsize, _ = shard_dtype_info(shard_dtype)
            nbytes = path.stat().st_size
            if nbytes % itemsize != 0:
                raise ValueError(
                    f"Shard {path} has byte length {nbytes} not divisible by {itemsize}; "
                    f"expected {shard_dtype}."
                )
            num_tokens = nbytes // itemsize
            if num_tokens <= 0:
                continue
            arr = self._open_shard(path, num_tokens, shard_dtype)
            self._memmaps.append(arr)
            self.shard_lengths.append(num_tokens)
            self.blocks_per_shard.append(max(0, (num_tokens - 1) // self.seq_len))

        offsets = [0]
        for count in self.blocks_per_shard:
            offsets.append(offsets[-1] + count)
        self._block_offsets = np.asarray(offsets, dtype=np.int64)
        self.total_blocks = int(self._block_offsets[-1])
        self.total_tokens = int(sum(self.shard_lengths))
        if self.total_blocks <= 0:
            raise ValueError(
                f"No complete blocks of length seq_len+1={self.seq_len + 1} "
                f"available across {len(self.shard_paths)} shards (total_tokens={self.total_tokens})."
            )

    def _open_shard(self, path: Path, num_tokens: int, dtype: str) -> np.memmap | Tensor:
        np_dtype, _, _ = shard_dtype_info(dtype)
        if self.use_torch_from_file:
            torch_dtype = torch.uint16 if dtype == "uint16" else getattr(torch, "uint32", None)
            if torch_dtype is not None:
                try:
                    return torch.from_file(
                        str(path), shared=False, size=num_tokens, dtype=torch_dtype
                    )
                except Exception:
                    pass
        return np.memmap(path, dtype=np_dtype, mode="r", shape=(num_tokens,))

    def __len__(self) -> int:
        return self.total_blocks

    def read_block_into(self, block_idx: int, dest: np.ndarray) -> None:
        """Copy ``seq_len + 1`` tokens for ``block_idx`` into ``dest`` (int64)."""
        if block_idx < 0 or block_idx >= self.total_blocks:
            raise IndexError(f"block_idx {block_idx} out of range [0, {self.total_blocks})")
        shard_idx = int(np.searchsorted(self._block_offsets, block_idx, side="right") - 1)
        local_idx = block_idx - int(self._block_offsets[shard_idx])
        start = local_idx * self.seq_len
        end = start + self.seq_len + 1
        shard = self._memmaps[shard_idx]
        if isinstance(shard, Tensor):
            dest[:] = shard[start:end].to(torch.int64).numpy()
        else:
            dest[:] = shard[start:end]

    def __getitem__(self, block_idx: int) -> tuple[Tensor, Tensor]:
        buf = np.empty(self.seq_len + 1, dtype=np.int64)
        self.read_block_into(block_idx, buf)
        t = torch.from_numpy(buf)
        return t[:-1], t[1:]

    def close(self) -> None:
        for arr in self._memmaps:
            if isinstance(arr, np.memmap) and arr._mmap is not None:
                arr._mmap.close()
        self._memmaps.clear()


class ShardDataLoader:
    """Deterministic memmap shard dataloader with exact ``state_dict`` resume."""

    def __init__(
        self,
        source: str | Path | Sequence[str | Path],
        *,
        split: str = "train",
        batch_size: int = 8,
        seq_len: int = 2048,
        shuffle: bool = True,
        seed: int = 42,
        drop_last: bool = True,
        infinite: bool = True,
        verify_checksums: bool = False,
        use_torch_from_file: bool = False,
        dtype: str | None = None,
        device: str | torch.device | None = None,
        pin_memory: bool = False,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if world_size <= 0 or not (0 <= rank < world_size):
            raise ValueError(f"Invalid distributed rank/world_size: rank={rank}, world_size={world_size}")

        self.dataset = ShardDataset(
            source,
            split=split,
            seq_len=seq_len,
            verify_checksums=verify_checksums,
            use_torch_from_file=use_torch_from_file,
            dtype=dtype,
        )
        self.split = split
        self.batch_size = int(batch_size)
        self.seq_len = int(seq_len)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.infinite = bool(infinite)
        self.device = None if device is None else torch.device(device)
        self.pin_memory = bool(pin_memory)
        self.rank = int(rank)
        self.world_size = int(world_size)

        self.epoch = 0
        self.block_cursor = 0
        self.step = 0
        self._perm = self._build_epoch_perm(self.epoch)

    def _build_epoch_perm(self, epoch: int) -> np.ndarray:
        total = self.dataset.total_blocks
        if self.shuffle:
            rng = np.random.default_rng(self.seed + epoch * 1_000_003)
            perm = rng.permutation(total).astype(np.int64, copy=False)
        else:
            perm = np.arange(total, dtype=np.int64)
        if self.world_size > 1:
            perm = perm[self.rank :: self.world_size]
        return perm

    @property
    def total_blocks(self) -> int:
        return self.dataset.total_blocks

    def __len__(self) -> int:
        n = len(self._perm)
        if self.drop_last:
            return n // self.batch_size
        return (n + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[tuple[Tensor, Tensor]]:
        return self

    def __next__(self) -> tuple[Tensor, Tensor]:
        return self.next_batch()

    def next_batch(self) -> tuple[Tensor, Tensor]:
        """Return the next ``(input_ids, labels)`` batch of shape ``[B, T]``."""
        while True:
            n = len(self._perm)
            remaining = n - self.block_cursor
            if remaining == 0 or (self.drop_last and remaining < self.batch_size):
                if not self.infinite:
                    raise StopIteration
                self.epoch += 1
                self.block_cursor = 0
                self._perm = self._build_epoch_perm(self.epoch)
                if len(self._perm) == 0 or (self.drop_last and len(self._perm) < self.batch_size):
                    raise ValueError(
                        f"Epoch has {len(self._perm)} blocks, fewer than batch_size={self.batch_size} "
                        f"with drop_last=True."
                    )
                continue

            take = min(self.batch_size, remaining)
            batch_ids = self._perm[self.block_cursor : self.block_cursor + take]
            self.block_cursor += take
            self.step += 1

            buf = np.empty((take, self.seq_len + 1), dtype=np.int64)
            for row, block_idx in enumerate(batch_ids):
                self.dataset.read_block_into(int(block_idx), buf[row])

            tensor = torch.from_numpy(buf)
            input_ids = tensor[:, :-1].contiguous()
            labels = tensor[:, 1:].contiguous()

            if self.pin_memory and self.device is not None and self.device.type == "cuda":
                input_ids = input_ids.pin_memory()
                labels = labels.pin_memory()
            if self.device is not None:
                non_blocking = self.pin_memory and self.device.type == "cuda"
                input_ids = input_ids.to(self.device, non_blocking=non_blocking)
                labels = labels.to(self.device, non_blocking=non_blocking)

            return input_ids, labels

    def state_dict(self) -> dict[str, Any]:
        state = DataLoaderState(
            version=LOADER_STATE_VERSION,
            split=self.split,
            seed=self.seed,
            epoch=self.epoch,
            block_cursor=self.block_cursor,
            step=self.step,
            batch_size=self.batch_size,
            seq_len=self.seq_len,
            shuffle=self.shuffle,
            drop_last=self.drop_last,
            total_blocks=self.dataset.total_blocks,
            rank=self.rank,
            world_size=self.world_size,
        )
        return asdict(state)

    def load_state_dict(self, state: dict[str, Any]) -> None:
        saved_total = int(state.get("total_blocks", self.dataset.total_blocks))
        if saved_total != self.dataset.total_blocks:
            raise ValueError(
                f"Cannot resume dataloader: saved total_blocks={saved_total}, "
                f"current total_blocks={self.dataset.total_blocks}."
            )
        saved_seq_len = int(state.get("seq_len", self.seq_len))
        if saved_seq_len != self.seq_len:
            raise ValueError(
                f"Cannot resume dataloader: saved seq_len={saved_seq_len}, current seq_len={self.seq_len}."
            )
        self.seed = int(state["seed"])
        self.epoch = int(state["epoch"])
        self.block_cursor = int(state["block_cursor"])
        self.step = int(state["step"])
        self.shuffle = bool(state.get("shuffle", self.shuffle))
        self._perm = self._build_epoch_perm(self.epoch)
        if self.block_cursor < 0 or self.block_cursor > len(self._perm):
            raise ValueError(
                f"Invalid block_cursor={self.block_cursor} for permutation length {len(self._perm)}."
            )

    def reset(self) -> None:
        self.epoch = 0
        self.block_cursor = 0
        self.step = 0
        self._perm = self._build_epoch_perm(0)

    def close(self) -> None:
        self.dataset.close()
