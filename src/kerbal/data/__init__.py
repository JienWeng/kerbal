"""Kerbal data pipeline: streaming shard builder and deterministic memmap loader."""

from kerbal.data.dataloader import DataLoaderState, ShardDataLoader, ShardDataset
from kerbal.data.prepare_shards import (
    ANNEAL_DATA_MIX,
    ANNEAL_DATA_SOURCES,
    DATA_PRESETS,
    DEFAULT_DATA_MIX,
    DEFAULT_HF_SOURCES,
    FallbackTokenizer,
    ShardManifest,
    ShardMetadata,
    build_shards,
    build_synthetic_shards,
    hf_source_iterators,
    load_tokenizer,
    parse_mix_spec,
    synthetic_source_iterators,
    verify_shard_manifest,
)

__all__ = [
    "ANNEAL_DATA_MIX",
    "ANNEAL_DATA_SOURCES",
    "DATA_PRESETS",
    "DEFAULT_DATA_MIX",
    "DEFAULT_HF_SOURCES",
    "DataLoaderState",
    "FallbackTokenizer",
    "ShardDataLoader",
    "ShardDataset",
    "ShardManifest",
    "ShardMetadata",
    "build_shards",
    "build_synthetic_shards",
    "hf_source_iterators",
    "load_tokenizer",
    "parse_mix_spec",
    "synthetic_source_iterators",
    "verify_shard_manifest",
]
