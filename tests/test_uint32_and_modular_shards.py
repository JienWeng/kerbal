"""Unit tests for uint32 shards, modular chunking, presets, and HF tokenizer support."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from kerbal.data.dataloader import ShardDataLoader, ShardDataset
from kerbal.data.prepare_shards import (
    DATA_PRESETS,
    MINI_ANNEAL_DATA_MIX,
    MINI_ANNEAL_DATA_SOURCES,
    MINI_DIVERSE_DATA_MIX,
    MINI_DIVERSE_DATA_SOURCES,
    FallbackTokenizer,
    HFTokenizerAdapter,
    ShardManifest,
    build_arg_parser,
    build_synthetic_shards,
    default_shard_size,
    load_tokenizer,
    resolve_shard_dtype,
    synthetic_source_iterators,
    verify_shard_manifest,
)
from kerbal.data.prepare_shards import main as prepare_main


def test_uint32_synthetic_pack_verify_and_load_qwen3_vocab(tmp_path: Path) -> None:
    shard_dir = tmp_path / "qwen3_shards"
    tok = FallbackTokenizer(vocab_size=151936, eos_id=151643)

    manifest = build_synthetic_shards(
        shard_dir,
        max_tokens=8192,
        shard_size=2048,
        val_ratio=0.15,
        tokenizer=tok,
        seed=13,
    )

    assert manifest.dtype == "uint32"
    assert manifest.vocab_size == 151936
    assert manifest.eos_id == 151643
    assert manifest.total_tokens == 8192
    assert manifest.train_tokens + manifest.val_tokens == 8192

    # Check raw JSON fields and 4-byte-per-token shard file sizes.
    raw_manifest = json.loads((shard_dir / "manifest.json").read_text())
    assert raw_manifest["dtype"] == "uint32"
    assert raw_manifest["vocab_size"] == 151936
    assert raw_manifest["eos_id"] == 151643

    all_tokens: list[np.ndarray] = []
    for meta in manifest.shards:
        fp = shard_dir / meta.filename
        assert fp.is_file()
        assert fp.stat().st_size == meta.num_tokens * 4
        assert meta.nbytes == meta.num_tokens * 4
        all_tokens.append(np.fromfile(fp, dtype="<u4"))

    flat = np.concatenate(all_tokens)
    assert int(flat.max()) > 65535
    assert 151643 in flat  # dynamic eos_id preserved in shard stream

    verified = verify_shard_manifest(shard_dir)
    assert verified.dtype == "uint32"
    assert verified.eos_id == 151643

    # Verify ShardDataset + ShardDataLoader read uint32 values cleanly without truncation.
    for use_torch_from_file in (False, True):
        ds = ShardDataset(
            shard_dir,
            split="train",
            seq_len=64,
            verify_checksums=True,
            use_torch_from_file=use_torch_from_file,
        )
        assert ds.dtype == "uint32"
        x, y = ds[0]
        assert x.dtype == torch.int64
        assert y.dtype == torch.int64
        assert torch.equal(x[1:], y[:-1])
        assert int(x.max().item()) > 65535 or int(y.max().item()) > 65535
        ds.close()

    loader = ShardDataLoader(shard_dir, split="train", batch_size=4, seq_len=64, seed=7)
    bx, by = next(loader)
    assert bx.shape == (4, 64)
    assert by.shape == (4, 64)
    assert torch.equal(bx[:, 1:], by[:, :-1])
    assert int(bx.max().item()) > 65535
    loader.close()

    # Reject explicit uint16 when vocab_size > 65536.
    with pytest.raises(ValueError, match="exceeds uint16 capacity"):
        resolve_shard_dtype(151936, "uint16")

    # Explicit uint32 works even for small vocab_size.
    small_u32_dir = tmp_path / "small_u32"
    small_manifest = build_synthetic_shards(
        small_u32_dir, max_tokens=1024, shard_size=512, dtype="uint32", seed=3
    )
    assert small_manifest.dtype == "uint32"
    assert verify_shard_manifest(small_u32_dir).dtype == "uint32"


def test_uint16_backward_compatibility_and_legacy_manifest(tmp_path: Path) -> None:
    shard_dir = tmp_path / "legacy_u16"
    manifest = build_synthetic_shards(
        shard_dir, max_tokens=2048, shard_size=1024, val_ratio=0.1, seed=5
    )
    assert manifest.dtype == "uint16"
    for meta in manifest.shards:
        assert (shard_dir / meta.filename).stat().st_size == meta.num_tokens * 2

    # Strip `dtype` and `chunk_index` to simulate a legacy manifest.json.
    manifest_path = shard_dir / "manifest.json"
    raw = json.loads(manifest_path.read_text())
    raw.pop("dtype", None)
    raw.pop("chunk_index", None)
    manifest_path.write_text(json.dumps(raw, indent=2))

    loaded = ShardManifest.load(manifest_path)
    assert loaded.dtype == "uint16"
    assert loaded.chunk_index == 0

    verified = verify_shard_manifest(manifest_path)
    assert verified.dtype == "uint16"

    ds = ShardDataset(shard_dir, split="train", seq_len=32, verify_checksums=True)
    assert ds.dtype == "uint16"
    x, y = ds[0]
    assert x.shape == (32,)
    assert torch.equal(x[1:], y[:-1])
    ds.close()

    # Raw .bin shard without manifest defaults to uint16.
    first_train_bin = shard_dir / manifest.shards_for_split("train")[0].filename
    raw_ds = ShardDataset(first_train_bin, split="train", seq_len=32)
    assert raw_ds.dtype == "uint16"
    raw_ds.close()


def test_multi_manifest_chaining_and_exact_state_dict_resume(tmp_path: Path) -> None:
    parent_dir = tmp_path / "modular_pack"
    tok = FallbackTokenizer(vocab_size=151936, eos_id=151643)

    chunk_dirs = [parent_dir / f"chunk_{i:02d}" for i in range(1, 4)]
    expected_train_tokens = 0
    for idx, cdir in enumerate(chunk_dirs):
        m = build_synthetic_shards(
            cdir,
            max_tokens=2048,
            shard_size=1024,
            val_ratio=0.15,
            tokenizer=tok,
            seed=42,
            chunk_index=idx,
        )
        assert m.dtype == "uint32"
        assert m.chunk_index == idx
        expected_train_tokens += m.train_tokens

    manifest_paths = [cdir / "manifest.json" for cdir in chunk_dirs]
    comma_spec = ",".join(str(p) for p in manifest_paths)

    # All three chaining forms must resolve to the exact same shards and token counts.
    ds_parent = ShardDataset(parent_dir, split="train", seq_len=32, verify_checksums=True)
    ds_list = ShardDataset(manifest_paths, split="train", seq_len=32, verify_checksums=True)
    ds_comma = ShardDataset(comma_spec, split="train", seq_len=32, verify_checksums=True)

    assert ds_parent.dtype == "uint32"
    assert ds_parent.total_tokens == expected_train_tokens
    assert ds_parent.shard_paths == ds_list.shard_paths == ds_comma.shard_paths
    assert ds_parent.total_blocks == ds_list.total_blocks == ds_comma.total_blocks
    assert len(ds_parent.shard_paths) >= 3
    ds_parent.close()
    ds_list.close()
    ds_comma.close()

    # Exact step-level state_dict resume across epoch wrap on chained manifests.
    loader_a = ShardDataLoader(
        parent_dir, split="train", batch_size=4, seq_len=32, shuffle=True, seed=123
    )
    loader_comma = ShardDataLoader(
        comma_spec, split="train", batch_size=4, seq_len=32, shuffle=True, seed=123
    )

    ax0, ay0 = next(loader_a)
    cx0, cy0 = next(loader_comma)
    assert torch.equal(ax0, cx0)
    assert torch.equal(ay0, cy0)

    # Advance a few steps, snapshot mid-epoch, then verify 40 steps (wrapping epochs).
    for _ in range(5):
        next(loader_a)
    snap = loader_a.state_dict()
    expected_batches = [next(loader_a) for _ in range(40)]
    assert loader_a.epoch >= 1

    loader_resumed = ShardDataLoader(
        manifest_paths, split="train", batch_size=4, seq_len=32, shuffle=True, seed=999
    )
    loader_resumed.load_state_dict(snap)
    resumed_batches = [next(loader_resumed) for _ in range(40)]

    for (ex, ey), (rx, ry) in zip(expected_batches, resumed_batches):
        assert torch.equal(ex, rx)
        assert torch.equal(ey, ry)

    loader_a.close()
    loader_comma.close()
    loader_resumed.close()


def test_mini_diverse_and_mini_anneal_presets_and_default_shard_size(tmp_path: Path) -> None:
    # 6-source mini_diverse preset validation.
    assert DATA_PRESETS["mini_diverse"] == (MINI_DIVERSE_DATA_MIX, MINI_DIVERSE_DATA_SOURCES)
    assert len(MINI_DIVERSE_DATA_MIX) == 6
    assert sum(MINI_DIVERSE_DATA_MIX.values()) == pytest.approx(1.0)
    assert MINI_DIVERSE_DATA_MIX == {
        "opc_code": 0.30,
        "fineweb_edu": 0.25,
        "dclm": 0.15,
        "cosmopedia_v2": 0.15,
        "finemath": 0.10,
        "wikipedia": 0.05,
    }
    assert MINI_DIVERSE_DATA_SOURCES["opc_code"] == {
        "path": "OpenCoder-LLM/opc-fineweb-code-corpus",
        "name": None,
        "split": "train",
        "text_field": "text",
    }
    assert MINI_DIVERSE_DATA_SOURCES["fineweb_edu"] == {
        "path": "HuggingFaceFW/fineweb-edu",
        "name": "sample-100BT",
        "split": "train",
        "text_field": "text",
    }
    assert MINI_DIVERSE_DATA_SOURCES["dclm"] == {
        "path": "mlfoundations/dclm-baseline-1.0",
        "name": None,
        "split": "train",
        "text_field": "text",
    }
    assert MINI_DIVERSE_DATA_SOURCES["cosmopedia_v2"] == {
        "path": "HuggingFaceTB/smollm-corpus",
        "name": "cosmopedia-v2",
        "split": "train",
        "text_field": "text",
    }
    assert MINI_DIVERSE_DATA_SOURCES["finemath"] == {
        "path": "HuggingFaceTB/finemath",
        "name": "finemath-4plus",
        "split": "train",
        "text_field": "text",
    }
    assert MINI_DIVERSE_DATA_SOURCES["wikipedia"] == {
        "path": "wikimedia/wikipedia",
        "name": "20231101.en",
        "split": "train",
        "text_field": "text",
    }

    # 4-source mini_anneal preset validation.
    assert DATA_PRESETS["mini_anneal"] == (MINI_ANNEAL_DATA_MIX, MINI_ANNEAL_DATA_SOURCES)
    assert len(MINI_ANNEAL_DATA_MIX) == 4
    assert sum(MINI_ANNEAL_DATA_MIX.values()) == pytest.approx(1.0)
    assert MINI_ANNEAL_DATA_MIX == {
        "cosmopedia_v2": 0.40,
        "opc_code": 0.25,
        "finemath": 0.20,
        "wikipedia": 0.15,
    }
    assert MINI_ANNEAL_DATA_SOURCES["cosmopedia_v2"]["path"] == "HuggingFaceTB/smollm-corpus"
    assert MINI_ANNEAL_DATA_SOURCES["opc_code"]["path"] == "OpenCoder-LLM/opc-fineweb-code-corpus"
    assert MINI_ANNEAL_DATA_SOURCES["finemath"]["path"] == "HuggingFaceTB/finemath"
    assert MINI_ANNEAL_DATA_SOURCES["wikipedia"] == {
        "path": "wikimedia/wikipedia",
        "name": "20231101.en",
        "split": "train",
        "text_field": "text",
    }

    # Default shard size: 50M under 1B, 100M for >= 1B packs (e.g. 20B -> 200 shards).
    assert default_shard_size(500_000_000) == 50_000_000
    assert default_shard_size(1_000_000_000) == 100_000_000
    assert default_shard_size(20_000_000_000) == 100_000_000
    assert default_shard_size(20_000_000_000, 25_000_000) == 25_000_000

    # CLI accepts both --shard-size and --tokens-per-shard.
    parser = build_arg_parser()
    parsed = parser.parse_args(
        ["--output-dir", str(tmp_path), "--tokens-per-shard", "12345", "--chunk-index", "2"]
    )
    assert parsed.shard_size == 12345
    assert parsed.chunk_index == 2

    # End-to-end synthetic CLI runs for both new presets.
    diverse_dir = tmp_path / "mini_diverse"
    rc = prepare_main(
        [
            "--output-dir",
            str(diverse_dir),
            "--preset",
            "mini_diverse",
            "--synthetic",
            "--max-tokens",
            "8000",
            "--tokens-per-shard",
            "4000",
            "--val-ratio",
            "0.1",
            "--seed",
            "17",
        ]
    )
    assert rc == 0
    m_div = verify_shard_manifest(diverse_dir)
    assert set(m_div.target_mix.keys()) == set(MINI_DIVERSE_DATA_MIX.keys())
    for k, w in MINI_DIVERSE_DATA_MIX.items():
        assert abs(m_div.actual_mix[k] - w) < 0.05

    anneal_dir = tmp_path / "mini_anneal"
    rc = prepare_main(
        [
            "--output-dir",
            str(anneal_dir),
            "--preset",
            "mini_anneal",
            "--synthetic",
            "--max-tokens",
            "8000",
            "--tokens-per-shard",
            "4000",
            "--val-ratio",
            "0.1",
            "--seed",
            "17",
        ]
    )
    assert rc == 0
    m_ann = verify_shard_manifest(anneal_dir)
    assert set(m_ann.target_mix.keys()) == set(MINI_ANNEAL_DATA_MIX.keys())
    for k, w in MINI_ANNEAL_DATA_MIX.items():
        assert abs(m_ann.actual_mix[k] - w) < 0.05


def test_chunk_index_determinism_and_non_overlap(tmp_path: Path) -> None:
    # Documents across chunk_index=0, 1, 2 must be strictly disjoint.
    mix = {"opc_code": 0.5, "fineweb_edu": 0.5}
    docs_c0 = list(synthetic_source_iterators(mix, seed=42, num_docs_per_source=20, chunk_index=0)["opc_code"])
    docs_c0_dup = list(synthetic_source_iterators(mix, seed=42, num_docs_per_source=20, chunk_index=0)["opc_code"])
    docs_c1 = list(synthetic_source_iterators(mix, seed=42, num_docs_per_source=20, chunk_index=1)["opc_code"])
    docs_c2 = list(synthetic_source_iterators(mix, seed=42, num_docs_per_source=20, chunk_index=2)["opc_code"])

    assert docs_c0 == docs_c0_dup
    assert set(docs_c0).isdisjoint(set(docs_c1))
    assert set(docs_c1).isdisjoint(set(docs_c2))
    assert set(docs_c0).isdisjoint(set(docs_c2))

    # Packed shards reproduce identically for same chunk_index and differ across chunk_index.
    d0a = tmp_path / "c0a"
    d0b = tmp_path / "c0b"
    d1 = tmp_path / "c1"
    m0a = build_synthetic_shards(d0a, max_tokens=2048, shard_size=1024, seed=42, chunk_index=0)
    m0b = build_synthetic_shards(d0b, max_tokens=2048, shard_size=1024, seed=42, chunk_index=0)
    m1 = build_synthetic_shards(d1, max_tokens=2048, shard_size=1024, seed=42, chunk_index=1)

    assert [s.sha256 for s in m0a.shards] == [s.sha256 for s in m0b.shards]
    assert [s.sha256 for s in m0a.shards] != [s.sha256 for s in m1.shards]

    with pytest.raises(ValueError, match="chunk_index must be >= 0"):
        build_synthetic_shards(tmp_path / "bad", max_tokens=512, shard_size=256, chunk_index=-1)


def test_hf_pretrained_tokenizer_dynamic_eos_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FakeQwen3Tokenizer:
        vocab_size = 151936
        eos_token_id = 151643
        bos_token_id = None
        pad_token_id = 151643
        unk_token_id = None
        unk_token = None

        def __len__(self) -> int:
            return 151669

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            assert add_special_tokens is False
            return [70000 + (ord(ch) % 50000) for ch in text[:16]]

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return ",".join(str(i) for i in ids)

        def convert_tokens_to_ids(self, token: str) -> int | None:
            if token == "<|endoftext|>":
                return 151643
            return None

    loaded_names: list[str] = []

    class FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(name_or_path: str) -> FakeQwen3Tokenizer:
            loaded_names.append(name_or_path)
            return FakeQwen3Tokenizer()

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoTokenizer = FakeAutoTokenizer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    tok = load_tokenizer("Qwen/Qwen3-4B-Base")
    assert isinstance(tok, HFTokenizerAdapter)
    assert loaded_names == ["Qwen/Qwen3-4B-Base"]
    assert tok.vocab_size == 151936
    assert tok.eos_id == 151643
    assert tok.token_to_id("<|endoftext|>") == 151643
    encoded = tok.encode("hello")
    assert len(encoded) == 5
    assert all(t >= 70000 for t in encoded)

    # End-to-end CLI pack with mocked HF tokenizer auto-selects uint32 and records dynamic eos_id.
    out_dir = tmp_path / "qwen3_cli_pack"
    rc = prepare_main(
        [
            "--output-dir",
            str(out_dir),
            "--preset",
            "mini_diverse",
            "--tokenizer",
            "Qwen/Qwen3-4B-Base",
            "--synthetic",
            "--max-tokens",
            "2048",
            "--tokens-per-shard",
            "1024",
            "--val-ratio",
            "0.1",
            "--chunk-index",
            "1",
        ]
    )
    assert rc == 0
    manifest = verify_shard_manifest(out_dir)
    assert manifest.dtype == "uint32"
    assert manifest.vocab_size == 151936
    assert manifest.eos_id == 151643
    assert manifest.chunk_index == 1

    first_shard = np.fromfile(out_dir / manifest.shards[0].filename, dtype="<u4")
    assert 151643 in first_shard

    # Local fallback tokenizer JSON still loads cleanly without invoking AutoTokenizer.
    local_tok_path = tmp_path / "fallback_tok.json"
    FallbackTokenizer(vocab_size=32000, eos_id=2).save(local_tok_path)
    loaded_before = len(loaded_names)
    local_tok = load_tokenizer(local_tok_path)
    assert isinstance(local_tok, FallbackTokenizer)
    assert local_tok.vocab_size == 32000
    assert local_tok.eos_id == 2
    assert len(loaded_names) == loaded_before
