"""Standalone CPU tests for shard pipeline, dataloader resume, BudgetGuard, and SFT masking."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import nn

from kerbal.data.dataloader import ShardDataLoader
from kerbal.data.prepare_shards import (
    DEFAULT_DATA_MIX,
    DEFAULT_HF_SOURCES,
    FallbackTokenizer,
    build_synthetic_shards,
    verify_shard_manifest,
)
from kerbal.train.budget_guard import BudgetConfig, BudgetGuard
from kerbal.train.sft import (
    IGNORE_INDEX,
    SFTConfig,
    SFTDataset,
    SFTTrainer,
    collate_sft_batch,
    format_chat_and_mask,
)


def test_default_hf_sources_and_mix() -> None:
    assert DEFAULT_DATA_MIX == {
        "starcoder2": 0.50,
        "fineweb_edu": 0.35,
        "finemath": 0.15,
    }
    assert DEFAULT_HF_SOURCES["starcoder2"] == {
        "path": "OpenCoder-LLM/opc-fineweb-code-corpus",
        "name": None,
        "split": "train",
        "text_field": "text",
    }
    assert DEFAULT_HF_SOURCES["fineweb_edu"] == {
        "path": "HuggingFaceFW/fineweb-edu",
        "name": "sample-10BT",
        "split": "train",
        "text_field": "text",
    }
    assert DEFAULT_HF_SOURCES["finemath"] == {
        "path": "HuggingFaceTB/finemath",
        "name": "finemath-4plus",
        "split": "train",
        "text_field": "text",
    }


def test_synthetic_shard_packing_and_manifest_verification(tmp_path: Path) -> None:
    shard_dir = tmp_path / "shards"
    manifest = build_synthetic_shards(
        shard_dir,
        max_tokens=10000,
        shard_size=2500,
        val_ratio=0.15,
        mix="starcoder2=0.50,fineweb_edu=0.35,finemath=0.15",
        seed=7,
    )

    assert manifest.dtype == "uint16"
    assert manifest.total_tokens == 10000
    assert manifest.train_tokens + manifest.val_tokens == manifest.total_tokens
    assert manifest.val_tokens > 0
    assert manifest.train_tokens > 0
    assert abs(manifest.actual_mix["starcoder2"] - 0.50) < 0.12
    assert abs(manifest.actual_mix["fineweb_edu"] - 0.35) < 0.12
    assert abs(manifest.actual_mix["finemath"] - 0.15) < 0.12

    for meta in manifest.shards:
        fp = shard_dir / meta.filename
        assert fp.is_file()
        assert fp.stat().st_size == meta.num_tokens * 2
        assert len(meta.sha256) == 64

    verified = verify_shard_manifest(shard_dir / "manifest.json")
    assert verified.total_tokens == 10000

    # Tamper with 1 byte of the first shard and confirm verification rejects it.
    first_shard = shard_dir / manifest.shards[0].filename
    raw = bytearray(first_shard.read_bytes())
    raw[0] ^= 0x01
    first_shard.write_bytes(raw)
    with pytest.raises(ValueError, match="SHA-256"):
        verify_shard_manifest(shard_dir / "manifest.json")


def test_shard_dataloader_deterministic_and_mid_epoch_resume(tmp_path: Path) -> None:
    shard_dir = tmp_path / "shards"
    build_synthetic_shards(shard_dir, max_tokens=2048, shard_size=512, val_ratio=0.2, seed=11)

    loader_a = ShardDataLoader(shard_dir, split="train", batch_size=4, seq_len=32, shuffle=True, seed=99)
    loader_dup = ShardDataLoader(shard_dir, split="train", batch_size=4, seq_len=32, shuffle=True, seed=99)

    x0, y0 = next(loader_a)
    x0_dup, y0_dup = next(loader_dup)
    assert x0.shape == (4, 32)
    assert y0.shape == (4, 32)
    assert torch.equal(x0[:, 1:], y0[:, :-1])
    assert torch.equal(x0, x0_dup)
    assert torch.equal(y0, y0_dup)

    # Advance 2 more steps, snapshot mid-epoch, then continue 15 steps across epoch boundary.
    next(loader_a)
    next(loader_a)
    snap = loader_a.state_dict()
    expected_batches = [next(loader_a) for _ in range(15)]

    loader_b = ShardDataLoader(shard_dir, split="train", batch_size=4, seq_len=32, shuffle=True, seed=1234)
    loader_b.load_state_dict(snap)
    resumed_batches = [next(loader_b) for _ in range(15)]

    assert loader_a.epoch >= 1  # confirmed epoch wrap occurred
    for (ex, ey), (rx, ry) in zip(expected_batches, resumed_batches):
        assert torch.equal(ex, rx)
        assert torch.equal(ey, ry)

    loader_a.close()
    loader_dup.close()
    loader_b.close()


def test_budget_guard_max_steps_max_minutes_and_max_cu(tmp_path: Path) -> None:
    saved_reasons: list[str] = []
    drive_dir = tmp_path / "drive_sync"
    ckpt_file = tmp_path / "ckpt.pt"
    ckpt_file.write_bytes(b"checkpoint-bytes")

    def _on_save(reason: str) -> Path:
        saved_reasons.append(reason)
        return ckpt_file

    # 1. max_steps + atomic Drive sync
    guard = BudgetGuard(
        BudgetConfig(max_steps=5, drive_sync_dir=str(drive_dir)),
        on_save_checkpoint=_on_save,
    )
    guard.start()
    assert not guard.check(4).should_stop
    stop = guard.check(5)
    assert stop.should_stop and stop.reason == "max_steps=5"
    guard.trigger_graceful_stop(stop.reason or "")
    guard.trigger_graceful_stop(stop.reason or "")  # idempotent
    assert saved_reasons == ["max_steps=5"]
    assert (drive_dir / "ckpt.pt").read_bytes() == b"checkpoint-bytes"

    # 2. max_minutes with fake clock (no sleep)
    now = [100.0]
    min_guard = BudgetGuard(BudgetConfig(max_minutes=2.0), clock=lambda: now[0])
    min_guard.start()
    now[0] = 219.0
    assert not min_guard.check(0).should_stop
    now[0] = 220.0
    assert min_guard.check(0).should_stop
    assert min_guard.check(0).reason == "max_minutes=2.0"

    # 3. max_cu + colab_unassign_on_exit runs even on exception
    now[0] = 0.0
    unassigned = []
    with pytest.raises(RuntimeError, match="boom"), BudgetGuard(
        BudgetConfig(max_cu=1.0, cu_per_hour=2.0, colab_unassign_on_exit=True),
        clock=lambda: now[0],
        on_unassign=lambda: unassigned.append(True) or True,
    ) as cu_guard:
        now[0] = 1799.0
        assert not cu_guard.check(1).should_stop
        now[0] = 1800.0
        cu_stop = cu_guard.check(1)
        assert cu_stop.should_stop and cu_stop.reason == "max_cu=1.0"
        raise RuntimeError("boom")
    assert unassigned == [True]


def test_sft_assistant_only_loss_masking(tmp_path: Path) -> None:
    tok = FallbackTokenizer(vocab_size=32000)
    messages = [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Add two numbers."},
        {"role": "assistant", "content": "2 + 2 = 4"},
        {"role": "user", "content": "Multiply them."},
        {"role": "assistant", "content": "2 * 2 = 4"},
    ]

    input_ids, labels = format_chat_and_mask(messages, tok, max_seq_len=256)
    assert len(input_ids) == len(labels)

    # Reconstruct the exact expected unshifted assistant-only mask.
    expected_tokens = [tok.bos_id]
    expected_mask = [False]
    for msg in messages:
        prefix = f"<|{msg['role']}|>\n"
        p_ids = tok.encode(prefix)
        c_ids = tok.encode(msg["content"])
        e_ids = tok.encode("<|eos|>\n")
        expected_tokens.extend(p_ids + c_ids + e_ids)
        if msg["role"] == "assistant":
            expected_mask.extend([False] * len(p_ids) + [True] * (len(c_ids) + len(e_ids)))
        else:
            expected_mask.extend([False] * (len(p_ids) + len(c_ids) + len(e_ids)))

    assert input_ids == expected_tokens[:-1]
    for idx, (tok_id, is_asst) in enumerate(zip(expected_tokens[1:], expected_mask[1:])):
        if is_asst:
            assert labels[idx] == tok_id
        else:
            assert labels[idx] == IGNORE_INDEX

    # Confirm user/system/assistant header tokens are strictly masked and assistant reply tokens are active.
    assert any(v != IGNORE_INDEX for v in labels)
    assert any(v == IGNORE_INDEX for v in labels)
    # Bos token position (index 0) predicts '<|system|>' which must be masked.
    assert labels[0] == IGNORE_INDEX

    # Collate pads input_ids with pad_id and labels with -100.
    short_item = (input_ids[:8], labels[:8])
    batch_x, batch_y = collate_sft_batch([(input_ids, labels), short_item], pad_id=tok.pad_id)
    assert batch_x.shape == batch_y.shape == (2, len(input_ids))
    assert (batch_x[1, 8:] == tok.pad_id).all()
    assert (batch_y[1, 8:] == IGNORE_INDEX).all()

    # Smoke-test 2 steps of SFTTrainer.
    class TinyLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(tok.vocab_size, 16)
            self.proj = nn.Linear(16, 16, bias=False)
            self.head = nn.Linear(16, tok.vocab_size, bias=False)

        def forward(self, ids: torch.Tensor, labels: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
            return {"logits": self.head(torch.relu(self.proj(self.emb(ids))))}

    ds = SFTDataset([messages], tok, max_seq_len=128)
    trainer = SFTTrainer(
        TinyLM(),
        ds,
        SFTConfig(output_dir=str(tmp_path / "sft"), total_steps=2, warmup_steps=1, decay_steps=1, batch_size=1, device="cpu", mixed_precision="fp32"),
        pad_id=tok.pad_id,
    )
    summary = trainer.train()
    assert summary["steps_completed"] == 2
