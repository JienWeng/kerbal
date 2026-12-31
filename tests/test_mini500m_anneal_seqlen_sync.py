"""Unit tests for mini_500m Qwen3 KL config, anneal_seq_len transition, and async cloud_sync_cmd."""

from __future__ import annotations

import json
import shlex
import sys
import time
from pathlib import Path

import pytest

from kerbal.config import ModelConfig, load_config
from kerbal.data.dataloader import ShardDataLoader
from kerbal.data.prepare_shards import ANNEAL_DATA_MIX, build_synthetic_shards
from kerbal.model.modeling_kerbal import KerbalForCausalLM
from kerbal.train.trainer import KerbalTrainer, PretrainConfig, build_arg_parser

REPO_ROOT = Path(__file__).resolve().parents[1]


def _tiny_model_config(*, vocab_size: int = 32000, max_seq_len: int = 128) -> ModelConfig:
    return ModelConfig(
        name="tiny-pr12-test",
        vocab_size=vocab_size,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        deltanet_ratio=1,
        deltanet_chunk_size=16,
        ffn_hidden=128,
        max_seq_len=max_seq_len,
        use_bitlinear=True,
        bitlinear_group_size=16,
    )


def test_mini500m_yaml_qwen3_kl_defaults_and_cli_flags() -> None:
    m_cfg, t_cfg, _i_cfg = load_config(REPO_ROOT / "configs" / "mini_500m.yaml")

    assert m_cfg.name == "mini-500m"
    assert m_cfg.vocab_size == 151936
    assert m_cfg.eos_token_id == 151643
    assert m_cfg.bitlinear_group_size == 256

    assert t_cfg.seq_len == 2048
    assert t_cfg.anneal_seq_len == 4096
    assert t_cfg.micro_batch_size == 8
    assert t_cfg.grad_accum_steps == 16
    assert t_cfg.seq_len * t_cfg.micro_batch_size * t_cfg.grad_accum_steps == 262_144

    assert t_cfg.teacher_model == "Qwen/Qwen3-4B-Base"
    assert t_cfg.distill_alpha == pytest.approx(0.5)
    assert t_cfg.distill_temp == pytest.approx(2.0)
    assert t_cfg.distill_topk == 64
    assert t_cfg.lm_head_chunk_size == 1024
    assert t_cfg.compile_model is True
    assert t_cfg.compile_teacher is True
    assert t_cfg.grad_checkpointing is False
    assert t_cfg.muon_lr == pytest.approx(0.035)
    assert t_cfg.adamw_lr == pytest.approx(4e-4)
    assert t_cfg.weight_decay == pytest.approx(0.01)
    assert t_cfg.muon_momentum == pytest.approx(0.95)

    assert t_cfg.data_mix == {
        "opc_code": pytest.approx(0.30),
        "fineweb_edu": pytest.approx(0.25),
        "dclm": pytest.approx(0.15),
        "cosmopedia_v2": pytest.approx(0.15),
        "finemath": pytest.approx(0.10),
        "wikipedia": pytest.approx(0.05),
    }
    assert sum(t_cfg.data_mix.values()) == pytest.approx(1.0)

    # Backward compatibility for nano_150m & base_1_5b
    for preset in ("nano_150m.yaml", "base_1_5b.yaml"):
        pm, _pt, _pi = load_config(REPO_ROOT / "configs" / preset)
        assert pm.vocab_size == 32768
        assert pm.eos_token_id is None

    # PretrainConfig propagates new fields
    pre_cfg = PretrainConfig.from_train_config(t_cfg)
    assert pre_cfg.seq_len == 2048
    assert pre_cfg.anneal_seq_len == 4096
    assert pre_cfg.batch_size == 8
    assert pre_cfg.grad_accum_steps == 16
    assert pre_cfg.teacher_model == "Qwen/Qwen3-4B-Base"
    assert pre_cfg.distill_topk == 64
    assert pre_cfg.lm_head_chunk_size == 1024
    assert pre_cfg.compile_model is True
    assert pre_cfg.compile_teacher is True
    assert pre_cfg.grad_checkpointing is False
    assert pre_cfg.muon_lr == pytest.approx(0.035)
    assert pre_cfg.adamw_lr == pytest.approx(4e-4)
    assert pre_cfg.cloud_sync_cmd is None

    # CLI flags parse cleanly
    args = build_arg_parser().parse_args(
        [
            "--data-dir",
            "/tmp/data",
            "--anneal-seq-len",
            "4096",
            "--lm-head-chunk-size",
            "512",
            "--compile-teacher",
            "--cloud-sync-cmd",
            "hf upload repo {ckpt_path} ckpts/{tag}.pt --commit-message step-{step}",
        ]
    )
    assert args.anneal_seq_len == 4096
    assert args.lm_head_chunk_size == 512
    assert args.compile_teacher is True
    assert args.cloud_sync_cmd == (
        "hf upload repo {ckpt_path} ckpts/{tag}.pt --commit-message step-{step}"
    )


def test_anneal_seq_len_transition_preserves_tokens_per_step(tmp_path: Path) -> None:
    main_dir = tmp_path / "main_shards"
    anneal_dir = tmp_path / "anneal_shards"
    build_synthetic_shards(main_dir, max_tokens=8192, shard_size=4096, val_ratio=0.1, seed=11)
    build_synthetic_shards(
        anneal_dir,
        max_tokens=8192,
        shard_size=4096,
        val_ratio=0.1,
        mix=ANNEAL_DATA_MIX,
        seed=23,
    )

    cfg = _tiny_model_config(vocab_size=32000, max_seq_len=128)
    model = KerbalForCausalLM(cfg)
    train_loader = ShardDataLoader(main_dir, split="train", batch_size=4, seq_len=32, seed=11)

    pre_cfg = PretrainConfig(
        output_dir=str(tmp_path / "run"),
        total_steps=6,
        max_steps=6,
        warmup_steps=1,
        decay_steps=3,
        batch_size=4,
        seq_len=32,
        grad_accum_steps=2,
        anneal_manifest=str(anneal_dir / "manifest.json"),
        anneal_start_step=3,
        anneal_seq_len=64,
        log_interval=1,
        eval_interval=100,
        save_interval=100,
        device="cpu",
        mixed_precision="fp32",
    )
    trainer = KerbalTrainer(model=model, train_loader=train_loader, config=pre_cfg)

    assert trainer.anneal_loader is not None
    assert trainer.anneal_loader.seq_len == 64
    assert trainer.anneal_loader.batch_size == 2  # halved from 4 -> 2
    assert trainer.anneal_grad_accum_steps == 2  # 2 * 64 * 2 == 256 == 4 * 32 * 2

    summary = trainer.train()
    assert summary["steps_completed"] == 6
    assert summary["tokens_seen"] == 6 * 256

    records = [
        json.loads(line)
        for line in (tmp_path / "run" / "metrics.jsonl").read_text().splitlines()
        if line.strip()
    ]
    train_recs = [r for r in records if r["type"] == "train"]
    assert len(train_recs) == 6
    # Steps 1..3: seq_len=32, micro_batch_size=4, grad_accum_steps=2, step_tokens=256
    for rec in train_recs[:3]:
        assert rec["anneal_active"] is False
        assert rec["seq_len"] == 32
        assert rec["micro_batch_size"] == 4
        assert rec["grad_accum_steps"] == 2
        assert rec["step_tokens"] == 256
    # Steps 4..6: seq_len=64, micro_batch_size=2, grad_accum_steps=2, step_tokens=256
    for rec in train_recs[3:]:
        assert rec["anneal_active"] is True
        assert rec["seq_len"] == 64
        assert rec["micro_batch_size"] == 2
        assert rec["grad_accum_steps"] == 2
        assert rec["step_tokens"] == 256


def test_anneal_seq_len_batch_size_smaller_than_scale(tmp_path: Path) -> None:
    main_dir = tmp_path / "main_shards"
    anneal_dir = tmp_path / "anneal_shards"
    build_synthetic_shards(main_dir, max_tokens=4096, shard_size=2048, val_ratio=0.1, seed=5)
    build_synthetic_shards(
        anneal_dir,
        max_tokens=4096,
        shard_size=2048,
        val_ratio=0.1,
        mix=ANNEAL_DATA_MIX,
        seed=7,
    )

    cfg = _tiny_model_config(vocab_size=32000, max_seq_len=128)
    model = KerbalForCausalLM(cfg)
    train_loader = ShardDataLoader(main_dir, split="train", batch_size=1, seq_len=32, seed=5)

    pre_cfg = PretrainConfig(
        output_dir=str(tmp_path / "run_bs1"),
        total_steps=4,
        max_steps=4,
        warmup_steps=1,
        decay_steps=2,
        batch_size=1,
        seq_len=32,
        grad_accum_steps=4,  # 1 * 32 * 4 = 128 tok/step
        anneal_manifest=str(anneal_dir / "manifest.json"),
        anneal_start_step=2,
        anneal_seq_len=64,
        log_interval=1,
        eval_interval=100,
        save_interval=100,
        device="cpu",
        mixed_precision="fp32",
    )
    trainer = KerbalTrainer(model=model, train_loader=train_loader, config=pre_cfg)
    assert trainer.anneal_loader is not None
    assert trainer.anneal_loader.seq_len == 64
    assert trainer.anneal_loader.batch_size == 1
    assert trainer.anneal_grad_accum_steps == 2  # 1 * 64 * 2 = 128 tok/step

    summary = trainer.train()
    assert summary["steps_completed"] == 4
    assert summary["tokens_seen"] == 4 * 128


def test_clean_resume_when_seq_len_and_batch_size_change(tmp_path: Path) -> None:
    main_dir = tmp_path / "shards"
    build_synthetic_shards(main_dir, max_tokens=8192, shard_size=4096, val_ratio=0.1, seed=31)

    cfg = _tiny_model_config(vocab_size=32000, max_seq_len=128)
    model1 = KerbalForCausalLM(cfg)
    loader1 = ShardDataLoader(main_dir, split="train", batch_size=4, seq_len=32, seed=31)
    cfg1 = PretrainConfig(
        output_dir=str(tmp_path / "stage1"),
        total_steps=6,
        max_steps=3,
        warmup_steps=1,
        decay_steps=3,
        batch_size=4,
        seq_len=32,
        grad_accum_steps=1,
        log_interval=1,
        eval_interval=100,
        save_interval=100,
        device="cpu",
        mixed_precision="fp32",
    )
    trainer1 = KerbalTrainer(model=model1, train_loader=loader1, config=cfg1)
    trainer1.train()
    ckpt_path = trainer1.save_checkpoint("stage1_end")
    assert trainer1.step == 3
    assert trainer1.tokens_seen == 3 * 4 * 32

    # Resume with different seq_len=64 and batch_size=2 (should skip incompatible dataloader state cleanly)
    model2 = KerbalForCausalLM(cfg)
    loader2 = ShardDataLoader(main_dir, split="train", batch_size=2, seq_len=64, seed=31)
    cfg2 = PretrainConfig(
        output_dir=str(tmp_path / "stage2"),
        total_steps=6,
        max_steps=6,
        warmup_steps=1,
        decay_steps=3,
        batch_size=2,
        seq_len=64,
        grad_accum_steps=1,
        log_interval=1,
        eval_interval=100,
        save_interval=100,
        device="cpu",
        mixed_precision="fp32",
    )
    trainer2 = KerbalTrainer(model=model2, train_loader=loader2, config=cfg2)
    trainer2.load_checkpoint(ckpt_path)

    assert trainer2.step == 3
    assert trainer2.tokens_seen == 3 * 4 * 32
    assert loader2.step == 0  # skipped incompatible state cleanly instead of crashing

    summary2 = trainer2.train()
    assert summary2["steps_completed"] == 6
    assert summary2["tokens_seen"] == 6 * 128


def test_async_cloud_sync_cmd_substitution_nonblocking_and_error_resilience(tmp_path: Path) -> None:
    main_dir = tmp_path / "shards"
    build_synthetic_shards(main_dir, max_tokens=4096, shard_size=2048, val_ratio=0.1, seed=41)

    marker = tmp_path / "sync_log.jsonl"
    py = shlex.quote(sys.executable)
    script = (
        "import json, sys; "
        f"open({str(marker)!r}, 'a').write("
        "json.dumps({'ckpt_path': sys.argv[1], 'tag': sys.argv[2], 'step': int(sys.argv[3])}) + '\\n')"
    )
    cmd_template = f"{py} -c {shlex.quote(script)} {{ckpt_path}} {{tag}} {{step}}"

    cfg = _tiny_model_config(vocab_size=32000, max_seq_len=64)
    model = KerbalForCausalLM(cfg)
    loader = ShardDataLoader(main_dir, split="train", batch_size=2, seq_len=16, seed=41)
    pre_cfg = PretrainConfig(
        output_dir=str(tmp_path / "run_sync"),
        total_steps=4,
        max_steps=4,
        warmup_steps=1,
        decay_steps=1,
        batch_size=2,
        seq_len=16,
        log_interval=1,
        eval_interval=100,
        save_interval=2,
        device="cpu",
        mixed_precision="fp32",
        cloud_sync_cmd=cmd_template,
    )
    trainer = KerbalTrainer(model=model, train_loader=loader, config=pre_cfg)
    summary = trainer.train()
    assert summary["steps_completed"] == 4
    # train() waits cleanly for in-flight cloud sync before returning
    assert trainer._cloud_sync_proc is None

    lines = [json.loads(line) for line in marker.read_text().splitlines() if line.strip()]
    assert len(lines) >= 2
    tags = [entry["tag"] for entry in lines]
    assert "step_000002" in tags
    assert any(entry["tag"].startswith("stop_step_4") or entry["tag"] == "step_000004" for entry in lines)
    for entry in lines:
        assert Path(entry["ckpt_path"]).is_file()
        assert isinstance(entry["step"], int)

    # Non-blocking & at-most-one concurrent sync process check
    slow_marker = tmp_path / "slow_sync_count.txt"
    slow_script = (
        "import sys, time; "
        "time.sleep(0.35); "
        f"open({str(slow_marker)!r}, 'a').write(sys.argv[1] + '\\n')"
    )
    trainer.config.cloud_sync_cmd = f"{py} -c {shlex.quote(slow_script)} {{tag}}"

    t0 = time.monotonic()
    trainer.save_checkpoint("slow_first")
    dt_first = time.monotonic() - t0
    assert dt_first < 0.30, f"save_checkpoint should be non-blocking, took {dt_first:.3f}s"
    assert trainer._cloud_sync_proc is not None

    # Second call while first is still running must skip overlapping sync
    trainer.save_checkpoint("slow_skipped")
    rc = trainer.wait_for_cloud_sync(timeout=5.0)
    assert rc == 0
    assert slow_marker.read_text().splitlines() == ["slow_first"]

    # Failing sync command (non-zero exit) and missing binary never crash training
    trainer.config.cloud_sync_cmd = f"{py} -c \"import sys; sys.exit(2)\""
    trainer.save_checkpoint("failing_cmd")
    rc_fail = trainer.wait_for_cloud_sync(timeout=5.0)
    assert rc_fail == 2

    trainer.config.cloud_sync_cmd = "nonexistent_kerbal_sync_bin_xyz {ckpt_path}"
    trainer.save_checkpoint("missing_bin")
    rc_missing = trainer.wait_for_cloud_sync(timeout=5.0)
    assert rc_missing is not None and rc_missing != 0
    assert trainer._cloud_sync_proc is None
