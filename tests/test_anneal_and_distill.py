"""Unit tests for WSD annealing data-mix and online teacher logit distillation (PR #8)."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest
import torch

from kerbal.config import ModelConfig, TrainConfig
from kerbal.data.dataloader import ShardDataLoader
from kerbal.data.prepare_shards import (
    ANNEAL_DATA_MIX,
    ANNEAL_DATA_SOURCES,
    DATA_PRESETS,
    build_synthetic_shards,
    verify_shard_manifest,
)
from kerbal.data.prepare_shards import build_arg_parser as build_prepare_parser
from kerbal.data.prepare_shards import main as prepare_main
from kerbal.model.modeling_kerbal import KerbalForCausalLM
from kerbal.train.trainer import (
    KerbalTrainer,
    PretrainConfig,
    compute_distillation_loss,
)
from kerbal.train.trainer import build_arg_parser as build_train_parser


def _tiny_model_config(*, vocab_size: int = 128, use_bitlinear: bool = True) -> ModelConfig:
    return ModelConfig(
        name="tiny-anneal-distill-test",
        vocab_size=vocab_size,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        deltanet_ratio=1,
        deltanet_chunk_size=16,
        ffn_hidden=128,
        max_seq_len=64,
        use_bitlinear=use_bitlinear,
        bitlinear_group_size=16,
    )


class _StaticBatchLoader:
    """Deterministic static-batch loader for fast distillation convergence checks."""

    def __init__(self, batch_size: int = 2, seq_len: int = 16, vocab_size: int = 128) -> None:
        g = torch.Generator().manual_seed(1234)
        self._x = torch.randint(0, vocab_size, (batch_size, seq_len), dtype=torch.long, generator=g)
        self._y = torch.roll(self._x, shifts=-1, dims=-1)

    def __iter__(self) -> _StaticBatchLoader:
        return self

    def __next__(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self._x.clone(), self._y.clone()


def test_config_and_cli_flags_for_anneal_and_distill() -> None:
    tcfg = TrainConfig.from_dict(
        {
            "anneal_manifest": "/tmp/anneal/manifest.json",
            "anneal_start_step": "400",
            "teacher_checkpoint": "/tmp/teacher.pt",
            "teacher_model": None,
            "distill_alpha": "0.35",
            "distill_temp": "2.5",
            "distill_topk": "64",
        }
    )
    assert tcfg.anneal_manifest == "/tmp/anneal/manifest.json"
    assert tcfg.anneal_start_step == 400
    assert tcfg.teacher_checkpoint == "/tmp/teacher.pt"
    assert tcfg.teacher_model is None
    assert tcfg.distill_alpha == pytest.approx(0.35)
    assert tcfg.distill_temp == pytest.approx(2.5)
    assert tcfg.distill_topk == 64

    pcfg = PretrainConfig.from_train_config(tcfg)
    assert pcfg.anneal_manifest == "/tmp/anneal/manifest.json"
    assert pcfg.anneal_start_step == 400
    assert pcfg.teacher_checkpoint == "/tmp/teacher.pt"
    assert pcfg.distill_alpha == pytest.approx(0.35)
    assert pcfg.distill_temp == pytest.approx(2.5)
    assert pcfg.distill_topk == 64

    train_args = build_train_parser().parse_args(
        [
            "--data-dir",
            "/tmp/main",
            "--anneal-manifest",
            "/tmp/anneal/manifest.json",
            "--anneal-start-step",
            "800",
            "--teacher-checkpoint",
            "/tmp/teacher.pt",
            "--distill-alpha",
            "0.4",
            "--distill-temp",
            "1.5",
            "--distill-topk",
            "32",
        ]
    )
    assert train_args.anneal_manifest == "/tmp/anneal/manifest.json"
    assert train_args.anneal_start_step == 800
    assert train_args.teacher_checkpoint == "/tmp/teacher.pt"
    assert train_args.distill_alpha == pytest.approx(0.4)
    assert train_args.distill_temp == pytest.approx(1.5)
    assert train_args.distill_topk == 32

    prep_args = build_prepare_parser().parse_args(
        ["--output-dir", "/tmp/out", "--preset", "anneal"]
    )
    assert prep_args.preset == "anneal"
    assert prep_args.mix is None


def test_anneal_preset_weights_and_specs(tmp_path: Path) -> None:
    assert sum(ANNEAL_DATA_MIX.values()) == pytest.approx(1.0)
    assert ANNEAL_DATA_MIX == {
        "cosmopedia_v2": pytest.approx(0.45),
        "opc_code": pytest.approx(0.35),
        "finemath": pytest.approx(0.20),
    }

    assert ANNEAL_DATA_SOURCES["cosmopedia_v2"] == {
        "path": "HuggingFaceTB/smollm-corpus",
        "name": "cosmopedia-v2",
        "split": "train",
        "text_field": "text",
    }
    assert ANNEAL_DATA_SOURCES["opc_code"] == {
        "path": "OpenCoder-LLM/opc-fineweb-code-corpus",
        "name": None,
        "split": "train",
        "text_field": "text",
    }
    assert ANNEAL_DATA_SOURCES["finemath"] == {
        "path": "HuggingFaceTB/finemath",
        "name": "finemath-4plus",
        "split": "train",
        "text_field": "text",
    }
    assert DATA_PRESETS["anneal"] == (ANNEAL_DATA_MIX, ANNEAL_DATA_SOURCES)

    out_dir = tmp_path / "anneal_shards"
    rc = prepare_main(
        [
            "--output-dir",
            str(out_dir),
            "--preset",
            "anneal",
            "--synthetic",
            "--max-tokens",
            "4096",
            "--shard-size",
            "2048",
            "--val-ratio",
            "0.1",
            "--seed",
            "7",
        ]
    )
    assert rc == 0
    manifest = verify_shard_manifest(out_dir)
    assert manifest.target_mix["cosmopedia_v2"] == pytest.approx(0.45)
    assert manifest.target_mix["opc_code"] == pytest.approx(0.35)
    assert manifest.target_mix["finemath"] == pytest.approx(0.20)
    assert abs(manifest.actual_mix["cosmopedia_v2"] - 0.45) < 0.05
    assert abs(manifest.actual_mix["opc_code"] - 0.35) < 0.05
    assert abs(manifest.actual_mix["finemath"] - 0.20) < 0.05


def test_wsd_anneal_default_start_step_and_switch(tmp_path: Path) -> None:
    main_dir = tmp_path / "main_shards"
    anneal_dir = tmp_path / "anneal_shards"
    build_synthetic_shards(main_dir, max_tokens=4096, shard_size=2048, val_ratio=0.1, seed=11)
    build_synthetic_shards(
        anneal_dir,
        max_tokens=4096,
        shard_size=2048,
        val_ratio=0.1,
        mix=ANNEAL_DATA_MIX,
        seed=29,
    )

    cfg = _tiny_model_config(vocab_size=32000, use_bitlinear=True)
    model = KerbalForCausalLM(cfg)
    train_loader = ShardDataLoader(main_dir, split="train", batch_size=2, seq_len=16, seed=11)

    pre_cfg = PretrainConfig(
        output_dir=str(tmp_path / "run"),
        total_steps=8,
        max_steps=8,
        warmup_steps=1,
        decay_steps=3,
        batch_size=2,
        seq_len=16,
        log_interval=1,
        eval_interval=100,
        save_interval=100,
        device="cpu",
        mixed_precision="fp32",
        anneal_manifest=str(anneal_dir / "manifest.json"),
    )
    trainer = KerbalTrainer(model=model, train_loader=train_loader, config=pre_cfg)
    # Default anneal_start_step matches WSD decay_start = total_steps - decay_steps = 8 - 3 = 5
    assert trainer.anneal_start_step == 5
    assert trainer.anneal_loader is not None

    summary = trainer.train()
    assert summary["steps_completed"] == 8
    assert train_loader.step == 5
    assert trainer.anneal_loader.step == 3

    records = [
        json.loads(line)
        for line in (tmp_path / "run" / "metrics.jsonl").read_text().splitlines()
        if line.strip()
    ]
    train_recs = [r for r in records if r["type"] == "train"]
    assert len(train_recs) == 8
    assert [r["anneal_active"] for r in train_recs] == [
        False,
        False,
        False,
        False,
        False,
        True,
        True,
        True,
    ]


@pytest.mark.parametrize("split_step", [3, 4, 6])
def test_wsd_anneal_checkpoint_save_resume_exact_parity(tmp_path: Path, split_step: int) -> None:
    main_dir = tmp_path / "main_shards"
    anneal_dir = tmp_path / "anneal_shards"
    build_synthetic_shards(main_dir, max_tokens=4096, shard_size=2048, val_ratio=0.1, seed=101)
    build_synthetic_shards(
        anneal_dir,
        max_tokens=4096,
        shard_size=2048,
        val_ratio=0.1,
        mix=ANNEAL_DATA_MIX,
        seed=202,
    )

    torch.manual_seed(999)
    cfg = _tiny_model_config(vocab_size=32000, use_bitlinear=True)
    init_model = KerbalForCausalLM(cfg)

    def _make_cfg(out_name: str, max_steps: int) -> PretrainConfig:
        return PretrainConfig(
            output_dir=str(tmp_path / out_name),
            total_steps=8,
            max_steps=max_steps,
            warmup_steps=1,
            decay_steps=4,
            batch_size=2,
            seq_len=16,
            log_interval=1,
            eval_interval=100,
            save_interval=100,
            device="cpu",
            mixed_precision="fp32",
            seed=77,
            anneal_manifest=str(anneal_dir / "manifest.json"),
            anneal_start_step=4,
        )

    # Uninterrupted reference run (8 steps: 0..3 main, 4..7 anneal)
    ref_model = copy.deepcopy(init_model)
    ref_loader = ShardDataLoader(main_dir, split="train", batch_size=2, seq_len=16, seed=77)
    ref_trainer = KerbalTrainer(ref_model, ref_loader, _make_cfg("ref", max_steps=8))
    ref_summary = ref_trainer.train()

    # Phase 1: run to split_step and save checkpoint
    part1_model = copy.deepcopy(init_model)
    part1_loader = ShardDataLoader(main_dir, split="train", batch_size=2, seq_len=16, seed=77)
    part1_trainer = KerbalTrainer(part1_model, part1_loader, _make_cfg("part1", max_steps=split_step))
    part1_trainer.train()
    ckpt_path = part1_trainer.save_checkpoint("mid")

    # Phase 2: resume from split_step to 8
    part2_model = copy.deepcopy(init_model)
    part2_loader = ShardDataLoader(main_dir, split="train", batch_size=2, seq_len=16, seed=77)
    part2_trainer = KerbalTrainer(part2_model, part2_loader, _make_cfg("part2", max_steps=8))
    part2_trainer.load_checkpoint(ckpt_path)
    part2_summary = part2_trainer.train()

    assert part2_summary["steps_completed"] == 8
    assert part2_loader.step == ref_loader.step == 4
    assert part2_trainer.anneal_loader is not None
    assert ref_trainer.anneal_loader is not None
    assert part2_trainer.anneal_loader.step == ref_trainer.anneal_loader.step == 4
    assert part2_summary["train_loss"] == pytest.approx(ref_summary["train_loss"], abs=1e-6)

    for (name, p_ref), (_, p_res) in zip(ref_model.named_parameters(), part2_model.named_parameters()):
        assert torch.allclose(p_ref, p_res, atol=1e-6, rtol=1e-6), (
            f"Resume parity mismatch on {name} for split_step={split_step}"
        )


def test_compute_distillation_loss_full_and_topk() -> None:
    torch.manual_seed(0)
    logits = torch.randn(2, 8, 64, requires_grad=True)
    labels = torch.randint(0, 64, (2, 8))
    labels[0, 0] = -100

    # Identical student and teacher logits -> KL == 0
    combined_full, ce_full, kl_full = compute_distillation_loss(
        logits, logits.detach(), labels, alpha=0.5, temperature=2.0, topk=None
    )
    assert kl_full.item() == pytest.approx(0.0, abs=1e-6)
    assert combined_full.item() == pytest.approx(0.5 * ce_full.item(), abs=1e-6)

    combined_topk, ce_topk, kl_topk = compute_distillation_loss(
        logits, logits.detach(), labels, alpha=0.5, temperature=2.0, topk=16
    )
    assert kl_topk.item() == pytest.approx(0.0, abs=1e-6)
    assert combined_topk.item() == pytest.approx(0.5 * ce_topk.item(), abs=1e-6)

    # Distinct teacher -> positive KL and finite gradient flows to student only
    teacher_logits = torch.randn(2, 8, 64)
    comb, ce, kl = compute_distillation_loss(
        logits, teacher_logits, labels, alpha=0.6, temperature=2.0, topk=16
    )
    assert kl.item() > 0.0
    assert comb.item() == pytest.approx(0.4 * ce.item() + 0.6 * kl.item(), rel=1e-5)
    comb.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()

    # Vocab mismatch raises clear ValueError
    bad_teacher = torch.randn(2, 8, 32)
    with pytest.raises(ValueError, match="vocab"):
        compute_distillation_loss(logits, bad_teacher, labels)


@pytest.mark.parametrize("distill_topk", [None, 16])
def test_online_distillation_full_and_topk_training(
    tmp_path: Path, distill_topk: int | None
) -> None:
    torch.manual_seed(17)
    cfg = _tiny_model_config(vocab_size=128, use_bitlinear=True)
    student = KerbalForCausalLM(cfg)
    torch.manual_seed(99)
    teacher = KerbalForCausalLM(cfg)

    pre_cfg = PretrainConfig(
        output_dir=str(tmp_path / f"distill_topk_{distill_topk}"),
        total_steps=10,
        max_steps=10,
        warmup_steps=1,
        decay_steps=2,
        muon_lr=0.02,
        adamw_lr=3e-3,
        batch_size=2,
        seq_len=16,
        log_interval=1,
        eval_interval=100,
        save_interval=10,
        device="cpu",
        mixed_precision="bf16",
        distill_alpha=0.5,
        distill_temp=2.0,
        distill_topk=distill_topk,
    )
    trainer = KerbalTrainer(
        model=student,
        train_loader=_StaticBatchLoader(batch_size=2, seq_len=16, vocab_size=cfg.vocab_size),
        config=pre_cfg,
        teacher_model=teacher,
        model_config_dict=cfg.to_dict(),
    )
    assert trainer.teacher_model is not None
    assert not trainer.teacher_model.training
    teacher_before = {k: v.detach().clone() for k, v in trainer.teacher_model.state_dict().items()}

    # Verify zero teacher parameters in student optimizer
    opt_param_ids = {id(p) for g in trainer.optimizer.param_groups for p in g["params"]}
    for p in trainer.teacher_model.parameters():
        assert id(p) not in opt_param_ids
        assert not p.requires_grad

    summary = trainer.train()
    assert summary["steps_completed"] == 10

    records = [
        json.loads(line)
        for line in (Path(pre_cfg.output_dir) / "metrics.jsonl").read_text().splitlines()
        if line.strip()
    ]
    train_recs = [r for r in records if r["type"] == "train"]
    assert len(train_recs) == 10
    assert "kl_loss" in train_recs[0] and "ce_loss" in train_recs[0]
    assert train_recs[-1]["loss"] < train_recs[0]["loss"]

    # Teacher remains strictly frozen with zero grads and identical weights
    assert not trainer.teacher_model.training
    for p in trainer.teacher_model.parameters():
        assert not p.requires_grad
        assert p.grad is None
    for k, v in trainer.teacher_model.state_dict().items():
        assert torch.equal(v, teacher_before[k]), f"Teacher weight mutated on {k}"

    # Checkpoint saves ONLY student weights
    ckpt_path = Path(pre_cfg.output_dir) / "checkpoints" / "latest.pt"
    assert ckpt_path.is_file()
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert "teacher" not in payload
    assert "teacher_model" not in payload
    assert set(payload["model"].keys()) == set(student.state_dict().keys())


def test_distillation_vocab_mismatch_raises_value_error(tmp_path: Path) -> None:
    student = KerbalForCausalLM(_tiny_model_config(vocab_size=128))
    teacher = KerbalForCausalLM(_tiny_model_config(vocab_size=256))
    pre_cfg = PretrainConfig(
        output_dir=str(tmp_path / "mismatch"),
        total_steps=2,
        max_steps=2,
        warmup_steps=1,
        decay_steps=1,
        device="cpu",
        mixed_precision="fp32",
    )
    with pytest.raises(ValueError, match="vocab"):
        KerbalTrainer(
            model=student,
            train_loader=_StaticBatchLoader(batch_size=2, seq_len=16, vocab_size=128),
            config=pre_cfg,
            teacher_model=teacher,
        )


def test_distillation_load_teacher_from_checkpoint_with_orig_mod(tmp_path: Path) -> None:
    cfg = _tiny_model_config(vocab_size=128, use_bitlinear=True)
    teacher_src = KerbalForCausalLM(cfg)
    compiled_like_state = {f"_orig_mod.{k}": v for k, v in teacher_src.state_dict().items()}
    ckpt_path = tmp_path / "compiled_teacher.pt"
    torch.save(
        {
            "model": compiled_like_state,
            "model_config": cfg.to_dict(),
        },
        ckpt_path,
    )

    student = KerbalForCausalLM(cfg)
    pre_cfg = PretrainConfig(
        output_dir=str(tmp_path / "from_ckpt"),
        total_steps=3,
        max_steps=3,
        warmup_steps=1,
        decay_steps=1,
        batch_size=2,
        seq_len=16,
        log_interval=1,
        eval_interval=100,
        save_interval=100,
        device="cpu",
        mixed_precision="bf16",
        teacher_checkpoint=str(ckpt_path),
        distill_alpha=0.5,
        distill_temp=2.0,
        distill_topk=16,
    )
    trainer = KerbalTrainer(
        model=student,
        train_loader=_StaticBatchLoader(batch_size=2, seq_len=16, vocab_size=cfg.vocab_size),
        config=pre_cfg,
        model_config_dict=cfg.to_dict(),
    )
    assert trainer.teacher_model is not None
    assert not trainer.teacher_model.training
    for p in trainer.teacher_model.parameters():
        assert not p.requires_grad
    summary = trainer.train()
    assert summary["steps_completed"] == 3
    assert summary["train_loss"] is not None


def test_distillation_non_bitlinear_teacher_casts_to_bf16(tmp_path: Path) -> None:
    student_cfg = _tiny_model_config(vocab_size=128, use_bitlinear=True)
    teacher_cfg = _tiny_model_config(vocab_size=128, use_bitlinear=False)
    student = KerbalForCausalLM(student_cfg)
    teacher = KerbalForCausalLM(teacher_cfg)
    pre_cfg = PretrainConfig(
        output_dir=str(tmp_path / "bf16_teacher"),
        total_steps=2,
        max_steps=2,
        warmup_steps=1,
        decay_steps=1,
        batch_size=2,
        seq_len=16,
        log_interval=1,
        eval_interval=100,
        save_interval=100,
        device="cpu",
        mixed_precision="bf16",
        distill_topk=16,
    )
    trainer = KerbalTrainer(
        model=student,
        train_loader=_StaticBatchLoader(batch_size=2, seq_len=16, vocab_size=128),
        config=pre_cfg,
        teacher_model=teacher,
    )
    assert trainer.teacher_model is not None
    assert all(p.dtype == torch.bfloat16 for p in trainer.teacher_model.parameters())
    summary = trainer.train()
    assert summary["steps_completed"] == 2
    assert summary["train_loss"] is not None


def test_distillation_hf_teacher_missing_transformers_raises_helpful_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "transformers", None)
    cfg = _tiny_model_config(vocab_size=128)
    student = KerbalForCausalLM(cfg)
    pre_cfg = PretrainConfig(
        output_dir=str(tmp_path / "hf_missing"),
        total_steps=2,
        max_steps=2,
        warmup_steps=1,
        decay_steps=1,
        device="cpu",
        mixed_precision="fp32",
        teacher_model="HuggingFaceTB/SmolLM2-135M",
    )
    with pytest.raises(ImportError, match="transformers"):
        KerbalTrainer(
            model=student,
            train_loader=_StaticBatchLoader(batch_size=2, seq_len=16, vocab_size=cfg.vocab_size),
            config=pre_cfg,
        )
