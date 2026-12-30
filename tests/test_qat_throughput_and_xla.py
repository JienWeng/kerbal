"""Tests for QAT training throughput optimizations, compile/checkpointing, and XLA TPU support."""

from __future__ import annotations

import copy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from kerbal.config import ModelConfig, TrainConfig
from kerbal.eval.autoresearch import build_arg_parser as build_autoresearch_parser
from kerbal.model.gated_deltanet import GatedDeltaNet
from kerbal.model.modeling_kerbal import KerbalForCausalLM
from kerbal.train import xla_utils
from kerbal.train.muon import MuonAdamW, _newton_schulz_5_batched, newton_schulz_5
from kerbal.train.sft import (
    SFTConfig,
    SFTDataset,
    SFTTrainer,
    collate_sft_batch,
)
from kerbal.train.sft import build_arg_parser as build_sft_parser
from kerbal.train.trainer import (
    KerbalTrainer,
    PretrainConfig,
)
from kerbal.train.trainer import build_arg_parser as build_train_parser


def _tiny_model_config(*, use_bitlinear: bool = True, chunk_size: int = 16) -> ModelConfig:
    return ModelConfig(
        name="tiny-perf-test",
        vocab_size=128,
        d_model=64,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        deltanet_ratio=3,
        deltanet_chunk_size=chunk_size,
        ffn_hidden=128,
        max_seq_len=128,
        use_bitlinear=use_bitlinear,
        bitlinear_group_size=16,
    )


class _StaticFakeLoader:
    """Deterministic static-shape synthetic loader for trainer unit tests."""

    def __init__(self, batch_size: int = 2, seq_len: int = 32, vocab_size: int = 128) -> None:
        torch.manual_seed(7)
        self._x = torch.randint(0, vocab_size, (batch_size, seq_len), dtype=torch.long)
        self._y = torch.roll(self._x, shifts=-1, dims=-1)

    def __iter__(self) -> _StaticFakeLoader:
        return self

    def __next__(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self._x.clone(), self._y.clone()


class _SimpleCharTokenizer:
    bos_id = 1
    pad_id = 0

    def encode(self, text: str) -> list[int]:
        return [2 + (ord(ch) % 60) for ch in text]


def test_grad_checkpointing_exact_gradient_parity() -> None:
    torch.manual_seed(101)
    cfg = _tiny_model_config(use_bitlinear=True)
    m_ref = KerbalForCausalLM(cfg)
    m_ckpt = copy.deepcopy(m_ref)
    m_ckpt.set_gradient_checkpointing(True)

    x = torch.randint(0, cfg.vocab_size, (2, 32), dtype=torch.long)
    y = torch.randint(0, cfg.vocab_size, (2, 32), dtype=torch.long)

    out_ref = m_ref(x, labels=y)
    out_ref["loss"].backward()

    out_ckpt = m_ckpt(x, labels=y)
    out_ckpt["loss"].backward()

    assert torch.allclose(out_ref["loss"], out_ckpt["loss"], atol=1e-6, rtol=1e-6)
    for (name, p_ref), (_, p_ckpt) in zip(m_ref.named_parameters(), m_ckpt.named_parameters()):
        assert p_ref.grad is not None and p_ckpt.grad is not None
        assert torch.allclose(p_ref.grad, p_ckpt.grad, atol=1e-5, rtol=1e-5), (
            f"Grad checkpointing mismatch on {name}"
        )


def test_batched_newton_schulz_matches_single() -> None:
    torch.manual_seed(42)
    mats = [torch.randn(32, 48, dtype=torch.float32) for _ in range(4)]
    mats[2].zero_()  # include all-zero matrix to verify zero-sync safety
    singles = [newton_schulz_5(m, steps=5, use_bf16=False) for m in mats]
    batched = list(_newton_schulz_5_batched(torch.stack(mats, dim=0), steps=5, use_bf16=False).unbind(0))
    for s, b in zip(singles, batched):
        assert torch.isfinite(b).all()
        assert torch.allclose(s, b, atol=1e-5, rtol=1e-5)
    assert float(batched[2].abs().max().item()) == 0.0


def test_config_and_cli_flags_for_compile_checkpointing_and_xla() -> None:
    tcfg = TrainConfig.from_dict({"compile_model": True, "grad_checkpointing": "true"})
    assert tcfg.compile_model is True
    assert tcfg.grad_checkpointing is True

    pcfg = PretrainConfig.from_train_config(tcfg)
    assert pcfg.compile_model is True
    assert pcfg.grad_checkpointing is True

    train_args = build_train_parser().parse_args(
        ["--data-dir", "/tmp/d", "--device", "xla", "--compile", "--grad-checkpointing"]
    )
    assert train_args.device == "xla"
    assert train_args.compile is True
    assert train_args.grad_checkpointing is True

    sft_args = build_sft_parser().parse_args(
        ["--config", "nano-150m", "--device", "xla", "--compile", "--grad-checkpointing"]
    )
    assert sft_args.device == "xla"
    assert sft_args.compile is True
    assert sft_args.grad_checkpointing is True

    ar_args = build_autoresearch_parser().parse_args(
        ["--config", "nano-150m", "--data-dir", "/tmp/d", "--device", "xla", "--compile", "--grad-checkpointing"]
    )
    assert ar_args.device == "xla"
    assert ar_args.compile is True
    assert ar_args.grad_checkpointing is True


def test_xla_device_missing_raises_helpful_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(xla_utils, "torch_xla", None)
    monkeypatch.setattr(xla_utils, "_xm", None)
    assert xla_utils.has_xla() is False
    with pytest.raises(RuntimeError, match="torch_xla"):
        xla_utils.resolve_device("xla")


def test_xla_trainer_and_sft_mocked_sync_and_cpu_checkpoints(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sync_calls: list[int] = []
    fake_xla = SimpleNamespace(
        device=lambda: torch.device("cpu"),
        sync=lambda: sync_calls.append(1),
    )
    monkeypatch.setattr(xla_utils, "torch_xla", fake_xla)
    monkeypatch.setattr(xla_utils, "_xm", None)
    monkeypatch.setattr("kerbal.train.trainer.is_xla_device", lambda _d: True)
    monkeypatch.setattr("kerbal.train.sft.is_xla_device", lambda _d: True)

    cfg = _tiny_model_config(use_bitlinear=True)
    model = KerbalForCausalLM(cfg)
    pre_cfg = PretrainConfig(
        output_dir=str(tmp_path / "pretrain"),
        total_steps=3,
        max_steps=3,
        warmup_steps=1,
        decay_steps=1,
        batch_size=2,
        seq_len=32,
        log_interval=2,
        eval_interval=100,
        save_interval=3,
        device="xla",
        mixed_precision="fp32",
        grad_checkpointing=True,
    )
    trainer = KerbalTrainer(
        model=model,
        train_loader=_StaticFakeLoader(batch_size=2, seq_len=32, vocab_size=cfg.vocab_size),
        config=pre_cfg,
    )
    summary = trainer.train()
    assert summary["steps_completed"] == 3
    assert summary["train_loss"] is not None
    # 3 optimizer steps + checkpoint save sync(s)
    assert len(sync_calls) >= 3
    ckpt_path = tmp_path / "pretrain" / "checkpoints" / "latest.pt"
    assert ckpt_path.is_file()
    loaded = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    for t in loaded["model"].values():
        assert t.device.type == "cpu"

    # Also test static-shape SFT collate and SFTTrainer under mocked XLA
    batch_in = [([1, 2, 3], [-100, 2, 3]), ([4, 5], [-100, 5])]
    inp_static, lbl_static = collate_sft_batch(batch_in, pad_id=0, max_seq_len=16, pad_to_max_len=True)
    assert inp_static.shape == (2, 16)
    assert lbl_static.shape == (2, 16)

    tok = _SimpleCharTokenizer()
    convs = [
        [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello world"}],
        [{"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "4"}],
    ]
    ds = SFTDataset(convs, tok, max_seq_len=32)
    sft_cfg = SFTConfig(
        output_dir=str(tmp_path / "sft"),
        total_steps=2,
        max_steps=2,
        warmup_steps=1,
        decay_steps=1,
        batch_size=2,
        max_seq_len=32,
        device="xla",
        mixed_precision="fp32",
    )
    sync_before_sft = len(sync_calls)
    sft_trainer = SFTTrainer(KerbalForCausalLM(cfg), ds, sft_cfg, pad_id=0)
    sft_summary = sft_trainer.train()
    assert sft_summary["steps_completed"] == 2
    assert len(sync_calls) >= sync_before_sft + 2


def test_colab_v6e_bench_cli_help() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "scripts" / "colab_v6e_bench.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--device" in proc.stdout
    assert "nano-150m" in proc.stdout


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton parity & compile test")
def test_cuda_triton_deltanet_parity_and_compile() -> None:
    torch.manual_seed(2026)
    cfg = _tiny_model_config(use_bitlinear=True, chunk_size=16)

    # 1. Exact CUDA Triton forward + backward parity vs forward_recurrent
    layer_c = GatedDeltaNet(cfg).cuda()
    layer_r = copy.deepcopy(layer_c)
    x_c = torch.randn(2, 35, cfg.d_model, device="cuda", dtype=torch.float32, requires_grad=True)
    x_r = x_c.detach().clone().requires_grad_(True)
    gt = torch.randn(2, 35, cfg.d_model, device="cuda", dtype=torch.float32)

    oc, sc = layer_c.forward_chunked(x_c, chunk_size=16)
    ((oc * gt).sum() + 0.1 * sc.pow(2).sum()).backward()
    or_, sr = layer_r.forward_recurrent(x_r)
    ((or_ * gt).sum() + 0.1 * sr.pow(2).sum()).backward()

    assert torch.allclose(oc, or_, atol=1e-4, rtol=1e-4)
    assert torch.allclose(sc, sr, atol=1e-4, rtol=1e-4)
    assert torch.allclose(x_c.grad, x_r.grad, atol=1e-3, rtol=1e-3)

    # 2. Full model torch.compile + MuonAdamW step on CUDA
    model = KerbalForCausalLM(cfg).cuda()
    compiled = torch.compile(model)
    opt = MuonAdamW.from_model(model)
    inp = torch.randint(0, cfg.vocab_size, (2, 32), device="cuda")
    lbl = torch.randint(0, cfg.vocab_size, (2, 32), device="cuda")

    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        out = compiled(inp, return_aux=True)
        loss = F.cross_entropy(out["logits"].reshape(-1, cfg.vocab_size).float(), lbl.reshape(-1))
        loss = loss + 1e-5 * out["aux_l1_loss"]
    loss.backward()
    opt.step()
    assert torch.isfinite(loss).item()
