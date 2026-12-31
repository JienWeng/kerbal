"""Unit tests for chunked LM-head CE + Top-K KL loss, teacher hidden-state chunking, VRAM savings, and compile parity."""

from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from kerbal.config import ModelConfig
from kerbal.model.modeling_kerbal import KerbalForCausalLM
from kerbal.train.trainer import (
    KerbalTrainer,
    PretrainConfig,
    compute_chunked_lm_head_loss,
    compute_distillation_loss,
)


def _tiny_config(
    *,
    vocab_size: int = 256,
    eos_token_id: int | None = 2,
    tie_word_embeddings: bool = True,
    use_bitlinear: bool = True,
) -> ModelConfig:
    return ModelConfig(
        name="tiny-chunked-ce-kl",
        vocab_size=vocab_size,
        eos_token_id=eos_token_id,
        d_model=64,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        deltanet_ratio=3,
        deltanet_chunk_size=16,
        ffn_hidden=128,
        max_seq_len=128,
        tie_word_embeddings=tie_word_embeddings,
        use_bitlinear=use_bitlinear,
        bitlinear_group_size=16,
    )


class _StaticBatchLoader:
    def __init__(
        self,
        input_ids: Tensor,
        labels: Tensor,
    ) -> None:
        self._x = input_ids
        self._y = labels
        self.batch_size = int(input_ids.shape[0])
        self.seq_len = int(input_ids.shape[1])

    def __iter__(self) -> _StaticBatchLoader:
        return self

    def __next__(self) -> tuple[Tensor, Tensor]:
        return self._x.clone(), self._y.clone()


class _HFStyleMockBackbone(nn.Module):
    def __init__(self, vocab_size: int, d_model: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, input_ids: Tensor, use_cache: bool = False) -> SimpleNamespace:
        del use_cache
        h = F.silu(self.proj(self.embed(input_ids)))
        return SimpleNamespace(last_hidden_state=h)


class _HFStyleMockTeacher(nn.Module):
    """Mimics HuggingFace CausalLM (e.g. Qwen3ForCausalLM) with .model + get_output_embeddings()."""

    def __init__(self, vocab_size: int, d_model: int) -> None:
        super().__init__()
        self.model = _HFStyleMockBackbone(vocab_size, d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.full_forward_called = False
        self.chunk_head_calls: list[int] = []

    def get_output_embeddings(self) -> nn.Module:
        parent = self

        class _TrackedHead(nn.Module):
            def __init__(self, inner: nn.Linear) -> None:
                super().__init__()
                self.inner = inner

            @property
            def weight(self) -> Tensor:
                return self.inner.weight

            def forward(self, x: Tensor) -> Tensor:
                parent.chunk_head_calls.append(int(x.shape[0]))
                return self.inner(x)

        return _TrackedHead(self.lm_head)

    def forward(self, input_ids: Tensor) -> SimpleNamespace:
        self.full_forward_called = True
        h = self.model(input_ids).last_hidden_state
        return SimpleNamespace(logits=self.lm_head(h))


class _LogitsOnlyMockTeacher(nn.Module):
    """Custom teacher without base_model or get_output_embeddings() to test fallback path."""

    def __init__(self, vocab_size: int, d_model: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.out = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: Tensor) -> dict[str, Tensor]:
        return {"logits": self.out(self.embed(input_ids))}


@pytest.mark.parametrize("tie_word_embeddings", [True, False])
@pytest.mark.parametrize("chunk_size", [7, 16, 32])
def test_chunked_ce_only_exact_loss_and_grad_parity(
    tie_word_embeddings: bool,
    chunk_size: int,
) -> None:
    torch.manual_seed(11)
    cfg = _tiny_config(vocab_size=192, tie_word_embeddings=tie_word_embeddings, use_bitlinear=True)
    m_ref = KerbalForCausalLM(cfg).train()
    m_chunk = copy.deepcopy(m_ref).train()

    input_ids = torch.randint(0, cfg.vocab_size, (2, 29), dtype=torch.long)
    input_ids[0, 10] = 2
    labels = torch.randint(0, cfg.vocab_size, (2, 29), dtype=torch.long)
    # Include masked tokens across chunk boundaries and an entire masked segment.
    labels[0, :7] = -100
    labels[1, 13] = -100
    labels[1, -3:] = -100

    # Reference: full logits
    out_ref = m_ref(input_ids, return_aux=True)
    loss_ref = F.cross_entropy(
        out_ref["logits"].reshape(-1, cfg.vocab_size).float(),
        labels.reshape(-1),
        ignore_index=-100,
    )
    loss_ref.backward()

    # Chunked: hidden states + chunked LM-head CE
    out_chunk = m_chunk(input_ids, return_aux=True, return_hidden_states=True)
    assert "logits" not in out_chunk
    assert "hidden_states" in out_chunk
    loss_chunk, ce_chunk, kl_chunk = compute_chunked_lm_head_loss(
        out_chunk["hidden_states"],
        m_chunk.lm_head.weight,
        labels,
        lm_head_bias=m_chunk.lm_head.bias,
        chunk_size=chunk_size,
        ignore_index=-100,
    )
    loss_chunk.backward()

    assert kl_chunk.item() == 0.0
    assert torch.allclose(loss_chunk, loss_ref, atol=1e-6, rtol=1e-6)
    assert torch.allclose(ce_chunk, loss_ref, atol=1e-6, rtol=1e-6)

    for (name, p_ref), (_, p_chk) in zip(m_ref.named_parameters(), m_chunk.named_parameters()):
        assert p_ref.grad is not None and p_chk.grad is not None, f"Missing grad for {name}"
        assert torch.allclose(p_chk.grad, p_ref.grad, atol=1e-5, rtol=1e-5), (
            f"Grad mismatch on {name}: max_diff={(p_chk.grad - p_ref.grad).abs().max().item()}"
        )


@pytest.mark.parametrize("distill_topk", [16, None])
@pytest.mark.parametrize("teacher_mode", ["hidden", "logits"])
@pytest.mark.parametrize("chunk_size", [9, 16])
def test_chunked_ce_plus_kl_exact_loss_and_grad_parity(
    distill_topk: int | None,
    teacher_mode: str,
    chunk_size: int,
) -> None:
    torch.manual_seed(23)
    cfg = _tiny_config(vocab_size=192, tie_word_embeddings=True, use_bitlinear=True)
    m_ref = KerbalForCausalLM(cfg).train()
    m_chunk = copy.deepcopy(m_ref).train()

    torch.manual_seed(77)
    teacher = KerbalForCausalLM(cfg).eval()
    teacher.requires_grad_(False)

    input_ids = torch.randint(0, cfg.vocab_size, (2, 27), dtype=torch.long)
    input_ids[0, 9] = 2
    input_ids[1, 18] = 2
    labels = torch.randint(0, cfg.vocab_size, (2, 27), dtype=torch.long)
    labels[0, 0] = -100
    labels[0, 9:14] = -100
    labels[1, -5:] = -100

    with torch.no_grad():
        t_out_full = teacher(input_ids)
        t_logits_full = t_out_full["logits"]
        t_hidden = teacher.forward_hidden(input_ids)["hidden_states"]

    # Reference full-logits distillation
    out_ref = m_ref(input_ids, return_aux=True)
    comb_ref, ce_ref, kl_ref = compute_distillation_loss(
        out_ref["logits"],
        t_logits_full,
        labels,
        alpha=0.5,
        temperature=2.0,
        topk=distill_topk,
        ignore_index=-100,
    )
    comb_ref.backward()

    # Chunked distillation
    out_chunk = m_chunk(input_ids, return_aux=True, return_hidden_states=True)
    comb_chk, ce_chk, kl_chk = compute_chunked_lm_head_loss(
        out_chunk["hidden_states"],
        m_chunk.lm_head.weight,
        labels,
        lm_head_bias=m_chunk.lm_head.bias,
        chunk_size=chunk_size,
        ignore_index=-100,
        teacher_hidden_states=t_hidden if teacher_mode == "hidden" else None,
        teacher_lm_head=teacher.get_output_embeddings() if teacher_mode == "hidden" else None,
        teacher_logits=t_logits_full if teacher_mode == "logits" else None,
        distill_alpha=0.5,
        distill_temp=2.0,
        distill_topk=distill_topk,
    )
    comb_chk.backward()

    assert torch.allclose(comb_chk, comb_ref, atol=1e-6, rtol=1e-6)
    assert torch.allclose(ce_chk, ce_ref, atol=1e-6, rtol=1e-6)
    assert torch.allclose(kl_chk, kl_ref, atol=1e-6, rtol=1e-6)

    # Verify BOTH hidden backbone weights AND tied embed_tokens.weight gradients match!
    for (name, p_ref), (_, p_chk) in zip(m_ref.named_parameters(), m_chunk.named_parameters()):
        assert p_ref.grad is not None and p_chk.grad is not None, f"Missing grad for {name}"
        assert torch.allclose(p_chk.grad, p_ref.grad, atol=1e-5, rtol=1e-5), (
            f"Grad mismatch on {name} (topk={distill_topk}, mode={teacher_mode}): "
            f"max_diff={(p_chk.grad - p_ref.grad).abs().max().item()}"
        )


def test_chunked_loss_all_ignored_labels_safe() -> None:
    torch.manual_seed(3)
    h = torch.randn(2, 12, 32, requires_grad=True)
    w = torch.randn(64, 32, requires_grad=True)
    labels = torch.full((2, 12), -100, dtype=torch.long)
    comb, ce, kl = compute_chunked_lm_head_loss(h, w, labels, chunk_size=5)
    assert comb.item() == 0.0 and ce.item() == 0.0 and kl.item() == 0.0
    comb.backward()
    assert h.grad is not None and h.grad.abs().max().item() == 0.0
    assert w.grad is not None and w.grad.abs().max().item() == 0.0


def test_trainer_hf_style_teacher_chunks_without_full_logits_and_fallback_works(
    tmp_path: Path,
) -> None:
    torch.manual_seed(42)
    cfg = _tiny_config(vocab_size=128, use_bitlinear=True)
    x = torch.randint(0, cfg.vocab_size, (2, 24), dtype=torch.long)
    y = torch.roll(x, shifts=-1, dims=-1)

    # 1. HF-style teacher: must use .model + chunked get_output_embeddings() and NEVER full forward()
    student_chunk = KerbalForCausalLM(cfg)
    student_full = copy.deepcopy(student_chunk)
    hf_teacher_chunk = _HFStyleMockTeacher(cfg.vocab_size, cfg.d_model)
    hf_teacher_full = copy.deepcopy(hf_teacher_chunk)

    pre_chunk = PretrainConfig(
        output_dir=str(tmp_path / "hf_chunk"),
        total_steps=2,
        max_steps=2,
        warmup_steps=1,
        decay_steps=1,
        batch_size=2,
        seq_len=24,
        lm_head_chunk_size=16,
        distill_alpha=0.5,
        distill_temp=2.0,
        distill_topk=16,
        log_interval=1,
        eval_interval=100,
        save_interval=100,
        device="cpu",
        mixed_precision="fp32",
    )
    pre_full = copy.deepcopy(pre_chunk)
    pre_full.output_dir = str(tmp_path / "hf_full")
    pre_full.lm_head_chunk_size = None

    t_chunk = KerbalTrainer(
        model=student_chunk,
        train_loader=_StaticBatchLoader(x, y),
        config=pre_chunk,
        teacher_model=hf_teacher_chunk,
    )
    t_full = KerbalTrainer(
        model=student_full,
        train_loader=_StaticBatchLoader(x, y),
        config=pre_full,
        teacher_model=hf_teacher_full,
    )

    sum_chunk = t_chunk.train()
    sum_full = t_full.train()

    assert hf_teacher_chunk.full_forward_called is False
    # 2 * 24 = 48 tokens split into chunk_size=16 -> 3 chunks per step * 2 steps = 6 chunk calls
    assert hf_teacher_chunk.chunk_head_calls == [16, 16, 16, 16, 16, 16]
    assert hf_teacher_full.full_forward_called is True
    assert sum_chunk["train_loss"] == pytest.approx(sum_full["train_loss"], abs=1e-5)

    for (name, p1), (_, p2) in zip(student_chunk.named_parameters(), student_full.named_parameters()):
        assert torch.allclose(p1, p2, atol=1e-5, rtol=1e-5), f"Trainer parity mismatch on {name}"

    # 2. Custom logits-only teacher fallback works cleanly with chunked student LM-head
    student_fb = KerbalForCausalLM(cfg)
    logits_teacher = _LogitsOnlyMockTeacher(cfg.vocab_size, cfg.d_model)
    pre_fb = copy.deepcopy(pre_chunk)
    pre_fb.output_dir = str(tmp_path / "logits_fb")
    t_fb = KerbalTrainer(
        model=student_fb,
        train_loader=_StaticBatchLoader(x, y),
        config=pre_fb,
        teacher_model=logits_teacher,
    )
    assert t_fb._teacher_mode == "logits"
    sum_fb = t_fb.train()
    assert sum_fb["steps_completed"] == 2
    assert sum_fb["train_loss"] is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for VRAM reduction test")
def test_chunked_lm_head_peak_vram_reduction_cuda() -> None:
    """Verify chunked CE + Top-K KL dramatically reduces peak VRAM on a large-vocab batch."""
    device = torch.device("cuda")
    torch.manual_seed(0)
    b, t, d, v = 1, 1024, 128, 151936  # Full FP32 logits = 1*1024*151936*4 = 593 MiB (+ bwd/teacher ~1.8 GiB)
    chunk_size = 128  # Chunk FP32 logits = 128*151936*4 = 74 MiB

    h_base = torch.randn(b, t, d, device=device, dtype=torch.bfloat16)
    t_h = torch.randn(b, t, d, device=device, dtype=torch.bfloat16)
    w_base = torch.randn(v, d, device=device, dtype=torch.float32) * 0.02
    t_head = nn.Linear(d, v, bias=False, device=device, dtype=torch.bfloat16)
    t_head.requires_grad_(False)
    labels = torch.randint(0, v, (b, t), device=device, dtype=torch.long)

    # Measure full-logits peak VRAM
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    base_mem = torch.cuda.memory_allocated(device)
    h1 = h_base.detach().clone().requires_grad_(True)
    w1 = w_base.detach().clone().requires_grad_(True)
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        with torch.no_grad():
            t_logits = t_head(t_h)
        s_logits = F.linear(h1, w1)
        loss_full, _, _ = compute_distillation_loss(
            s_logits, t_logits, labels, alpha=0.5, temperature=2.0, topk=64
        )
    loss_full.backward()
    peak_full = torch.cuda.max_memory_allocated(device) - base_mem
    del h1, w1, t_logits, s_logits, loss_full
    torch.cuda.empty_cache()

    # Measure chunked peak VRAM
    torch.cuda.reset_peak_memory_stats(device)
    base_mem_c = torch.cuda.memory_allocated(device)
    h2 = h_base.detach().clone().requires_grad_(True)
    w2 = w_base.detach().clone().requires_grad_(True)
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        loss_chunk, _, _ = compute_chunked_lm_head_loss(
            h2,
            w2,
            labels,
            chunk_size=chunk_size,
            teacher_hidden_states=t_h,
            teacher_lm_head=t_head,
            distill_alpha=0.5,
            distill_temp=2.0,
            distill_topk=64,
        )
    loss_chunk.backward()
    peak_chunk = torch.cuda.max_memory_allocated(device) - base_mem_c
    del h2, w2, loss_chunk
    torch.cuda.empty_cache()

    # Chunked peak VRAM delta must be less than 40% of full-logits peak VRAM delta
    assert peak_chunk < peak_full * 0.40, (
        f"Expected >60% peak VRAM reduction, got full={peak_full / (1024**2):.1f} MiB vs "
        f"chunked={peak_chunk / (1024**2):.1f} MiB"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for compile smoke test")
def test_compiled_student_doc_masking_and_compiled_teacher_cuda(tmp_path: Path) -> None:
    """Verify compiled student + PR #12 doc-boundary masking + chunked CE+KL + compiled teacher on CUDA."""
    torch.manual_seed(123)
    cfg = _tiny_config(vocab_size=256, eos_token_id=2, use_bitlinear=True)
    student_eager = KerbalForCausalLM(cfg).cuda().train()
    student_comp = copy.deepcopy(student_eager).cuda().train()

    teacher_eager = _HFStyleMockTeacher(cfg.vocab_size, cfg.d_model).cuda().eval()
    teacher_comp = copy.deepcopy(teacher_eager).cuda().eval()

    x = torch.randint(3, cfg.vocab_size, (2, 64), device="cuda", dtype=torch.long)
    x[0, 17] = 2
    x[0, 41] = 2
    x[1, 29] = 2
    y = torch.roll(x, shifts=-1, dims=-1)

    pre_eager = PretrainConfig(
        output_dir=str(tmp_path / "eager"),
        total_steps=2,
        max_steps=2,
        warmup_steps=1,
        decay_steps=1,
        batch_size=2,
        seq_len=64,
        lm_head_chunk_size=32,
        compile_model=False,
        compile_teacher=False,
        distill_alpha=0.5,
        distill_temp=2.0,
        distill_topk=16,
        log_interval=1,
        eval_interval=100,
        save_interval=100,
        device="cuda",
        mixed_precision="bf16",
    )
    pre_comp = copy.deepcopy(pre_eager)
    pre_comp.output_dir = str(tmp_path / "compiled")
    pre_comp.compile_model = True
    pre_comp.compile_teacher = True

    torch._dynamo.reset()
    try:
        tr_eager = KerbalTrainer(
            model=student_eager,
            train_loader=_StaticBatchLoader(x.cpu(), y.cpu()),
            config=pre_eager,
            teacher_model=teacher_eager,
        )
        tr_comp = KerbalTrainer(
            model=student_comp,
            train_loader=_StaticBatchLoader(x.cpu(), y.cpu()),
            config=pre_comp,
            teacher_model=teacher_comp,
        )

        sum_eager = tr_eager.train()
        sum_comp = tr_comp.train()
    finally:
        torch._dynamo.reset()

    assert sum_comp["steps_completed"] == 2
    assert teacher_comp.full_forward_called is False
    assert sum_comp["train_loss"] == pytest.approx(sum_eager["train_loss"], abs=5e-2)
