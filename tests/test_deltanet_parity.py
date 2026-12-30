"""Parity tests for GatedDeltaNet chunked WY vs exact O(1) recurrent execution."""

from __future__ import annotations

import pytest
import torch

from kerbal.config import ModelConfig
from kerbal.model.gated_deltanet import GatedDeltaNet
from kerbal.model.state import HybridCache


def _make_config(chunk_size: int = 32, use_bitlinear: bool = True) -> ModelConfig:
    return ModelConfig(
        name="test-dn",
        vocab_size=256,
        d_model=64,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        deltanet_ratio=3,
        deltanet_chunk_size=chunk_size,
        ffn_hidden=128,
        max_seq_len=256,
        use_bitlinear=use_bitlinear,
        bitlinear_group_size=16,
    )


@pytest.mark.parametrize("seq_len", [1, 17, 64, 131])
def test_chunked_matches_recurrent_fp32(seq_len: int) -> None:
    torch.manual_seed(123 + seq_len)
    cfg = _make_config(chunk_size=32, use_bitlinear=True)
    layer = GatedDeltaNet(cfg).eval()
    x = torch.randn(2, seq_len, cfg.d_model, dtype=torch.float32)

    with torch.no_grad():
        out_chunked, state_chunked = layer.forward_chunked(x, chunk_size=32)
        out_rec, state_rec = layer.forward_recurrent(x)

    assert torch.isfinite(out_chunked).all()
    assert torch.isfinite(state_chunked).all()
    assert torch.allclose(out_chunked, out_rec, atol=1e-5, rtol=1e-5), (
        f"Output max diff: {(out_chunked - out_rec).abs().max().item()}"
    )
    assert torch.allclose(state_chunked, state_rec, atol=1e-5, rtol=1e-5), (
        f"State max diff: {(state_chunked - state_rec).abs().max().item()}"
    )


@pytest.mark.parametrize("seq_len", [17, 64, 131])
@pytest.mark.parametrize("use_bitlinear", [False, True])
def test_chunked_matches_step_by_step_cache(seq_len: int, use_bitlinear: bool) -> None:
    torch.manual_seed(456 + seq_len)
    cfg = _make_config(chunk_size=64, use_bitlinear=use_bitlinear)
    layer = GatedDeltaNet(cfg).eval()
    cache = HybridCache.allocate(cfg, batch_size=2, max_seq_len=256, dtype=torch.float32)
    x = torch.randn(2, seq_len, cfg.d_model, dtype=torch.float32)

    with torch.no_grad():
        out_chunked, state_chunked = layer.forward_chunked(x, chunk_size=64)
        step_outs = []
        for t in range(seq_len):
            step_outs.append(layer.step(x[:, t : t + 1, :], cache, layer_idx=0))
        out_steps = torch.cat(step_outs, dim=1)
        state_steps = cache.get_deltanet_state(0)

    # Recurrent state matches within 1e-5 even with BitLinear QAT enabled.
    assert torch.allclose(state_chunked, state_steps, atol=1e-5, rtol=1e-5), (
        f"Step state max diff: {(state_chunked - state_steps).abs().max().item()}"
    )
    # With BitLinear INT8 STE, GEMM vs GEMV ~1e-7 noise can flip torch.round() by 1 LSB in o_proj.
    tol = 1e-2 if use_bitlinear else 1e-5
    assert torch.allclose(out_chunked, out_steps, atol=tol, rtol=tol), (
        f"Step output max diff: {(out_chunked - out_steps).abs().max().item()}"
    )


def test_continuation_with_nonzero_state() -> None:
    torch.manual_seed(789)
    cfg = _make_config(chunk_size=32, use_bitlinear=False)
    layer = GatedDeltaNet(cfg).eval()
    x = torch.randn(2, 131, cfg.d_model, dtype=torch.float32)

    with torch.no_grad():
        out_full, state_full = layer.forward_chunked(x, chunk_size=32)
        out_1, state_1 = layer.forward_chunked(x[:, :45, :], chunk_size=32)
        out_2, state_2 = layer.forward_chunked(x[:, 45:, :], state=state_1, chunk_size=32)
        out_split = torch.cat([out_1, out_2], dim=1)

    assert torch.allclose(out_full, out_split, atol=1e-5, rtol=1e-5), (
        f"Split output max diff: {(out_full - out_split).abs().max().item()}"
    )
    assert torch.allclose(state_full, state_2, atol=1e-5, rtol=1e-5), (
        f"Split state max diff: {(state_full - state_2).abs().max().item()}"
    )


def test_chunked_matches_recurrent_bf16() -> None:
    torch.manual_seed(1011)
    cfg = _make_config(chunk_size=16, use_bitlinear=True)
    layer = GatedDeltaNet(cfg).eval()
    x_bf16 = torch.randn(2, 37, cfg.d_model, dtype=torch.bfloat16)

    with torch.no_grad():
        out_chunked, state_chunked = layer.forward_chunked(x_bf16, chunk_size=16)
        out_rec, state_rec = layer.forward_recurrent(x_bf16)

    assert out_chunked.dtype == torch.bfloat16
    assert state_chunked.dtype == torch.bfloat16
    assert torch.allclose(out_chunked.float(), out_rec.float(), atol=1e-3, rtol=1e-3)
    assert torch.allclose(state_chunked.float(), state_rec.float(), atol=1e-3, rtol=1e-3)


def test_backward_gradient_parity_and_no_nans() -> None:
    torch.manual_seed(2025)
    cfg = _make_config(chunk_size=16, use_bitlinear=True)
    layer_c = GatedDeltaNet(cfg)
    layer_r = GatedDeltaNet(cfg)
    layer_r.load_state_dict(layer_c.state_dict())

    x_c = torch.randn(2, 35, cfg.d_model, dtype=torch.float32, requires_grad=True)
    x_r = x_c.detach().clone().requires_grad_(True)
    grad_target = torch.randn(2, 35, cfg.d_model, dtype=torch.float32)

    out_c, state_c = layer_c.forward_chunked(x_c, chunk_size=16)
    loss_c = (out_c * grad_target).sum() + 0.1 * state_c.pow(2).sum()
    loss_c.backward()

    out_r, state_r = layer_r.forward_recurrent(x_r)
    loss_r = (out_r * grad_target).sum() + 0.1 * state_r.pow(2).sum()
    loss_r.backward()

    assert torch.isfinite(x_c.grad).all()
    assert torch.allclose(x_c.grad, x_r.grad, atol=1e-4, rtol=1e-4), (
        f"Input grad max diff: {(x_c.grad - x_r.grad).abs().max().item()}"
    )

    for (name_c, p_c), (name_r, p_r) in zip(
        layer_c.named_parameters(), layer_r.named_parameters(), strict=True
    ):
        assert name_c == name_r
        assert p_c.grad is not None, f"Missing grad for {name_c}"
        assert torch.isfinite(p_c.grad).all(), f"Non-finite grad for {name_c}"
        assert p_c.grad.abs().sum().item() > 0.0, f"Zero grad for {name_c}"
        assert torch.allclose(p_c.grad, p_r.grad, atol=1e-4, rtol=1e-4), (
            f"Grad mismatch for {name_c}: {(p_c.grad - p_r.grad).abs().max().item()}"
        )
