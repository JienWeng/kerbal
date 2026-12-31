"""Zero-leakage tests for cross-document <|eos|> boundary isolation."""

from __future__ import annotations

import pytest
import torch

from kerbal.config import ModelConfig
from kerbal.model.gated_deltanet import GatedDeltaNet
from kerbal.model.gqa_attention import GQAAttention
from kerbal.model.modeling_kerbal import KerbalForCausalLM, compute_doc_boundaries
from kerbal.model.state import HybridCache


def _available_devices() -> list[str]:
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    return devices


def _make_config(
    *,
    vocab_size: int = 256,
    eos_token_id: int | None = None,
    chunk_size: int = 16,
    use_bitlinear: bool = False,
) -> ModelConfig:
    return ModelConfig(
        name="test-doc-mask",
        vocab_size=vocab_size,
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
        eos_token_id=eos_token_id,
    )


@pytest.mark.parametrize("eos_id", [1, 151643])
def test_compute_doc_boundaries(eos_id: int) -> None:
    input_ids = torch.tensor(
        [
            [10, 20, eos_id, 30, 40, eos_id, 50],
            [eos_id, 11, 12, eos_id, eos_id, 13, 14],
        ],
        dtype=torch.long,
    )
    doc_ids, reset_mask = compute_doc_boundaries(input_ids, eos_id)

    expected_reset = torch.tensor(
        [
            [False, False, False, True, False, False, True],
            [False, True, False, False, True, True, False],
        ],
        dtype=torch.bool,
    )
    expected_doc_ids = torch.tensor(
        [
            [0, 0, 0, 1, 1, 1, 2],
            [0, 1, 1, 1, 2, 3, 3],
        ],
        dtype=torch.long,
    )
    assert torch.equal(reset_mask, expected_reset)
    assert torch.equal(doc_ids, expected_doc_ids)


def test_model_config_eos_token_id_roundtrip() -> None:
    cfg_default = _make_config()
    assert cfg_default.eos_token_id is None

    for eos_id, vocab in [(1, 32768), (151643, 151936)]:
        cfg = _make_config(vocab_size=vocab, eos_token_id=eos_id)
        restored = ModelConfig.from_dict(cfg.to_dict())
        assert restored.eos_token_id == eos_id

    with pytest.raises(ValueError, match="eos_token_id"):
        _make_config(eos_token_id=-1)


@pytest.mark.parametrize("device", _available_devices())
@pytest.mark.parametrize("use_triton_hook", [False, True])
def test_deltanet_chunked_vs_recurrent_parity_with_doc_ids(
    device: str,
    use_triton_hook: bool,
) -> None:
    if use_triton_hook and device != "cuda":
        pytest.skip("Triton scan only runs on CUDA")

    torch.manual_seed(101)
    cfg = _make_config(chunk_size=16, use_bitlinear=False)
    layer = GatedDeltaNet(cfg).to(device).eval()
    layer.use_triton_hook = use_triton_hook

    # Multiple document boundaries: mid-chunk, chunk-edge (16), and multiple in one chunk.
    b, t = 2, 37
    x = torch.randn(b, t, cfg.d_model, dtype=torch.float32, device=device)
    doc_ids = torch.zeros((b, t), dtype=torch.long, device=device)
    doc_ids[0, 7:] = 1
    doc_ids[0, 16:] = 2
    doc_ids[0, 20:] = 3
    doc_ids[1, 3:] = 1
    doc_ids[1, 11:] = 2
    doc_ids[1, 31:] = 3

    with torch.no_grad():
        out_chunked, state_chunked = layer.forward_chunked(x, chunk_size=16, doc_ids=doc_ids)
        out_rec, state_rec = layer.forward_recurrent(x, doc_ids=doc_ids)

    assert torch.isfinite(out_chunked).all()
    assert torch.isfinite(state_chunked).all()
    assert torch.allclose(out_chunked, out_rec, atol=1e-5, rtol=1e-5), (
        f"Chunked vs recurrent output diff: {(out_chunked - out_rec).abs().max().item()}"
    )
    assert torch.allclose(state_chunked, state_rec, atol=1e-5, rtol=1e-5), (
        f"Chunked vs recurrent state diff: {(state_chunked - state_rec).abs().max().item()}"
    )


@pytest.mark.parametrize("device", _available_devices())
@pytest.mark.parametrize("use_triton_hook", [False, True])
def test_deltanet_zero_leakage_forward_and_backward(
    device: str,
    use_triton_hook: bool,
) -> None:
    if use_triton_hook and device != "cuda":
        pytest.skip("Triton scan only runs on CUDA")

    torch.manual_seed(202)
    cfg = _make_config(chunk_size=16, use_bitlinear=False)
    layer = GatedDeltaNet(cfg).to(device).eval()
    layer.use_triton_hook = use_triton_hook

    # Mid-chunk boundary: Doc A + eos = 11 tokens, Doc B = 23 tokens (spans chunks 0, 1, 2).
    len_a = 11
    len_b = 23
    x_a1 = torch.randn(1, len_a, cfg.d_model, dtype=torch.float32, device=device)
    x_a2 = torch.randn(1, len_a, cfg.d_model, dtype=torch.float32, device=device) * 3.0 + 1.5
    x_b = torch.randn(1, len_b, cfg.d_model, dtype=torch.float32, device=device)

    doc_ids_concat = torch.cat(
        [
            torch.zeros((1, len_a), dtype=torch.long, device=device),
            torch.ones((1, len_b), dtype=torch.long, device=device),
        ],
        dim=1,
    )
    doc_ids_b = torch.zeros((1, len_b), dtype=torch.long, device=device)

    x_concat1 = torch.cat([x_a1, x_b], dim=1)
    x_concat2 = torch.cat([x_a2, x_b], dim=1)

    with torch.no_grad():
        out_c1, st_c1 = layer.forward_chunked(x_concat1, chunk_size=16, doc_ids=doc_ids_concat)
        out_c2, st_c2 = layer.forward_chunked(x_concat2, chunk_size=16, doc_ids=doc_ids_concat)
        out_b_only, st_b_only = layer.forward_chunked(x_b, chunk_size=16, doc_ids=doc_ids_b)

        out_r1, st_r1 = layer.forward_recurrent(x_concat1, doc_ids=doc_ids_concat)
        out_r_b, st_r_b = layer.forward_recurrent(x_b, doc_ids=doc_ids_b)

    # Exact 0.0 bit-for-bit isolation when Doc A changes (mid-chunk boundary!).
    assert (out_c1[:, len_a:] - out_c2[:, len_a:]).abs().max().item() == 0.0
    assert (st_c1 - st_c2).abs().max().item() == 0.0
    # Recurrent path is exact 0.0 even against standalone Doc B of different total length.
    assert (out_r1[:, len_a:] - out_r_b).abs().max().item() == 0.0
    assert (st_r1 - st_r_b).abs().max().item() == 0.0
    # Chunked path matches standalone Doc B within fp32 chunk-associativity precision.
    assert torch.allclose(out_c1[:, len_a:], out_b_only, atol=1e-5, rtol=1e-5)
    assert torch.allclose(st_c1, st_b_only, atol=1e-5, rtol=1e-5)

    # Backward gradient isolation: Doc B loss must have exact 0.0 gradient on Doc A
    # and exact 0.0 gradient change when Doc A is modified.
    layer.zero_grad(set_to_none=True)
    x_in1 = x_concat1.detach().clone().requires_grad_(True)
    out1, _ = layer.forward_chunked(x_in1, chunk_size=16, doc_ids=doc_ids_concat)
    loss1 = out1[:, len_a:].pow(2).sum()
    loss1.backward()
    assert x_in1.grad is not None
    assert x_in1.grad[:, :len_a].abs().max().item() == 0.0
    grad_b1 = x_in1.grad[:, len_a:].detach().clone()
    param_grads1 = {
        name: p.grad.detach().clone()
        for name, p in layer.named_parameters()
        if p.grad is not None
    }

    layer.zero_grad(set_to_none=True)
    x_in2 = x_concat2.detach().clone().requires_grad_(True)
    out2, _ = layer.forward_chunked(x_in2, chunk_size=16, doc_ids=doc_ids_concat)
    loss2 = out2[:, len_a:].pow(2).sum()
    loss2.backward()
    assert x_in2.grad is not None
    assert x_in2.grad[:, :len_a].abs().max().item() == 0.0
    assert (x_in2.grad[:, len_a:] - grad_b1).abs().max().item() == 0.0
    for name, p in layer.named_parameters():
        if name in param_grads1:
            assert p.grad is not None
            assert (p.grad - param_grads1[name]).abs().max().item() == 0.0, (
                f"DeltaNet param grad leakage in {name}"
            )


@pytest.mark.parametrize("device", _available_devices())
def test_gqa_attention_zero_leakage_and_cache_compat(device: str) -> None:
    torch.manual_seed(303)
    cfg = _make_config(use_bitlinear=False)
    attn = GQAAttention(cfg).to(device).eval()

    len_a = 11
    len_b = 17
    x_a1 = torch.randn(1, len_a, cfg.d_model, dtype=torch.float32, device=device)
    x_a2 = torch.randn(1, len_a, cfg.d_model, dtype=torch.float32, device=device) * 2.5 - 1.0
    x_b = torch.randn(1, len_b, cfg.d_model, dtype=torch.float32, device=device)

    doc_ids_concat = torch.cat(
        [
            torch.zeros((1, len_a), dtype=torch.long, device=device),
            torch.ones((1, len_b), dtype=torch.long, device=device),
        ],
        dim=1,
    )
    doc_ids_b = torch.zeros((1, len_b), dtype=torch.long, device=device)

    x_c1 = torch.cat([x_a1, x_b], dim=1)
    x_c2 = torch.cat([x_a2, x_b], dim=1)

    with torch.no_grad():
        out_c1 = attn(x_c1, doc_ids=doc_ids_concat)
        out_c2 = attn(x_c2, doc_ids=doc_ids_concat)
        out_b = attn(x_b, doc_ids=doc_ids_b)

    assert (out_c1[:, len_a:] - out_c2[:, len_a:]).abs().max().item() == 0.0
    assert torch.allclose(out_c1[:, len_a:], out_b, atol=1e-6, rtol=1e-6)

    # Backward gradient isolation.
    attn.zero_grad(set_to_none=True)
    x_in1 = x_c1.detach().clone().requires_grad_(True)
    attn(x_in1, doc_ids=doc_ids_concat)[:, len_a:].pow(2).sum().backward()
    assert x_in1.grad is not None
    assert x_in1.grad[:, :len_a].abs().max().item() == 0.0
    grad_b1 = x_in1.grad[:, len_a:].detach().clone()
    param_grads1 = {
        name: p.grad.detach().clone()
        for name, p in attn.named_parameters()
        if p.grad is not None
    }

    attn.zero_grad(set_to_none=True)
    x_in2 = x_c2.detach().clone().requires_grad_(True)
    attn(x_in2, doc_ids=doc_ids_concat)[:, len_a:].pow(2).sum().backward()
    assert x_in2.grad is not None
    assert x_in2.grad[:, :len_a].abs().max().item() == 0.0
    assert (x_in2.grad[:, len_a:] - grad_b1).abs().max().item() == 0.0
    for name, p in attn.named_parameters():
        if name in param_grads1:
            assert p.grad is not None
            assert (p.grad - param_grads1[name]).abs().max().item() == 0.0, (
                f"GQA param grad leakage in {name}"
            )

    # Cached decode path (doc_ids=None) remains intact and matches uncached forward.
    cache = HybridCache.allocate(cfg, batch_size=1, max_seq_len=64, dtype=torch.float32, device=device)
    with torch.no_grad():
        out_full = attn(x_b)
        step_outs = []
        for idx in range(len_b):
            step_outs.append(attn(x_b[:, idx : idx + 1, :], cache=cache, layer_idx=3))
            cache.advance(1)
        out_cached = torch.cat(step_outs, dim=1)
    assert torch.allclose(out_full, out_cached, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("device", _available_devices())
@pytest.mark.parametrize("eos_id,vocab_size", [(1, 256), (151643, 151936)])
@pytest.mark.parametrize("use_compile", [False, True])
def test_full_model_zero_leakage_eos_ids_and_compile(
    device: str,
    eos_id: int,
    vocab_size: int,
    use_compile: bool,
) -> None:
    torch.manual_seed(404 + eos_id)
    cfg = _make_config(
        vocab_size=vocab_size,
        eos_token_id=eos_id,
        chunk_size=16,
        use_bitlinear=False,
    )
    model = KerbalForCausalLM(cfg).to(device).eval()
    if use_compile:
        torch._dynamo.reset()
        run_model = torch.compile(model, fullgraph=True)
    else:
        run_model = model

    # Mid-chunk boundary: Doc A (10 tokens) + <|eos|> (1 token) = 11, Doc B = 18 tokens.
    doc_a1 = torch.tensor([[10, 11, 12, 13, 14, 15, 16, 17, 18, 19]], dtype=torch.long, device=device)
    doc_a2 = torch.tensor([[90, 91, 92, 93, 94, 95, 96, 97, 98, 99]], dtype=torch.long, device=device)
    eos_tok = torch.tensor([[eos_id]], dtype=torch.long, device=device)
    doc_b = torch.tensor(
        [[30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47]],
        dtype=torch.long,
        device=device,
    )
    start_b = doc_a1.shape[1] + 1
    concat1 = torch.cat([doc_a1, eos_tok, doc_b], dim=1)
    concat2 = torch.cat([doc_a2, eos_tok, doc_b], dim=1)

    try:
        with torch.no_grad():
            logits_c1 = run_model(concat1)["logits"][:, start_b:, :]
            logits_c2 = run_model(concat2)["logits"][:, start_b:, :]
            logits_b_standalone = run_model(doc_b)["logits"]

            # Contrast check: disabling reset_on_eos MUST allow cross-doc leakage.
            logits_no_reset_1 = model(concat1, reset_on_eos=False)["logits"][:, start_b:, :]
            logits_no_reset_2 = model(concat2, reset_on_eos=False)["logits"][:, start_b:, :]
    finally:
        if use_compile:
            torch._dynamo.reset()

    # Exact 0.0 bit-for-bit isolation at every token position of Doc B!
    assert (logits_c1 - logits_c2).abs().max().item() == 0.0
    # Matches standalone [Doc B] within fp32 GEMM/chunk-associativity precision.
    assert torch.allclose(logits_c1, logits_b_standalone, atol=1e-5, rtol=1e-5), (
        f"Standalone Doc B max diff: {(logits_c1 - logits_b_standalone).abs().max().item()}"
    )
    assert (logits_no_reset_1 - logits_no_reset_2).abs().max().item() > 1e-4


@pytest.mark.parametrize("device", _available_devices())
@pytest.mark.parametrize("eos_id,vocab_size", [(1, 256), (151643, 151936)])
@pytest.mark.parametrize("grad_ckpt", [False, True])
def test_full_model_backward_gradient_isolation(
    device: str,
    eos_id: int,
    vocab_size: int,
    grad_ckpt: bool,
) -> None:
    torch.manual_seed(505 + eos_id)
    # Test passing eos_token_id dynamically to forward() while config.eos_token_id is None.
    cfg = _make_config(
        vocab_size=vocab_size,
        eos_token_id=None,
        chunk_size=16,
        use_bitlinear=False,
    )
    model = KerbalForCausalLM(cfg).to(device).train()
    model.set_gradient_checkpointing(grad_ckpt)

    doc_a1 = torch.tensor([[10, 11, 12, 13, 14, 15, 16, 17, 18, 19]], dtype=torch.long, device=device)
    doc_a2 = torch.tensor([[90, 91, 92, 93, 94, 95, 96, 97, 98, 99]], dtype=torch.long, device=device)
    eos_tok = torch.tensor([[eos_id]], dtype=torch.long, device=device)
    doc_b = torch.tensor(
        [[30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47]],
        dtype=torch.long,
        device=device,
    )
    start_b = doc_a1.shape[1] + 1
    concat1 = torch.cat([doc_a1, eos_tok, doc_b], dim=1)
    concat2 = torch.cat([doc_a2, eos_tok, doc_b], dim=1)

    labels = torch.full_like(concat1, -100)
    labels[:, start_b:] = doc_b

    # Use CE loss on Doc B (excluding aux_l1_loss which averages sparsity over all tokens).
    model.zero_grad(set_to_none=True)
    out1 = model(concat1, labels=labels, eos_token_id=eos_id, reset_on_eos=True)
    ce1 = out1["loss"] - cfg.relu2_l1_weight * out1["aux_l1_loss"]
    ce1.backward()
    grads1 = {
        name: p.grad.detach().clone()
        for name, p in model.named_parameters()
        if p.grad is not None
    }

    model.zero_grad(set_to_none=True)
    out2 = model(concat2, labels=labels, eos_token_id=eos_id, reset_on_eos=True)
    ce2 = out2["loss"] - cfg.relu2_l1_weight * out2["aux_l1_loss"]
    ce2.backward()

    assert (ce1 - ce2).abs().item() == 0.0
    for name, p in model.named_parameters():
        if name in grads1:
            assert p.grad is not None
            assert (p.grad - grads1[name]).abs().max().item() == 0.0, (
                f"Full model param grad leakage in {name} (eos_id={eos_id}, ckpt={grad_ckpt})"
            )
