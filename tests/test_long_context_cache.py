"""Long-context HybridCache scaling and prefill+decode parity tests."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from kerbal.config import ModelConfig
from kerbal.model.modeling_kerbal import KerbalForCausalLM
from kerbal.model.state import HybridCache

REPO_ROOT = Path(__file__).resolve().parents[1]


def _assert_cached_logits_parity(
    full_logits: torch.Tensor,
    cached_logits: torch.Tensor,
    *,
    use_bitlinear: bool,
    label: str,
) -> None:
    """Assert full-sequence vs cached-execution logits parity.

    Without BitLinear INT8 activation quantization (``use_bitlinear=False``),
    chunked-WY vs recurrent DeltaNet and full vs KV-cached GQA are continuous
    and agree within FP32 precision (``atol=1e-4, rtol=1e-4``; typically <1e-5).

    With BitLinear INT8 STE (``use_bitlinear=True``), per-token AbsMax
    ``round(x / scale_x)`` is discontinuous at half-integers ``k + 0.5``.
    Benign ~1e-6 FP32 reduction-order differences between full-sequence GEMM
    and single-token GEMV (which also vary across CPU ISAs and BLAS thread
    counts) can cross a ``.5`` boundary, flipping 1 INT8 LSB that cascades
    through downstream layers into localized logit diffs of ~0.01-0.06.
    We therefore check bounded max error, tight mean error, and high per-token
    cosine similarity on the quantized path, while verifying strict ``1e-4``
    parity with quantization disabled.
    """
    assert torch.isfinite(full_logits).all(), f"{label}: non-finite full logits"
    assert torch.isfinite(cached_logits).all(), f"{label}: non-finite cached logits"

    diff = (full_logits - cached_logits).abs()
    max_diff = diff.max().item()
    if not use_bitlinear:
        assert torch.allclose(full_logits, cached_logits, atol=1e-4, rtol=1e-4), (
            f"{label} max diff: {max_diff}"
        )
        return

    mean_diff = diff.mean().item()
    vocab = full_logits.shape[-1]
    min_cos = (
        F.cosine_similarity(
            full_logits.reshape(-1, vocab),
            cached_logits.reshape(-1, vocab),
            dim=-1,
        )
        .min()
        .item()
    )
    assert max_diff < 1e-1, f"{label} max diff: {max_diff} (expected < 0.1)"
    assert mean_diff < 5e-3, f"{label} mean diff: {mean_diff} (expected < 5e-3)"
    assert min_cos > 0.98, f"{label} min token cosine similarity: {min_cos} (expected > 0.98)"


def test_hybrid_cache_memory_scaling_up_to_32k() -> None:
    cfg = ModelConfig.from_yaml(REPO_ROOT / "configs" / "nano_150m.yaml")
    c_1k = HybridCache.allocate(cfg, batch_size=1, max_seq_len=1024, dtype=torch.bfloat16)
    c_8k = HybridCache.allocate(cfg, batch_size=1, max_seq_len=8192, dtype=torch.bfloat16)
    c_32k = HybridCache.allocate(cfg, batch_size=1, max_seq_len=32768, dtype=torch.bfloat16)

    assert len(c_32k.deltanet_states) == 9
    assert len(c_32k.gqa_k_caches) == 3
    assert len(c_32k.gqa_v_caches) == 3

    # DeltaNet recurrent state is strictly O(1) in max_seq_len.
    assert c_1k.deltanet_memory_bytes() == c_8k.deltanet_memory_bytes()
    assert c_8k.deltanet_memory_bytes() == c_32k.deltanet_memory_bytes()

    # GQA KV cache scales linearly with max_seq_len.
    assert c_8k.gqa_memory_bytes() == 8 * c_1k.gqa_memory_bytes()
    assert c_32k.gqa_memory_bytes() == 32 * c_1k.gqa_memory_bytes()

    # Total equals sum.
    assert c_32k.memory_bytes() == c_32k.deltanet_memory_bytes() + c_32k.gqa_memory_bytes()

    # 3:1 hybrid keeps KV cache exactly 4x smaller than an all-GQA model.
    full_gqa_kv_bytes = (
        2 * cfg.n_layers * 1 * cfg.n_kv_heads * 32768 * cfg.head_dim * 2
    )
    assert full_gqa_kv_bytes == 4 * c_32k.gqa_memory_bytes()


@pytest.mark.parametrize("use_bitlinear", [False, True])
def test_prefill_and_decode_matches_full_forward(use_bitlinear: bool) -> None:
    torch.manual_seed(314)
    cfg = ModelConfig(
        name="hybrid-cache-test",
        vocab_size=256,
        d_model=128,
        n_layers=8,  # 6 DeltaNet + 2 GQA
        n_heads=4,
        n_kv_heads=2,
        head_dim=32,
        deltanet_ratio=3,
        deltanet_chunk_size=32,
        ffn_hidden=256,
        max_seq_len=256,
        use_bitlinear=use_bitlinear,
        bitlinear_group_size=64,
    )
    model = KerbalForCausalLM(cfg).eval()
    tokens = torch.randint(0, cfg.vocab_size, (2, 85))
    prefill_len = 70

    cache = HybridCache.allocate(cfg, batch_size=2, max_seq_len=256, dtype=torch.float32)
    dn_ptrs = {k: v.data_ptr() for k, v in cache.deltanet_states.items()}
    k_ptrs = {k: v.data_ptr() for k, v in cache.gqa_k_caches.items()}
    v_ptrs = {k: v.data_ptr() for k, v in cache.gqa_v_caches.items()}

    with torch.no_grad():
        full_logits = model(tokens)["logits"]

        prefill_out = model(tokens[:, :prefill_len], cache=cache)
        assert cache.seq_pos == prefill_len
        decode_logits = [prefill_out["logits"]]

        for pos in range(prefill_len, tokens.shape[1]):
            step_out = model(tokens[:, pos : pos + 1], cache=cache)
            decode_logits.append(step_out["logits"])
            assert cache.seq_pos == pos + 1

        combined_logits = torch.cat(decode_logits, dim=1)

    _assert_cached_logits_parity(
        full_logits,
        combined_logits,
        use_bitlinear=use_bitlinear,
        label="Prefill+decode",
    )

    # Buffers must remain allocated at identical addresses (CUDA-Graph safe in-place updates).
    assert {k: v.data_ptr() for k, v in cache.deltanet_states.items()} == dn_ptrs
    assert {k: v.data_ptr() for k, v in cache.gqa_k_caches.items()} == k_ptrs
    assert {k: v.data_ptr() for k, v in cache.gqa_v_caches.items()} == v_ptrs

    # Reset yields identical outputs on a second run.
    cache.reset()
    assert cache.seq_pos == 0
    assert int(cache.pos_tensor.item()) == 0
    with torch.no_grad():
        rerun_logits = model(tokens[:, :prefill_len], cache=cache)["logits"]
    assert torch.allclose(rerun_logits, prefill_out["logits"], atol=0.0, rtol=0.0)

    # Confirm any BitLinear diff > 1e-4 comes solely from INT8 boundary rounding:
    # disabling QAT on the same BitLinear model restores strict FP32 parity.
    if use_bitlinear:
        model.set_qat_enabled(False)
        cache.reset()
        with torch.no_grad():
            full_fp32 = model(tokens)["logits"]
            parts = [model(tokens[:, :prefill_len], cache=cache)["logits"]]
            for pos in range(prefill_len, tokens.shape[1]):
                parts.append(model(tokens[:, pos : pos + 1], cache=cache)["logits"])
            combined_fp32 = torch.cat(parts, dim=1)
        _assert_cached_logits_parity(
            full_fp32,
            combined_fp32,
            use_bitlinear=False,
            label="Prefill+decode (BitLinear QAT disabled)",
        )


@pytest.mark.parametrize("use_bitlinear", [False, True])
def test_multichunk_cached_prefill_matches_full_forward(use_bitlinear: bool) -> None:
    torch.manual_seed(2718)
    cfg = ModelConfig(
        name="hybrid-multichunk-test",
        vocab_size=256,
        d_model=64,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        deltanet_ratio=3,
        deltanet_chunk_size=16,
        ffn_hidden=128,
        max_seq_len=128,
        use_bitlinear=use_bitlinear,
        bitlinear_group_size=32,
    )
    model = KerbalForCausalLM(cfg).eval()
    tokens = torch.randint(0, cfg.vocab_size, (1, 55))
    cache = HybridCache.allocate(cfg, batch_size=1, max_seq_len=128, dtype=torch.float32)

    with torch.no_grad():
        full_logits = model(tokens)["logits"]
        out1 = model(tokens[:, :23], cache=cache)["logits"]
        out2 = model(tokens[:, 23:40], cache=cache)["logits"]
        out3 = model(tokens[:, 40:], cache=cache)["logits"]
        split_logits = torch.cat([out1, out2, out3], dim=1)

    assert cache.seq_pos == 55
    _assert_cached_logits_parity(
        full_logits,
        split_logits,
        use_bitlinear=use_bitlinear,
        label="Multi-chunk prefill",
    )

    if use_bitlinear:
        model.set_qat_enabled(False)
        cache.reset()
        with torch.no_grad():
            full_fp32 = model(tokens)["logits"]
            o1 = model(tokens[:, :23], cache=cache)["logits"]
            o2 = model(tokens[:, 23:40], cache=cache)["logits"]
            o3 = model(tokens[:, 40:], cache=cache)["logits"]
            split_fp32 = torch.cat([o1, o2, o3], dim=1)
        _assert_cached_logits_parity(
            full_fp32,
            split_fp32,
            use_bitlinear=False,
            label="Multi-chunk prefill (BitLinear QAT disabled)",
        )
