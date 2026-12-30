"""Long-context HybridCache scaling and prefill+decode parity tests."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from kerbal.config import ModelConfig
from kerbal.model.modeling_kerbal import KerbalForCausalLM
from kerbal.model.state import HybridCache

REPO_ROOT = Path(__file__).resolve().parents[1]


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

    # With BitLinear INT8 STE, GEMM vs GEMV ~1e-7 noise can flip torch.round() by 1 LSB.
    tol = 1e-2 if use_bitlinear else 1e-4
    assert torch.allclose(full_logits, combined_logits, atol=tol, rtol=tol), (
        f"Prefill+decode max diff: {(full_logits - combined_logits).abs().max().item()}"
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


def test_multichunk_cached_prefill_matches_full_forward() -> None:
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
        use_bitlinear=True,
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
    assert torch.allclose(full_logits, split_logits, atol=1e-4, rtol=1e-4), (
        f"Multi-chunk prefill max diff: {(full_logits - split_logits).abs().max().item()}"
    )
