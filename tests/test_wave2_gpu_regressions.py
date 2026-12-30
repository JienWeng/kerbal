"""Wave 2 GPU regression tests: BF16 HybridCache SDPA dtype parity, CUDA Graph capture, and presets."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from kerbal.config import ModelConfig, load_config, resolve_config_path
from kerbal.infer.engine import GenerationConfig, KerbalEngine
from kerbal.infer.exporter import export_bitbin, load_model_from_bitbin
from kerbal.model.modeling_kerbal import KerbalForCausalLM
from kerbal.model.state import HybridCache


def _tiny_cfg(*, group_size: int | None = 64) -> ModelConfig:
    return ModelConfig(
        name="wave2-regression-tiny",
        vocab_size=256,
        d_model=128,
        n_layers=4,  # 3 DeltaNet + 1 GQA
        n_heads=4,
        n_kv_heads=2,
        head_dim=32,
        deltanet_ratio=3,
        deltanet_chunk_size=32,
        ffn_hidden=256,
        max_seq_len=256,
        use_bitlinear=True,
        bitlinear_group_size=group_size,
    )


def test_config_preset_shorthand_resolution() -> None:
    for shorthand, expected_name in [
        ("nano-150m", "nano-150m"),
        ("nano_150m", "nano-150m"),
        ("mini-500m", "mini-500m"),
        ("base-1.5b", "base-1.5b"),
    ]:
        resolved = resolve_config_path(shorthand)
        assert resolved.is_file(), f"Expected preset {shorthand!r} to resolve to an existing YAML"
        model_cfg, _train_cfg, _infer_cfg = load_config(shorthand)
        assert model_cfg.name == expected_name
        assert ModelConfig.from_yaml(shorthand).name == expected_name


@pytest.mark.parametrize("static_mask_mode", [False, True])
def test_packed_bitlinear_with_bf16_hybrid_cache_sdpa_dtype_parity(
    tmp_path: Path,
    static_mask_mode: bool,
) -> None:
    """Regression: PackedTernaryLinear outputs FP32 while HybridCache stores BF16 KV."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda" and not torch.cuda.is_bf16_supported():
        pytest.skip("CUDA device does not support bfloat16")

    torch.manual_seed(17)
    cfg = _tiny_cfg(group_size=64)
    src_model = KerbalForCausalLM(cfg).to(device).eval()
    bitbin_path = tmp_path / "packed_bf16_cache.bitbin"
    export_bitbin(src_model, bitbin_path, fmt="T5_160", dense_dtype="float32")

    packed_model, _ = load_model_from_bitbin(
        bitbin_path,
        runtime_format="BP2_200",
        device=device,
        verify=True,
    )
    packed_model.eval()

    prompt = torch.randint(0, cfg.vocab_size, (1, 20), device=device, dtype=torch.long)
    step_tok = torch.randint(0, cfg.vocab_size, (1, 1), device=device, dtype=torch.long)

    cache_fp32 = HybridCache.allocate(cfg, batch_size=1, max_seq_len=64, device=device, dtype=torch.float32)
    cache_bf16 = HybridCache.allocate(cfg, batch_size=1, max_seq_len=64, device=device, dtype=torch.bfloat16)
    cache_fp32.static_mask_mode = static_mask_mode
    cache_bf16.static_mask_mode = static_mask_mode

    with torch.no_grad():
        prefill_fp32 = packed_model(prompt, cache=cache_fp32)["logits"]
        prefill_bf16 = packed_model(prompt, cache=cache_bf16)["logits"]
        step_fp32 = packed_model(step_tok, cache=cache_fp32)["logits"]
        step_bf16 = packed_model(step_tok, cache=cache_bf16)["logits"]

    assert torch.isfinite(prefill_bf16).all()
    assert torch.isfinite(step_bf16).all()
    assert torch.allclose(prefill_bf16.float(), prefill_fp32.float(), atol=5e-2, rtol=5e-2)
    assert torch.allclose(step_bf16.float(), step_fp32.float(), atol=5e-2, rtol=5e-2)
    assert torch.equal(prefill_bf16[:, -1, :].argmax(dim=-1), prefill_fp32[:, -1, :].argmax(dim=-1))
    assert torch.equal(step_bf16[:, -1, :].argmax(dim=-1), step_fp32[:, -1, :].argmax(dim=-1))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for CUDA Graph decode test")
@pytest.mark.parametrize("group_size", [64, None])
def test_cuda_graph_bitbin_decode_no_fallback_and_exact_eager_parity(
    tmp_path: Path,
    group_size: int | None,
) -> None:
    """Regression: CUDA Graph capture succeeds without fallback and matches eager packed decode."""
    device = torch.device("cuda")
    torch.manual_seed(0)
    cfg = _tiny_cfg(group_size=group_size)
    model = KerbalForCausalLM(cfg).to(device).eval()

    bitbin_path = tmp_path / f"cuda_graph_gs_{group_size}.bitbin"
    export_bitbin(model, bitbin_path, fmt="T5_160", dense_dtype="float32")

    engine_cg = KerbalEngine.from_bitbin(
        bitbin_path,
        runtime_format="BP2_200",
        device=device,
        use_cuda_graph=True,
    )
    engine_eager = KerbalEngine.from_bitbin(
        bitbin_path,
        runtime_format="BP2_200",
        device=device,
        use_cuda_graph=False,
    )
    prompt = torch.randint(0, cfg.vocab_size, (1, 24), device=device, dtype=torch.long)
    gen_cfg_cg = GenerationConfig(max_new_tokens=16, temperature=0.0, use_cuda_graph=True)
    gen_cfg_eager = GenerationConfig(max_new_tokens=16, temperature=0.0, use_cuda_graph=False)

    gen_ids = engine_cg.generate(prompt, gen_config=gen_cfg_cg)
    assert engine_cg.used_cuda_graph is True, (
        f"Expected CUDA Graph capture to succeed without fallback, "
        f"got fallback={engine_cg._cuda_graph_fallback_reason!r}"
    )
    assert engine_cg._cuda_graph_fallback_reason is None

    # Exact parity vs eager cached decode (same BF16 HybridCache dtype).
    eager_cached_ids = engine_eager.generate(prompt, gen_config=gen_cfg_eager)
    assert engine_eager.used_cuda_graph is False
    assert torch.equal(gen_ids, eager_cached_ids), (
        f"CUDA-Graph decode diverged from eager cached decode: "
        f"graph={gen_ids[0, 24:].tolist()} vs eager_cached={eager_cached_ids[0, 24:].tolist()}"
    )

    # Exact parity vs stateless FP32 eager packed decode (matching colab_wave2_verify.py).
    if group_size is None:
        engine_cg.dtype = torch.float32
        engine_cg._graph = None
        gen_ids_for_stateless = engine_cg.generate(prompt, gen_config=gen_cfg_cg)
        assert engine_cg.used_cuda_graph is True
    else:
        gen_ids_for_stateless = gen_ids

    eager_ids = prompt.clone()
    with torch.no_grad():
        for _ in range(16):
            logits = engine_cg.model(eager_ids)["logits"]
            eager_ids = torch.cat(
                [eager_ids, logits[:, -1, :].argmax(dim=-1, keepdim=True)],
                dim=-1,
            )

    assert torch.equal(gen_ids_for_stateless, eager_ids), (
        f"CUDA-Graph decode diverged from stateless eager packed decode: "
        f"graph={gen_ids_for_stateless[0, 24:].tolist()} vs eager={eager_ids[0, 24:].tolist()}"
    )
