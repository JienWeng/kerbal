"""Tests for tied embedding quantization (--emb-dtype bf16/int8/int4) in .bitbin export & load."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from kerbal.config import ModelConfig
from kerbal.infer.cli import main as cli_main
from kerbal.infer.engine import GenerationConfig, KerbalEngine
from kerbal.infer.exporter import (
    BitBinIntegrityError,
    dequantize_embedding_int4,
    dequantize_embedding_int8,
    export_bitbin,
    load_bitbin,
    load_model_from_bitbin,
    quantize_embedding_int4,
    quantize_embedding_int8,
    verify_bitbin,
)
from kerbal.model.modeling_kerbal import KerbalForCausalLM


def _small_cfg(*, vocab_size: int = 512, d_model: int = 128) -> ModelConfig:
    return ModelConfig(
        name="emb-quant-test",
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        head_dim=d_model // 4,
        deltanet_ratio=3,
        deltanet_chunk_size=32,
        ffn_hidden=d_model * 2,
        max_seq_len=256,
        tie_word_embeddings=True,
        use_bitlinear=True,
        bitlinear_group_size=64,
    )


@pytest.mark.parametrize("shape", [(64, 128), (33, 70), (17, 65)])
def test_quantize_dequantize_embedding_int8_and_int4_shapes(shape: tuple[int, int]) -> None:
    torch.manual_seed(42)
    w = torch.randn(shape, dtype=torch.float32) * 0.05
    # Include an all-zero row to verify zero-safe scaling.
    w[0].zero_()

    q8, s8 = quantize_embedding_int8(w)
    assert q8.dtype == torch.int8
    assert s8.dtype == torch.float16
    assert tuple(q8.shape) == shape
    assert tuple(s8.shape) == (shape[0], 1)
    assert int(q8.min().item()) >= -127 and int(q8.max().item()) <= 127

    w8 = dequantize_embedding_int8(q8, s8)
    assert tuple(w8.shape) == shape
    assert torch.all(w8[0] == 0.0)
    cos8 = F.cosine_similarity(w.reshape(1, -1), w8.reshape(1, -1)).item()
    assert cos8 > 0.9995

    q4, s4 = quantize_embedding_int4(w, group_size=64)
    assert q4.dtype == torch.uint8
    assert s4.dtype == torch.float16
    assert q4.shape[0] == shape[0]
    assert q4.shape[1] == (shape[1] + 1) // 2
    assert s4.shape == (shape[0], (shape[1] + 63) // 64)

    w4 = dequantize_embedding_int4(q4, s4, orig_shape=shape, group_size=64)
    assert tuple(w4.shape) == shape
    assert torch.all(w4[0] == 0.0)
    cos4 = F.cosine_similarity(w.reshape(1, -1), w4.reshape(1, -1)).item()
    assert cos4 > 0.985


def test_bitbin_emb_dtype_sizes_roundtrip_tamper_and_logit_similarity(tmp_path: Path) -> None:
    torch.manual_seed(7)
    cfg = _small_cfg(vocab_size=1024, d_model=128)
    model = KerbalForCausalLM(cfg).eval()

    paths: dict[str, Path] = {}
    headers = {}
    for emb_dtype in ("bf16", "int8", "int4"):
        p = tmp_path / f"model_{emb_dtype}.bitbin"
        hdr = export_bitbin(model, p, fmt="T5_160", dense_dtype="float16", emb_dtype=emb_dtype)
        verified = verify_bitbin(p)
        assert verified.sha256 == hdr.sha256
        assert verified.emb_dtype == emb_dtype
        assert verified.emb_group_size == (64 if emb_dtype == "int4" else None)
        paths[emb_dtype] = p
        headers[emb_dtype] = verified

    # Strict file size reduction: int4 < int8 < bf16
    size_bf16 = paths["bf16"].stat().st_size
    size_int8 = paths["int8"].stat().st_size
    size_int4 = paths["int4"].stat().st_size
    assert size_int4 < size_int8 < size_bf16, (
        f"Expected int4 ({size_int4}) < int8 ({size_int8}) < bf16 ({size_bf16})"
    )

    # Tamper detection on quantized embedding data and scale tensors specifically.
    for emb_dtype in ("int8", "int4"):
        hdr = headers[emb_dtype]
        raw = paths[emb_dtype].read_bytes()
        # Find the fixed header + JSON header offset to locate payload start.
        header_len = int.from_bytes(raw[12:20], "little")
        payload_start = 28 + header_len

        emb_entries = [t for t in hdr.tensors if ".__emb_q__" in t["name"] or ".__emb_scales__" in t["name"]]
        assert len(emb_entries) == 2
        for entry in emb_entries:
            tampered = bytearray(raw)
            byte_pos = payload_start + int(entry["offset"]) + (int(entry["length"]) // 2)
            tampered[byte_pos] ^= 0x55
            bad_path = tmp_path / f"tampered_{emb_dtype}_{entry['id']}.bitbin"
            bad_path.write_bytes(bytes(tampered))
            with pytest.raises(BitBinIntegrityError):
                verify_bitbin(bad_path)
            with pytest.raises(BitBinIntegrityError):
                load_bitbin(bad_path)

    # Load all three variants and check tied weights + embedding & logit similarity vs bf16 baseline.
    prompt = torch.randint(0, cfg.vocab_size, (2, 16), dtype=torch.long)
    logits_by_dtype: dict[str, torch.Tensor] = {}
    embs_by_dtype: dict[str, torch.Tensor] = {}
    for emb_dtype in ("bf16", "int8", "int4"):
        loaded_model, bundle = load_model_from_bitbin(
            paths[emb_dtype],
            runtime_format="BP2_200",
            device="cpu",
            verify=True,
        )
        assert bundle["header"].emb_dtype == emb_dtype
        assert loaded_model.lm_head.weight is loaded_model.embed_tokens.weight
        embs_by_dtype[emb_dtype] = loaded_model.embed_tokens.weight.detach().float()
        with torch.no_grad():
            logits = loaded_model(prompt)["logits"].float()
        assert torch.isfinite(logits).all()
        logits_by_dtype[emb_dtype] = logits

    base_emb = embs_by_dtype["bf16"]
    for emb_dtype, min_emb_cos in (("int8", 0.9995), ("int4", 0.985)):
        emb_cos = F.cosine_similarity(base_emb.reshape(1, -1), embs_by_dtype[emb_dtype].reshape(1, -1)).item()
        assert emb_cos > min_emb_cos, f"{emb_dtype} embedding cosine similarity {emb_cos:.6f} <= {min_emb_cos}"

    base = logits_by_dtype["bf16"]
    cos_by_dtype: dict[str, float] = {}
    for emb_dtype, min_cos, max_mean_diff in (("int8", 0.99, 0.05), ("int4", 0.70, 0.20)):
        cand = logits_by_dtype[emb_dtype]
        cos = F.cosine_similarity(base.reshape(1, -1), cand.reshape(1, -1)).item()
        max_diff = (base - cand).abs().max().item()
        mean_diff = (base - cand).abs().mean().item()
        cos_by_dtype[emb_dtype] = cos
        assert cos > min_cos, (
            f"{emb_dtype} logit cosine similarity {cos:.6f} <= {min_cos} "
            f"(max_diff={max_diff:.5f}, mean_diff={mean_diff:.5f})"
        )
        assert mean_diff < max_mean_diff, (
            f"{emb_dtype} logit mean_diff {mean_diff:.5f} >= {max_mean_diff} (max_diff={max_diff:.5f})"
        )
    assert cos_by_dtype["int8"] > cos_by_dtype["int4"]


def test_bitbin_backward_compat_omitted_emb_dtype_respects_dense_dtype(tmp_path: Path) -> None:
    torch.manual_seed(3)
    cfg = _small_cfg(vocab_size=256, d_model=64)
    model = KerbalForCausalLM(cfg).eval()
    out_path = tmp_path / "legacy_fp32.bitbin"

    hdr = export_bitbin(model, out_path, fmt="T5_160", dense_dtype="float32")
    assert hdr.emb_dtype == "float32"
    assert hdr.emb_group_size is None
    emb_entries = [t for t in hdr.tensors if t["name"].endswith("embed_tokens.weight")]
    assert len(emb_entries) == 1
    assert emb_entries[0]["dtype"] == "float32"


@pytest.mark.parametrize("emb_dtype", ["bf16", "int8", "int4"])
def test_cli_kerbal_export_emb_dtype(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    emb_dtype: str,
) -> None:
    torch.manual_seed(11)
    cfg = _small_cfg(vocab_size=256, d_model=64)
    model = KerbalForCausalLM(cfg).eval()
    ckpt_path = tmp_path / "ckpt.pt"
    torch.save({"model": model.state_dict(), "model_config": cfg.to_dict()}, ckpt_path)

    out_path = tmp_path / f"cli_{emb_dtype}.bitbin"
    rc = cli_main(
        [
            "export",
            "--checkpoint",
            str(ckpt_path),
            "--output",
            str(out_path),
            "--format",
            "T5_160",
            "--emb-dtype",
            emb_dtype,
            "--verify",
        ]
    )
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["emb_dtype"] == emb_dtype
    assert report["emb_group_size"] == (64 if emb_dtype == "int4" else None)

    engine = KerbalEngine.from_bitbin(out_path, runtime_format="BP2_200", device="cpu", use_cuda_graph=False)
    prompt = torch.randint(0, cfg.vocab_size, (1, 8), dtype=torch.long)
    out = engine.generate(prompt, gen_config=GenerationConfig(max_new_tokens=4, temperature=0.0, use_cuda_graph=False))
    assert out.shape == (1, 12)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for CUDA Graph decode test")
@pytest.mark.parametrize("emb_dtype", ["bf16", "int8", "int4"])
def test_cuda_graph_decode_with_quantized_embeddings(tmp_path: Path, emb_dtype: str) -> None:
    device = torch.device("cuda")
    torch.manual_seed(13)
    cfg = _small_cfg(vocab_size=512, d_model=128)
    model = KerbalForCausalLM(cfg).to(device).eval()

    bitbin_path = tmp_path / f"cg_{emb_dtype}.bitbin"
    export_bitbin(model, bitbin_path, fmt="T5_160", dense_dtype="float16", emb_dtype=emb_dtype)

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

    assert engine_cg.model.lm_head.weight is engine_cg.model.embed_tokens.weight
    prompt = torch.randint(0, cfg.vocab_size, (1, 20), device=device, dtype=torch.long)
    gen_cg = engine_cg.generate(prompt, gen_config=GenerationConfig(max_new_tokens=16, temperature=0.0, use_cuda_graph=True))
    assert engine_cg.used_cuda_graph is True, (
        f"CUDA Graph fallback for emb_dtype={emb_dtype}: {engine_cg._cuda_graph_fallback_reason!r}"
    )
    assert engine_cg._cuda_graph_fallback_reason is None

    gen_eager = engine_eager.generate(
        prompt, gen_config=GenerationConfig(max_new_tokens=16, temperature=0.0, use_cuda_graph=False)
    )
    assert engine_eager.used_cuda_graph is False
    assert torch.equal(gen_cg, gen_eager), (
        f"CUDA Graph vs eager cached mismatch for emb_dtype={emb_dtype}: "
        f"{gen_cg[0, 20:].tolist()} vs {gen_eager[0, 20:].tolist()}"
    )
