"""Comprehensive unit tests for Kerbal GGUF v3 (TQ1_0 / TQ2_0) exporter and CLI."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest
import torch

from kerbal.config import ModelConfig
from kerbal.export.gguf import (
    GGMLType,
    LlamaFileType,
    TokenType,
    dequantize_q4_k,
    dequantize_q8_0,
    export_gguf,
    pack_tq1_0,
    pack_tq2_0,
    quantize_bitlinear_for_gguf,
    quantize_q4_k,
    quantize_q8_0,
    read_gguf_header,
    unpack_tq1_0,
    unpack_tq2_0,
)
from kerbal.infer.cli import main as cli_main
from kerbal.model.modeling_kerbal import KerbalForCausalLM

# -----------------------------------------------------------------------------
# Direct scalar translations of upstream llama.cpp/ggml/src/ggml-quants.c
# -----------------------------------------------------------------------------


def _llama_cpp_dequantize_tq1_0_scalar(raw: bytes, k: int) -> np.ndarray:
    """Line-by-line scalar translation of ``dequantize_row_tq1_0`` in ggml-quants.c."""
    assert k % 256 == 0
    nb = k // 256
    pow3 = (1, 3, 9, 27, 81, 243)
    out = np.empty(k, dtype=np.float32)
    pos = 0
    for i in range(nb):
        blk = raw[i * 54 : (i + 1) * 54]
        qs = blk[0:48]
        qh = blk[48:52]
        d = float(np.frombuffer(blk[52:54], dtype="<f2")[0])
        for j in range(0, 32, 32):
            for n in range(5):
                for m in range(32):
                    q = (qs[j + m] * pow3[n]) & 0xFF
                    xi = (q * 3) >> 8
                    out[pos] = float(xi - 1) * d
                    pos += 1
        for j in range(32, 48, 16):
            for n in range(5):
                for m in range(16):
                    q = (qs[j + m] * pow3[n]) & 0xFF
                    xi = (q * 3) >> 8
                    out[pos] = float(xi - 1) * d
                    pos += 1
        for n in range(4):
            for j in range(4):
                q = (qh[j] * pow3[n]) & 0xFF
                xi = (q * 3) >> 8
                out[pos] = float(xi - 1) * d
                pos += 1
    return out


def _llama_cpp_dequantize_tq2_0_scalar(raw: bytes, k: int) -> np.ndarray:
    """Line-by-line scalar translation of ``dequantize_row_tq2_0`` in ggml-quants.c."""
    assert k % 256 == 0
    nb = k // 256
    out = np.empty(k, dtype=np.float32)
    pos = 0
    for i in range(nb):
        blk = raw[i * 66 : (i + 1) * 66]
        qs = blk[0:64]
        d = float(np.frombuffer(blk[64:66], dtype="<f2")[0])
        for j in range(0, 64, 32):
            for shift_idx in range(4):
                for m in range(32):
                    q = (qs[j + m] >> (shift_idx * 2)) & 3
                    out[pos] = float(q - 1) * d
                    pos += 1
    return out


def _llama_cpp_dequantize_q4_k_scalar(raw: bytes, k: int) -> np.ndarray:
    """Line-by-line scalar translation of ``dequantize_row_q4_K`` in ggml-quants.c."""
    assert k % 256 == 0
    nb = k // 256
    out = np.empty(k, dtype=np.float32)
    pos = 0
    for i in range(nb):
        blk = raw[i * 144 : (i + 1) * 144]
        d = float(np.frombuffer(blk[0:2], dtype="<f2")[0])
        dmin = float(np.frombuffer(blk[2:4], dtype="<f2")[0])
        sc_bytes = blk[4:16]
        qs = blk[16:144]

        def _get_scale_min_k4(j: int, sb: bytes = sc_bytes) -> tuple[int, int]:
            if j < 4:
                return sb[j] & 63, sb[j + 4] & 63
            return (
                (sb[j + 4] & 0xF) | ((sb[j - 4] >> 6) << 4),
                (sb[j + 4] >> 4) | ((sb[j] >> 6) << 4),
            )

        q_off = 0
        sub_idx = 0
        for _ in range(0, 256, 64):
            sc1, m1_q = _get_scale_min_k4(sub_idx)
            sc2, m2_q = _get_scale_min_k4(sub_idx + 1)
            d1, m1 = d * sc1, dmin * m1_q
            d2, m2 = d * sc2, dmin * m2_q
            for idx in range(32):
                out[pos] = d1 * (qs[q_off + idx] & 0xF) - m1
                pos += 1
            for idx in range(32):
                out[pos] = d2 * (qs[q_off + idx] >> 4) - m2
                pos += 1
            q_off += 32
            sub_idx += 2
    return out


# -----------------------------------------------------------------------------
# TQ1_0 and TQ2_0 exact packing / dequantization tests
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", ["tq1_0", "tq2_0"])
def test_tq_packing_exact_roundtrip_and_c_parity(fmt: str) -> None:
    rng = np.random.default_rng(42)
    n_blocks = 7
    w_q = rng.integers(-1, 2, size=(n_blocks, 256), dtype=np.int8)
    # Include edge-case all -1, all 0, all +1 blocks.
    w_q[0, :] = -1
    w_q[1, :] = 0
    w_q[2, :] = 1
    scales = np.array([0.125, 0.0, 1.5, 0.03125, 2.75, 0.0078125, 0.5], dtype=np.float32)

    if fmt == "tq1_0":
        raw = pack_tq1_0(w_q, scales)
        assert len(raw) == n_blocks * 54
        rec_vec = unpack_tq1_0(raw, (n_blocks, 256))
        rec_c = _llama_cpp_dequantize_tq1_0_scalar(raw, n_blocks * 256).reshape(n_blocks, 256)
    else:
        raw = pack_tq2_0(w_q, scales)
        assert len(raw) == n_blocks * 66
        rec_vec = unpack_tq2_0(raw, (n_blocks, 256))
        rec_c = _llama_cpp_dequantize_tq2_0_scalar(raw, n_blocks * 256).reshape(n_blocks, 256)

    expected_d = scales.astype(np.float16).astype(np.float32)[:, None]
    expected = w_q.astype(np.float32) * expected_d
    np.testing.assert_array_equal(rec_vec, rec_c)
    np.testing.assert_allclose(rec_vec, expected, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("fmt", ["tq1_0", "tq2_0"])
def test_tq_every_position_index_mapping(fmt: str) -> None:
    """Verify every single weight index 0..255 maps to the exact llama.cpp position."""
    scales = np.ones(256, dtype=np.float32)
    w_q = np.zeros((256, 256), dtype=np.int8)
    for pos in range(256):
        w_q[pos, pos] = 1 if (pos % 2 == 0) else -1

    if fmt == "tq1_0":
        raw = pack_tq1_0(w_q, scales)
        rec = _llama_cpp_dequantize_tq1_0_scalar(raw, 256 * 256).reshape(256, 256)
    else:
        raw = pack_tq2_0(w_q, scales)
        rec = _llama_cpp_dequantize_tq2_0_scalar(raw, 256 * 256).reshape(256, 256)

    np.testing.assert_array_equal(rec, w_q.astype(np.float32))


# -----------------------------------------------------------------------------
# BitLinear group_size=256 / None / 128 audit tests
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("weight_type", ["tq1_0", "tq2_0"])
@pytest.mark.parametrize("group_size", [256, None, 128])
def test_bitlinear_group_size_audit(weight_type: str, group_size: int | None) -> None:
    torch.manual_seed(123)
    w = torch.randn(32, 512, dtype=torch.float32) * 0.05
    raw, gtype, audit = quantize_bitlinear_for_gguf(
        w,
        name="blk.0.ffn_up.weight",
        weight_type=weight_type,  # type: ignore[arg-type]
        group_size=group_size,
    )
    expected_gtype = GGMLType.TQ1_0 if weight_type == "tq1_0" else GGMLType.TQ2_0
    assert gtype == expected_gtype
    assert audit.fallback_reason is None
    assert len(raw) == (32 * 512 // 256) * (54 if weight_type == "tq1_0" else 66)

    if group_size in (256, None):
        # Lossless up to FP32 -> FP16 scale cast.
        assert audit.cosine_sim > 0.999999
        assert audit.max_abs_err < 1e-4
    else:
        # group_size=128 -> best-fit 256-weight scale audit.
        assert audit.cosine_sim > 0.99
        assert audit.rmse >= 0.0
        assert audit.max_abs_err >= 0.0


def test_bitlinear_non_256_k_falls_back_to_f16() -> None:
    torch.manual_seed(7)
    w = torch.randn(16, 384, dtype=torch.float32) * 0.05
    raw, gtype, audit = quantize_bitlinear_for_gguf(
        w,
        name="blk.0.ffn_down.weight",
        weight_type="tq1_0",
        group_size=128,
    )
    assert gtype == GGMLType.F16
    assert len(raw) == 16 * 384 * 2
    assert audit.fallback_reason is not None and "256" in audit.fallback_reason
    assert audit.cosine_sim > 0.99999


# -----------------------------------------------------------------------------
# Q8_0 and Q4_K embedding quantization tests
# -----------------------------------------------------------------------------


def test_q8_0_roundtrip_and_accuracy() -> None:
    rng = np.random.default_rng(7)
    w = rng.normal(0.0, 0.05, size=(16, 256)).astype(np.float32)
    w[0, :] = 0.0  # zero-row edge case
    raw = quantize_q8_0(w)
    assert len(raw) == (16 * 256 // 32) * 34
    rec = dequantize_q8_0(raw, w.shape)
    assert np.all(rec[0] == 0.0)
    cos = float(np.dot(w.ravel(), rec.ravel()) / (np.linalg.norm(w) * np.linalg.norm(rec)))
    assert cos > 0.9999
    assert float(np.max(np.abs(w - rec))) < 5e-3


def test_q4_k_roundtrip_and_c_parity() -> None:
    rng = np.random.default_rng(19)
    w = rng.normal(0.0, 0.1, size=(8, 512)).astype(np.float32)
    w[0, :] = 0.0  # zero-row edge case
    raw = quantize_q4_k(w)
    assert len(raw) == (8 * 512 // 256) * 144
    rec_vec = dequantize_q4_k(raw, w.shape)
    rec_c = _llama_cpp_dequantize_q4_k_scalar(raw, w.size).reshape(w.shape)
    np.testing.assert_allclose(rec_vec, rec_c, rtol=0.0, atol=1e-7)
    assert np.all(rec_vec[0] == 0.0)
    cos = float(np.dot(w.ravel(), rec_vec.ravel()) / (np.linalg.norm(w) * np.linalg.norm(rec_vec)))
    assert cos > 0.99


# -----------------------------------------------------------------------------
# End-to-end synthetic Kerbal .pt -> .gguf export + tokenizer & CLI tests
# -----------------------------------------------------------------------------


def _write_mock_kerbal_32k_tokenizer(path: Path, vocab_size: int = 256) -> Path:
    specials = [
        {"id": 0, "content": "<|bos|>", "special": True},
        {"id": 1, "content": "<|eos|>", "special": True},
        {"id": 2, "content": "<|pad|>", "special": True},
        {"id": 3, "content": "<|user|>", "special": True},
        {"id": 4, "content": "<|assistant|>", "special": True},
        {"id": 5, "content": "<|system|>", "special": True},
    ]
    vocab = {s["content"]: s["id"] for s in specials}
    for i in range(len(specials), vocab_size):
        vocab[f"tok_{i}"] = i
    tok_json = {
        "version": "1.0",
        "added_tokens": specials,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "use_regex": True},
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": [["Ġ", "t"], ["Ġ", "a"], ["i", "n"]],
        },
    }
    path.write_text(json.dumps(tok_json), encoding="utf-8")
    return path


def _write_mock_qwen3_tokenizer(tok_dir: Path, base_vocab: int = 240) -> Path:
    tok_dir.mkdir(parents=True, exist_ok=True)
    vocab = {f"q_{i}": i for i in range(base_vocab)}
    added_tokens = [
        {"id": base_vocab, "content": "<|endoftext|>", "special": True},
        {"id": base_vocab + 1, "content": "<|im_start|>", "special": True},
        {"id": base_vocab + 2, "content": "<|im_end|>", "special": True},
    ]
    tok_json = {
        "version": "1.0",
        "added_tokens": added_tokens,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": "(?i:'s|'t)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}"},
                    "behavior": "Isolated",
                },
                {"type": "ByteLevel", "add_prefix_space": False, "use_regex": False},
            ],
        },
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": ["Ġ Ġ", "i n", "h e"],
        },
    }
    tok_cfg = {
        "tokenizer_class": "Qwen2Tokenizer",
        "bos_token": None,
        "eos_token": "<|endoftext|>",
        "pad_token": "<|endoftext|>",
        "chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}",
    }
    (tok_dir / "tokenizer.json").write_text(json.dumps(tok_json), encoding="utf-8")
    (tok_dir / "tokenizer_config.json").write_text(json.dumps(tok_cfg), encoding="utf-8")
    return tok_dir


def _make_tiny_config(*, vocab_size: int = 256, tie: bool = True, eos_id: int | None = 1) -> ModelConfig:
    return ModelConfig(
        name="kerbal-tiny-test",
        vocab_size=vocab_size,
        eos_token_id=eos_id,
        d_model=256,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        head_dim=64,
        deltanet_ratio=3,
        deltanet_chunk_size=16,
        ffn_hidden=512,
        max_seq_len=1024,
        rope_theta=500000.0,
        rms_norm_eps=1e-6,
        tie_word_embeddings=tie,
        use_bitlinear=True,
        bitlinear_group_size=128,
    )


@pytest.mark.parametrize("weight_type,expected_ftype", [("tq1_0", LlamaFileType.MOSTLY_TQ1_0), ("tq2_0", LlamaFileType.MOSTLY_TQ2_0), ("f16", LlamaFileType.MOSTLY_F16)])
@pytest.mark.parametrize("emb_type,expected_emb", [("q8_0", GGMLType.Q8_0), ("q4_k", GGMLType.Q4_K), ("f16", GGMLType.F16)])
def test_e2e_synthetic_kerbal_export_and_header_verify(
    tmp_path: Path,
    weight_type: str,
    expected_ftype: LlamaFileType,
    emb_type: str,
    expected_emb: GGMLType,
) -> None:
    torch.manual_seed(0)
    cfg = _make_tiny_config(vocab_size=256, tie=True, eos_id=1)
    model = KerbalForCausalLM(cfg)
    ckpt_path = tmp_path / "tiny.pt"
    torch.save({"model": model.state_dict(), "model_config": cfg.to_dict()}, ckpt_path)
    tok_path = _write_mock_kerbal_32k_tokenizer(tmp_path / "tokenizer.json", vocab_size=256)
    out_gguf = tmp_path / f"tiny-{weight_type}-{emb_type}.gguf"

    summary = export_gguf(
        ckpt_path,
        out_gguf,
        weight_type=weight_type,  # type: ignore[arg-type]
        emb_type=emb_type,  # type: ignore[arg-type]
        tokenizer=tok_path,
    )

    assert out_gguf.is_file()
    assert summary.total_bytes == out_gguf.stat().st_size
    assert summary.bitlinear_fallback_count == 0
    assert summary.tokenizer_vocab_size == 256

    hdr = read_gguf_header(out_gguf)
    assert hdr["version"] == 3
    assert hdr["alignment"] == 32
    assert hdr["data_offset"] % 32 == 0
    kv = hdr["kv"]

    assert kv["general.architecture"] == "kerbal"
    assert kv["general.name"] == "kerbal-tiny-test"
    assert kv["general.file_type"] == int(expected_ftype)
    assert kv["kerbal.block_count"] == 4
    assert kv["kerbal.embedding_length"] == 256
    assert kv["kerbal.context_length"] == 1024
    assert kv["kerbal.feed_forward_length"] == 512
    assert kv["kerbal.attention.head_count"] == 4
    assert kv["kerbal.attention.head_count_kv"] == 2
    assert kv["kerbal.attention.layer_norm_rms_epsilon"] == pytest.approx(1e-6)
    assert kv["kerbal.rope.freq_base"] == pytest.approx(500000.0)
    assert kv["kerbal.deltanet_ratio"] == 3
    assert kv["kerbal.deltanet_chunk_size"] == 16
    assert kv["kerbal.full_attention_interval"] == 4
    assert kv["kerbal.bitlinear_group_size"] == 128
    assert kv["kerbal.eos_token_id"] == 1

    # Tokenizer metadata checks (Kerbal 32k BPE format)
    assert kv["tokenizer.ggml.model"] == "gpt2"
    assert kv["tokenizer.ggml.pre"] == "gpt-2"
    assert len(kv["tokenizer.ggml.tokens"]) == 256
    assert kv["tokenizer.ggml.merges"] == ["Ġ t", "Ġ a", "i n"]
    assert kv["tokenizer.ggml.bos_token_id"] == 0
    assert kv["tokenizer.ggml.eos_token_id"] == 1
    assert kv["tokenizer.ggml.padding_token_id"] == 2
    assert kv["tokenizer.ggml.token_type"][0] == int(TokenType.CONTROL)
    assert kv["tokenizer.ggml.token_type"][6] == int(TokenType.NORMAL)

    # Tensor layout & alignment checks
    tensors = hdr["tensors"]
    # 2 top-level + 3*16 DeltaNet + 1*13 GQA = 63 tensors
    assert len(tensors) == 63
    assert "output.weight" not in tensors  # tied embeddings omitted
    assert tensors["token_embd.weight"]["ggml_type"] == expected_emb
    assert tensors["token_embd.weight"]["dims"] == [256, 256]
    assert tensors["output_norm.weight"]["ggml_type"] == GGMLType.F32

    # DeltaNet layer 0 tensors
    expected_wtype = {"tq1_0": GGMLType.TQ1_0, "tq2_0": GGMLType.TQ2_0, "f16": GGMLType.F16}[weight_type]
    assert tensors["blk.0.attn_q.weight"]["ggml_type"] == expected_wtype
    assert tensors["blk.0.attn_gate.weight"]["ggml_type"] == expected_wtype
    assert tensors["blk.0.ssm_alpha.weight"]["ggml_type"] == GGMLType.F32
    assert tensors["blk.0.ssm_alpha.bias"]["ggml_type"] == GGMLType.F32
    assert tensors["blk.0.ssm_beta.weight"]["ggml_type"] == GGMLType.F32
    assert tensors["blk.0.ssm_beta.bias"]["ggml_type"] == GGMLType.F32
    assert tensors["blk.0.ssm_norm.weight"]["ggml_type"] == GGMLType.F32
    assert tensors["blk.0.ssm_out.weight"]["ggml_type"] == expected_wtype

    # GQA layer 3 tensors
    assert tensors["blk.3.attn_q.weight"]["ggml_type"] == expected_wtype
    assert tensors["blk.3.attn_k.weight"]["dims"] == [256, 128]
    assert tensors["blk.3.attn_q_norm.weight"]["ggml_type"] == GGMLType.F32
    assert tensors["blk.3.attn_k_norm.weight"]["ggml_type"] == GGMLType.F32
    assert tensors["blk.3.attn_sub_norm.weight"]["ggml_type"] == GGMLType.F32
    assert tensors["blk.3.attn_output.weight"]["ggml_type"] == expected_wtype

    # Verify every tensor offset is strictly 32-byte aligned and within file bounds
    file_size = out_gguf.stat().st_size
    for name, info in tensors.items():
        assert info["offset"] % 32 == 0, f"{name} offset {info['offset']} not 32-byte aligned"
        assert hdr["data_offset"] + info["offset"] + info["nbytes"] <= file_size


def test_qwen3_style_tokenizer_and_untied_head_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    torch.manual_seed(11)
    # Vocab size (256) > tokenizer entries (243) -> padded with [PAD243..255] UNUSED
    cfg = _make_tiny_config(vocab_size=256, tie=False, eos_id=240)
    model = KerbalForCausalLM(cfg)
    ckpt_path = tmp_path / "qwen_style.pt"
    torch.save({"model": model.state_dict(), "model_config": cfg.to_dict()}, ckpt_path)
    tok_dir = _write_mock_qwen3_tokenizer(tmp_path / "qwen_tok", base_vocab=240)
    out_gguf = tmp_path / "qwen_style.gguf"

    rc = cli_main(
        [
            "export-gguf",
            "--checkpoint",
            str(ckpt_path),
            "--output",
            str(out_gguf),
            "--tokenizer",
            str(tok_dir),
            "--weight-type",
            "tq1_0",
            "--emb-type",
            "q8_0",
            "--json",
        ]
    )
    assert rc == 0
    captured = json.loads(capsys.readouterr().out)
    assert captured["tensor_count"] == 64  # +1 for untied output.weight

    hdr = read_gguf_header(out_gguf)
    kv = hdr["kv"]
    assert kv["tokenizer.ggml.pre"] == "qwen2"
    assert kv["tokenizer.ggml.eos_token_id"] == 240
    assert kv["tokenizer.ggml.padding_token_id"] == 240
    assert kv["tokenizer.ggml.merges"] == ["Ġ Ġ", "i n", "h e"]
    assert len(kv["tokenizer.ggml.tokens"]) == 256
    assert kv["tokenizer.ggml.tokens"][240] == "<|endoftext|>"
    assert kv["tokenizer.ggml.token_type"][240] == int(TokenType.CONTROL)
    assert kv["tokenizer.ggml.tokens"][255] == "[PAD255]"
    assert kv["tokenizer.ggml.token_type"][255] == int(TokenType.UNUSED)
    assert "tokenizer.chat_template" in kv
    assert "output.weight" in hdr["tensors"]

    # Verify raw binary file starts with GGUF v3 magic
    with out_gguf.open("rb") as f:
        magic, ver = struct.unpack("<4sI", f.read(8))
    assert magic == b"GGUF"
    assert ver == 3
