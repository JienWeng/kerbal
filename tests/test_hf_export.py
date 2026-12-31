"""Round-trip unit tests for Hugging Face trust_remote_code=True exporter."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from kerbal.config import ModelConfig
from kerbal.export import HFExportSummary, export_hf
from kerbal.infer.cli import main as cli_main
from kerbal.model.modeling_kerbal import KerbalForCausalLM
from kerbal.model.state import HybridCache
from kerbal.tokenizer.bpe32k import KerbalTokenizer


def _cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def _greedy_native_generate(
    model: KerbalForCausalLM,
    input_ids: torch.Tensor,
    max_new_tokens: int,
) -> torch.Tensor:
    """Reference greedy decoding using native KerbalForCausalLM + HybridCache."""
    cache = HybridCache.allocate(
        model.config,
        batch_size=input_ids.shape[0],
        max_seq_len=input_ids.shape[1] + max_new_tokens + 4,
        device=input_ids.device,
        dtype=torch.float32,
    )
    generated = input_ids.clone()
    with torch.no_grad():
        out = model(generated, cache=cache)
        next_tok = out["logits"][:, -1, :].argmax(dim=-1, keepdim=True)
        generated = torch.cat([generated, next_tok], dim=-1)
        for _ in range(max_new_tokens - 1):
            out = model(next_tok, cache=cache)
            next_tok = out["logits"][:, -1, :].argmax(dim=-1, keepdim=True)
            generated = torch.cat([generated, next_tok], dim=-1)
    return generated


def _assert_no_kerbal_or_tritcore_imports(py_path: Path) -> None:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                assert root not in ("kerbal", "tritcore"), f"Forbidden import {alias.name} in {py_path}"
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            root = node.module.split(".", 1)[0]
            assert root not in ("kerbal", "tritcore"), f"Forbidden import from {node.module} in {py_path}"


def _make_small_kerbal_tokenizer(tmp_path: Path) -> Path:
    corpus = [
        "<|bos|>def add(a, b):\n    return a + b\n<|eos|>",
        "<|user|>Hello Kerbal!<|eos|><|assistant|>Hi there!<|eos|>",
        "The quick brown fox jumps over the lazy dog 0123456789.",
    ] * 8
    tok = KerbalTokenizer.train_from_iterator(corpus, vocab_size=320, min_frequency=2)
    return tok.save(tmp_path / "kerbal_tok" / "tokenizer.json")


def _make_qwen_style_tokenizer_dir(tmp_path: Path) -> Path:
    tok_dir = tmp_path / "qwen3_tok"
    tok_dir.mkdir(parents=True, exist_ok=True)
    # Minimal valid tokenizer_config.json mirroring Qwen/Qwen3-4B-Base metadata.
    tok_cfg = {
        "tokenizer_class": "Qwen2TokenizerFast",
        "eos_token": "<|endoftext|>",
        "pad_token": "<|endoftext|>",
        "bos_token": None,
        "model_max_length": 32768,
        "added_tokens_decoder": {
            "151643": {
                "content": "<|endoftext|>",
                "lstrip": False,
                "normalized": False,
                "rstrip": False,
                "single_word": False,
                "special": True,
            }
        },
    }
    (tok_dir / "tokenizer_config.json").write_text(json.dumps(tok_cfg, indent=2), encoding="utf-8")
    (tok_dir / "special_tokens_map.json").write_text(
        json.dumps({"eos_token": "<|endoftext|>", "pad_token": "<|endoftext|>"}, indent=2),
        encoding="utf-8",
    )
    return tok_dir


def test_hf_export_roundtrip_32k_group128(tmp_path: Path) -> None:
    """Round-trip parity + generate() for vocab_size=32768, bitlinear_group_size=128."""
    torch.manual_seed(42)
    cfg = ModelConfig(
        name="kerbal-test-32k-g128",
        vocab_size=32768,
        eos_token_id=1,
        d_model=256,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        head_dim=64,
        deltanet_ratio=3,
        deltanet_chunk_size=16,
        ffn_hidden=512,
        max_seq_len=256,
        rope_theta=500000.0,
        rms_norm_eps=1e-6,
        tie_word_embeddings=True,
        use_bitlinear=True,
        bitlinear_group_size=128,
    )
    native = KerbalForCausalLM(cfg).eval()
    tok_json = _make_small_kerbal_tokenizer(tmp_path)

    out_dir = tmp_path / "hf_32k_g128"
    summary = export_hf(native, out_dir, dtype="fp32", tokenizer=tok_json)
    assert isinstance(summary, HFExportSummary)
    assert summary.vocab_size == 32768
    assert summary.bitlinear_group_size == 128
    assert summary.tie_word_embeddings is True
    assert "tokenizer.json" in summary.tokenizer_files
    assert "tokenizer_config.json" in summary.tokenizer_files

    for required in (
        "configuration_kerbal.py",
        "modeling_kerbal.py",
        "config.json",
        "generation_config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
    ):
        assert (out_dir / required).is_file(), f"Missing exported file: {required}"

    _assert_no_kerbal_or_tritcore_imports(out_dir / "configuration_kerbal.py")
    _assert_no_kerbal_or_tritcore_imports(out_dir / "modeling_kerbal.py")

    raw_cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert raw_cfg["model_type"] == "kerbal"
    assert raw_cfg["auto_map"] == {
        "AutoConfig": "configuration_kerbal.KerbalHFConfig",
        "AutoModelForCausalLM": "modeling_kerbal.KerbalHFForCausalLM",
    }
    assert raw_cfg["vocab_size"] == 32768
    assert raw_cfg["bitlinear_group_size"] == 128
    assert raw_cfg["deltanet_ratio"] == 3
    assert raw_cfg["rope_theta"] == 500000.0

    # Verify tied lm_head.weight is omitted from safetensors and properly re-tied on load.
    with safe_open(str(out_dir / "model.safetensors"), framework="pt") as sf:
        keys = set(sf.keys())
        assert "embed_tokens.weight" in keys
        assert "lm_head.weight" not in keys

    hf_cfg = AutoConfig.from_pretrained(str(out_dir), trust_remote_code=True)
    assert hf_cfg.model_type == "kerbal"
    assert hf_cfg.bitlinear_group_size == 128

    hf_model = AutoModelForCausalLM.from_pretrained(str(out_dir), trust_remote_code=True).eval()
    assert hf_model.lm_head.weight is hf_model.embed_tokens.weight

    # Exact forward logit parity against native KerbalForCausalLM.
    torch.manual_seed(1)
    input_ids = torch.randint(2, 1000, (1, 16), dtype=torch.long)
    with torch.no_grad():
        native_logits = native(input_ids)["logits"]
        hf_logits = hf_model(input_ids).logits

    max_abs_diff = float((native_logits - hf_logits).abs().max().item())
    cos = _cosine_sim(native_logits, hf_logits)
    assert max_abs_diff < 1e-4, f"max_abs_diff={max_abs_diff:.6e} >= 1e-4"
    assert cos > 0.99999, f"cosine={cos:.8f} <= 0.99999"

    # Verify .generate(max_new_tokens=8) runs cleanly and matches native greedy decode.
    prompt = torch.randint(2, 1000, (1, 10), dtype=torch.long)
    with torch.no_grad():
        hf_gen = hf_model.generate(
            prompt,
            max_new_tokens=8,
            do_sample=False,
            eos_token_id=None,
            pad_token_id=2,
        )
        native_gen = _greedy_native_generate(native, prompt, max_new_tokens=8)

    assert hf_gen.shape == (1, 18)
    assert torch.equal(hf_gen, native_gen), (
        f"Greedy generate mismatch:\n  hf:     {hf_gen.tolist()}\n  native: {native_gen.tolist()}"
    )

    # Verify exported Kerbal 32k BPE tokenizer loads cleanly via AutoTokenizer.
    hf_tok = AutoTokenizer.from_pretrained(str(out_dir))
    encoded = hf_tok.encode("def add(a, b):", add_special_tokens=False)
    assert len(encoded) > 0
    assert hf_tok.decode(encoded) == "def add(a, b):"


def test_hf_export_roundtrip_qwen151k_group256(tmp_path: Path) -> None:
    """Round-trip parity + generate() for vocab_size=151936, eos_token_id=151643, group_size=256."""
    torch.manual_seed(123)
    cfg = ModelConfig(
        name="kerbal-test-qwen151k-g256",
        vocab_size=151936,
        eos_token_id=151643,
        d_model=256,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        head_dim=64,
        deltanet_ratio=3,
        deltanet_chunk_size=16,
        ffn_hidden=512,
        max_seq_len=256,
        rope_theta=500000.0,
        rms_norm_eps=1e-6,
        tie_word_embeddings=True,
        use_bitlinear=True,
        bitlinear_group_size=256,
    )
    native = KerbalForCausalLM(cfg).eval()
    qwen_tok_dir = _make_qwen_style_tokenizer_dir(tmp_path)

    out_dir = tmp_path / "hf_151k_g256"
    summary = export_hf(native, out_dir, dtype="fp32", tokenizer=qwen_tok_dir)
    assert summary.vocab_size == 151936
    assert summary.eos_token_id == 151643
    assert summary.bitlinear_group_size == 256
    assert "tokenizer_config.json" in summary.tokenizer_files

    raw_cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert raw_cfg["vocab_size"] == 151936
    assert raw_cfg["eos_token_id"] == 151643
    assert raw_cfg["bitlinear_group_size"] == 256

    hf_model = AutoModelForCausalLM.from_pretrained(str(out_dir), trust_remote_code=True).eval()
    assert hf_model.config.vocab_size == 151936
    assert hf_model.config.eos_token_id == 151643
    assert hf_model.lm_head.weight is hf_model.embed_tokens.weight

    # Include an explicit Qwen <|endoftext|> (151643) boundary to verify EOS doc-isolation parity.
    torch.manual_seed(1)
    input_ids = torch.randint(0, 151000, (1, 18), dtype=torch.long)
    input_ids[0, 7] = 151643
    with torch.no_grad():
        native_logits = native(input_ids)["logits"]
        hf_logits = hf_model(input_ids).logits

    max_abs_diff = float((native_logits - hf_logits).abs().max().item())
    cos = _cosine_sim(native_logits, hf_logits)
    assert max_abs_diff < 1e-4, f"max_abs_diff={max_abs_diff:.6e} >= 1e-4"
    assert cos > 0.99999, f"cosine={cos:.8f} <= 0.99999"

    # Verify .generate(max_new_tokens=8) runs cleanly.
    prompt = torch.randint(0, 151000, (1, 8), dtype=torch.long)
    with torch.no_grad():
        hf_gen = hf_model.generate(
            prompt,
            max_new_tokens=8,
            do_sample=False,
            eos_token_id=None,
            pad_token_id=151643,
        )
        native_gen = _greedy_native_generate(native, prompt, max_new_tokens=8)

    assert hf_gen.shape == (1, 16)
    assert torch.equal(hf_gen, native_gen)


def test_hf_export_bf16_and_cli_checkpoint(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Verify BF16 safetensors export and `kerbal export-hf` CLI from a .pt checkpoint."""
    torch.manual_seed(7)
    cfg = ModelConfig(
        name="kerbal-cli-bf16",
        vocab_size=512,
        eos_token_id=1,
        d_model=256,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        head_dim=64,
        deltanet_ratio=3,
        deltanet_chunk_size=16,
        ffn_hidden=512,
        max_seq_len=128,
        tie_word_embeddings=True,
        use_bitlinear=True,
        bitlinear_group_size=128,
    )
    native = KerbalForCausalLM(cfg).eval()
    ckpt_path = tmp_path / "model.pt"
    torch.save({"model": native.state_dict(), "model_config": cfg.to_dict()}, ckpt_path)

    out_dir = tmp_path / "hf_bf16"
    rc = cli_main(
        [
            "export-hf",
            "--checkpoint",
            str(ckpt_path),
            "--output",
            str(out_dir),
            "--dtype",
            "bf16",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dtype"] == "bfloat16"
    assert payload["vocab_size"] == 512

    with safe_open(str(out_dir / "model.safetensors"), framework="pt") as sf:
        for k in list(sf.keys()):
            assert sf.get_tensor(k).dtype == torch.bfloat16

    hf_model = AutoModelForCausalLM.from_pretrained(str(out_dir), trust_remote_code=True).eval()
    input_ids = torch.randint(2, 500, (1, 12), dtype=torch.long)
    with torch.no_grad():
        native_logits = native(input_ids)["logits"]
        hf_logits = hf_model(input_ids).logits
    assert hf_logits.dtype == torch.bfloat16
    assert _cosine_sim(native_logits, hf_logits) > 0.99

    gen = hf_model.generate(input_ids[:, :6], max_new_tokens=6, do_sample=False, eos_token_id=None)
    assert gen.shape == (1, 12)


def test_hf_export_loads_with_zero_kerbal_dependency(tmp_path: Path) -> None:
    """Verify exported model loads and generates in a clean subprocess with kerbal blocked."""
    torch.manual_seed(99)
    cfg = ModelConfig(
        name="kerbal-zero-dep",
        vocab_size=256,
        eos_token_id=1,
        d_model=128,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        head_dim=32,
        deltanet_ratio=3,
        deltanet_chunk_size=8,
        ffn_hidden=256,
        max_seq_len=64,
        tie_word_embeddings=True,
        use_bitlinear=True,
        bitlinear_group_size=128,
    )
    native = KerbalForCausalLM(cfg).eval()
    out_dir = tmp_path / "hf_isolated"
    export_hf(native, out_dir, dtype="fp32")

    script = (
        "import sys, torch\n"
        "class _BlockKerbal:\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        root = fullname.split('.', 1)[0]\n"
        "        if root in ('kerbal', 'tritcore'):\n"
        "            raise ModuleNotFoundError(f'Blocked {fullname}')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockKerbal())\n"
        "from transformers import AutoModelForCausalLM\n"
        f"m = AutoModelForCausalLM.from_pretrained({str(out_dir)!r}, trust_remote_code=True).eval()\n"
        "x = torch.tensor([[3, 4, 5, 6]], dtype=torch.long)\n"
        "out = m.generate(x, max_new_tokens=4, do_sample=False, eos_token_id=None)\n"
        "assert out.shape == (1, 8), f'Unexpected shape {out.shape}'\n"
        "assert 'kerbal' not in sys.modules and 'tritcore' not in sys.modules\n"
        "print('OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Isolated load failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "OK" in proc.stdout
