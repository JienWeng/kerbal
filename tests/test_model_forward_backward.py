"""End-to-end forward/backward, config, packing, and tokenizer tests for Kerbal."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from kerbal.config import ModelConfig, load_config
from kerbal.model.modeling_kerbal import KerbalForCausalLM
from kerbal.model.sparse_ffn import HAS_TRITCORE, KerbalBitLinear, _bitlinear_ste_fallback
from kerbal.tokenizer.bpe32k import HAS_TOKENIZERS, SPECIAL_TOKENS, KerbalTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]


def _tiny_config(tie_word_embeddings: bool = True) -> ModelConfig:
    return ModelConfig(
        name="tiny-test",
        vocab_size=256,
        d_model=128,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        head_dim=32,
        deltanet_ratio=3,
        deltanet_chunk_size=16,
        ffn_hidden=256,
        max_seq_len=256,
        tie_word_embeddings=tie_word_embeddings,
        use_bitlinear=True,
        bitlinear_group_size=64,
        relu2_l1_weight=1e-5,
    )


@pytest.mark.parametrize(
    (
        "filename",
        "expected_name",
        "expected_layers",
        "expected_dn",
        "expected_gqa",
        "expected_vocab_size",
        "expected_eos_token_id",
        "expected_data_mix",
    ),
    [
        (
            "nano_150m.yaml",
            "nano-150m",
            12,
            9,
            3,
            32768,
            None,
            {"starcoder2": 0.50, "fineweb_edu": 0.35, "finemath": 0.15},
        ),
        (
            "mini_500m.yaml",
            "mini-500m",
            20,
            15,
            5,
            151936,
            151643,
            {
                "opc_code": 0.30,
                "fineweb_edu": 0.25,
                "dclm": 0.15,
                "cosmopedia_v2": 0.15,
                "finemath": 0.10,
                "wikipedia": 0.05,
            },
        ),
        (
            "base_1_5b.yaml",
            "base-1.5b",
            24,
            18,
            6,
            32768,
            None,
            {"starcoder2": 0.50, "fineweb_edu": 0.35, "finemath": 0.15},
        ),
    ],
)
def test_yaml_presets_load_and_validate(
    filename: str,
    expected_name: str,
    expected_layers: int,
    expected_dn: int,
    expected_gqa: int,
    expected_vocab_size: int,
    expected_eos_token_id: int | None,
    expected_data_mix: dict[str, float],
) -> None:
    path = REPO_ROOT / "configs" / filename
    m_cfg, t_cfg, i_cfg = load_config(path)
    m_cfg_only = ModelConfig.from_yaml(path)

    assert m_cfg == m_cfg_only
    assert m_cfg.name == expected_name
    assert m_cfg.n_layers == expected_layers
    assert m_cfg.ffn_hidden % 64 == 0
    assert m_cfg.n_heads * m_cfg.head_dim == m_cfg.d_model
    assert m_cfg.vocab_size == expected_vocab_size
    assert m_cfg.eos_token_id == expected_eos_token_id
    ltypes = m_cfg.layer_types()
    assert ltypes.count("deltanet") == expected_dn
    assert ltypes.count("gqa") == expected_gqa

    assert t_cfg.data_mix == expected_data_mix
    assert isinstance(t_cfg.relu2_l1_weight, float)
    assert isinstance(t_cfg.muon_lr, float)
    assert i_cfg.pack_format == "T5_160"
    assert i_cfg.runtime_format == "BP2_200"


def test_full_model_forward_backward_and_telemetry() -> None:
    torch.manual_seed(42)
    cfg = _tiny_config(tie_word_embeddings=True)
    model = KerbalForCausalLM(cfg)
    input_ids = torch.randint(0, cfg.vocab_size, (2, 33))

    out = model(input_ids, labels=input_ids, return_aux=True)
    assert set(out.keys()) >= {"logits", "loss", "aux_l1_loss", "sparsity", "cache"}
    assert out["logits"].shape == (2, 33, cfg.vocab_size)
    assert torch.isfinite(out["loss"])
    assert torch.isfinite(out["aux_l1_loss"])
    assert out["aux_l1_loss"].item() > 0.0
    sparsity_val = out["sparsity"].item()
    assert 0.0 < sparsity_val < 1.0

    # 3 DeltaNet * 5 + 1 GQA * 4 + 4 FFN * 3 = 31 BitLinear layers.
    bl_modules = list(model.iter_bitlinear_modules())
    assert len(bl_modules) == 31
    assert model.num_parameters(non_embedding=False) > model.num_parameters(non_embedding=True)

    out["loss"].backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"
        assert param.grad.abs().sum().item() > 0.0, f"Zero gradient for {name}"


def test_single_batch_overfit_reduces_loss() -> None:
    torch.manual_seed(7)
    cfg = _tiny_config()
    model = KerbalForCausalLM(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
    batch = torch.randint(0, cfg.vocab_size, (2, 24))

    initial_loss = None
    final_loss = None
    for step in range(25):
        optimizer.zero_grad(set_to_none=True)
        out = model(batch, labels=batch)
        loss = out["loss"]
        if step == 0:
            initial_loss = loss.item()
        final_loss = loss.item()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    assert initial_loss is not None and final_loss is not None
    assert final_loss < initial_loss * 0.5, (
        f"Expected overfit loss drop (>50%), got {initial_loss:.4f} -> {final_loss:.4f}"
    )


def test_packed_state_export_and_transcode_roundtrip() -> None:
    torch.manual_seed(99)
    cfg = _tiny_config()
    model = KerbalForCausalLM(cfg).eval()
    x = torch.randint(0, cfg.vocab_size, (1, 20))

    with torch.no_grad():
        qat_logits = model(x)["logits"]
        packed_t5 = model.export_packed_state(fmt="T5_160")
        loaded_bp2 = KerbalForCausalLM.from_packed_state(packed_t5, runtime_format="BP2_200")
        packed_logits = loaded_bp2(x)["logits"]

    assert packed_t5["format"] == "T5_160"
    assert torch.isfinite(packed_logits).all()
    assert torch.allclose(qat_logits, packed_logits, atol=1e-2, rtol=1e-2), (
        f"QAT vs packed BP2 max diff: {(qat_logits - packed_logits).abs().max().item()}"
    )


@pytest.mark.skipif(not HAS_TRITCORE, reason="tritcore not installed")
def test_fallback_bitlinear_matches_tritcore_ref() -> None:
    import tritcore

    torch.manual_seed(11)
    x = torch.randn(3, 128, requires_grad=True)
    w = torch.randn(64, 128, requires_grad=True)
    x2 = x.detach().clone().requires_grad_(True)
    w2 = w.detach().clone().requires_grad_(True)

    y_tc = tritcore.bitlinear_ste_ref(x, w, subln=False, group_size=64)
    y_fb = _bitlinear_ste_fallback(x2, w2, subln=False, group_size=64)
    assert torch.allclose(y_tc, y_fb, atol=1e-6, rtol=1e-6)

    grad = torch.randn_like(y_tc)
    (y_tc * grad).sum().backward()
    (y_fb * grad).sum().backward()
    assert torch.allclose(x.grad, x2.grad, atol=1e-6, rtol=1e-6)
    assert torch.allclose(w.grad, w2.grad, atol=1e-6, rtol=1e-6)


def test_kerbal_bitlinear_qat_toggle() -> None:
    torch.manual_seed(19)
    layer = KerbalBitLinear(64, 32, group_size=32, use_bitlinear=True)
    x = torch.randn(2, 64)
    with torch.no_grad():
        y_qat = layer(x)
        layer.set_qat_enabled(False)
        y_fp = layer(x)
    assert not torch.allclose(y_qat, y_fp)


@pytest.mark.parametrize("use_fallback", [True, False])
def test_tokenizer_roundtrip_and_persistence(tmp_path: Path, use_fallback: bool) -> None:
    if not use_fallback and not HAS_TOKENIZERS:
        pytest.skip("tokenizers BpeTrainer/ByteLevel not available (e.g., inference-only tokenizers>=1.0)")

    corpus = [
        "def fib(n: int) -> int:\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n",
        "The quick brown fox jumps over the lazy dog 12345.",
        "Solve x^2 + 2x + 1 = 0 => (x + 1)^2 = 0.",
    ] * 8

    tok = KerbalTokenizer.train_from_iterator(
        corpus, vocab_size=320, min_frequency=2, use_fallback=use_fallback
    )
    assert tok.vocab_size <= 320
    assert tok.bos_id == SPECIAL_TOKENS.index("<|bos|>")
    assert tok.eos_id == SPECIAL_TOKENS.index("<|eos|>")
    assert tok.pad_id == SPECIAL_TOKENS.index("<|pad|>")

    sample = "<|user|>def add(a, b): return a + b\n<|assistant|>Hello 世界!"
    ids = tok.encode(sample, add_bos=True, add_eos=True)
    assert ids[0] == tok.bos_id
    assert ids[-1] == tok.eos_id
    decoded = tok.decode(ids, skip_special_tokens=False)
    assert decoded == f"<|bos|>{sample}<|eos|>"
    assert tok.decode(ids, skip_special_tokens=True) == "def add(a, b): return a + b\nHello 世界!"

    tok_dir = tmp_path / f"tok_{'fb' if use_fallback else 'hf'}"
    saved_path = tok.save(tok_dir)
    assert saved_path.exists()
    reloaded = KerbalTokenizer.load(tok_dir)
    assert reloaded.is_fallback == use_fallback
    assert reloaded.encode(sample, add_bos=True, add_eos=True) == ids
    assert reloaded.decode(ids, skip_special_tokens=False) == decoded
