"""Standalone CPU tests for .bitbin export/tamper detection, KerbalEngine, and eval/autoresearch."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from kerbal.data.dataloader import ShardDataLoader
from kerbal.data.prepare_shards import FallbackTokenizer, build_synthetic_shards
from kerbal.eval.autoresearch import AutoResearchRunner, SweepTrialConfig, generate_sweep_trials
from kerbal.eval.bench_e2e import benchmark_engine
from kerbal.eval.harness import (
    MultipleChoiceItem,
    evaluate_multiple_choice,
    evaluate_needle_in_haystack,
    evaluate_perplexity,
)
from kerbal.infer.engine import GenerationConfig, KerbalEngine
from kerbal.infer.exporter import (
    BitBinIntegrityError,
    dequantize_ternary,
    export_bitbin,
    load_bitbin,
    pack_ternary_weights,
    transcode_packed,
    unpack_ternary_weights,
    verify_bitbin,
)
from kerbal.train.budget_guard import BudgetConfig
from kerbal.train.trainer import KerbalTrainer, PretrainConfig


@dataclass
class DummyModelConfig:
    vocab_size: int = 128
    d_model: int = 32
    max_seq_len: int = 128


class DummyHybridCache:
    """Minimal stateful cache matching ``HybridCache`` contract for causal CPU parity tests."""

    def __init__(self, batch_size: int, max_seq_len: int, device: torch.device, dtype: torch.dtype) -> None:
        self.batch_size = batch_size
        self.max_seq_len = max_seq_len
        self.device = device
        self.dtype = dtype
        self.history: list[torch.Tensor] = []
        self.pos = 0

    @classmethod
    def allocate(
        cls,
        _config: Any,
        batch_size: int,
        max_seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> "DummyHybridCache":
        return cls(batch_size, max_seq_len, device, dtype)

    def reset(self) -> None:
        self.history.clear()
        self.pos = 0

    def advance(self, n: int = 1) -> None:
        self.pos += int(n)

    def memory_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.history)


class DummyBitLinearLayer(nn.Module):
    def __init__(self, in_features: int, out_features: int, group_size: int | None = None) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight)


class DummyKerbalLM(nn.Module):
    """Reference module implementing the full Kerbal shared contract."""

    def __init__(self, config: DummyModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or DummyModelConfig()
        v, d = self.config.vocab_size, self.config.d_model
        self.embed = nn.Embedding(v, d)
        self.proj1 = DummyBitLinearLayer(d, d)
        self.proj2 = DummyBitLinearLayer(d, d)
        self.norm = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, v, bias=False)

    def iter_bitlinear_modules(self) -> Iterator[tuple[str, nn.Module]]:
        yield "proj1", self.proj1
        yield "proj2", self.proj2

    def num_parameters(self, non_embedding: bool = False) -> int:
        total = sum(p.numel() for p in self.parameters())
        return total - self.embed.weight.numel() if non_embedding else total

    def export_packed_state(self, fmt: str = "T5_160") -> dict[str, Any]:
        return {
            "config": {
                "vocab_size": self.config.vocab_size,
                "d_model": self.config.d_model,
                "max_seq_len": self.config.max_seq_len,
            },
            "embed": self.embed.weight.detach().cpu(),
            "proj1": pack_ternary_weights(self.proj1.weight, fmt=fmt),  # type: ignore[arg-type]
            "proj2": pack_ternary_weights(self.proj2.weight, fmt=fmt),  # type: ignore[arg-type]
            "norm_weight": self.norm.weight.detach().cpu(),
            "norm_bias": self.norm.bias.detach().cpu(),
            "lm_head": self.lm_head.weight.detach().cpu(),
        }

    @classmethod
    def from_packed_state(cls, state: dict[str, Any], runtime_format: str = "BP2_200") -> "DummyKerbalLM":
        cfg = DummyModelConfig(**state["config"])
        model = cls(cfg)
        with torch.no_grad():
            model.embed.weight.copy_(state["embed"].float())
            model.proj1.weight.copy_(dequantize_ternary(state["proj1"], dtype=torch.float32))
            model.proj2.weight.copy_(dequantize_ternary(state["proj2"], dtype=torch.float32))
            model.norm.weight.copy_(state["norm_weight"].float())
            model.norm.bias.copy_(state["norm_bias"].float())
            model.lm_head.weight.copy_(state["lm_head"].float())
        model._runtime_format = runtime_format  # type: ignore[attr-defined]
        return model

    def forward(
        self,
        input_ids: torch.Tensor,
        cache: DummyHybridCache | None = None,
        labels: torch.Tensor | None = None,
        return_aux: bool = False,
    ) -> dict[str, Any]:
        if cache is not None:
            cache.history.append(input_ids.clone())
            full_ids = torch.cat(cache.history, dim=-1)
            cache.advance(input_ids.size(1))
        else:
            full_ids = input_ids

        x = self.embed(full_ids)
        # Causal mean-prefix pooling so cached incremental decode matches full-sequence forward!
        prefix_sum = torch.cumsum(x, dim=1)
        counts = torch.arange(1, full_ids.size(1) + 1, device=x.device, dtype=x.dtype).view(1, -1, 1)
        h = prefix_sum / counts
        h = h + F.relu(self.proj1(h)).pow(2)
        h = self.norm(h + self.proj2(h))
        if cache is not None:
            h = h[:, -input_ids.size(1) :, :]
        logits = self.lm_head(h)

        out: dict[str, Any] = {"logits": logits, "cache": cache}
        if labels is not None:
            out["loss"] = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))
        if return_aux:
            out["aux_l1_loss"] = h.abs().mean()
            out["sparsity"] = (h == 0).float().mean()
        return out


@pytest.mark.parametrize("shape", [(37, 53), (128, 160)])
def test_t5_and_bp2_pack_unpack_exact_roundtrip(shape: tuple[int, int]) -> None:
    torch.manual_seed(0)
    w_q = torch.randint(-1, 2, shape, dtype=torch.int8)
    scales = torch.rand(shape[0], 1, dtype=torch.float32) + 0.1

    t5 = pack_ternary_weights(w_q, fmt="T5_160", scales=scales, is_ternary=True)
    bp2 = pack_ternary_weights(w_q, fmt="BP2_200", scales=scales, is_ternary=True)

    assert torch.equal(unpack_ternary_weights(t5), w_q)
    assert torch.equal(unpack_ternary_weights(bp2), w_q)
    assert torch.equal(unpack_ternary_weights(transcode_packed(t5, "BP2_200")), w_q)
    assert torch.equal(unpack_ternary_weights(transcode_packed(bp2, "T5_160")), w_q)

    if shape == (128, 160):
        # T5_160 achieves ~1.6 bpw plus tiny FP16 per-row scales (<< 2.0 bpw).
        assert t5.bits_per_weight() < 2.0


@pytest.mark.parametrize("fmt", ["T5_160", "BP2_200"])
def test_bitbin_export_sha256_verify_and_tamper_detection(tmp_path: Path, fmt: str) -> None:
    torch.manual_seed(9)
    model = DummyKerbalLM(DummyModelConfig(vocab_size=64, d_model=32, max_seq_len=64))
    out_path = tmp_path / f"model_{fmt}.bitbin"

    header = export_bitbin(
        model,
        out_path,
        fmt=fmt,  # type: ignore[arg-type]
        tokenizer_meta={"type": "bpe32k", "vocab_size": 64},
        extra_metadata={"note": "unit-test"},
    )
    assert out_path.is_file()
    verified = verify_bitbin(out_path)
    assert verified.sha256 == header.sha256
    assert verified.storage_format == fmt
    assert verified.model_config["d_model"] == 32
    assert verified.tokenizer_meta["type"] == "bpe32k"
    assert len(verified.tensors) >= 4

    raw = out_path.read_bytes()
    # (a) Corrupt 1 byte in payload
    bad_payload = tmp_path / f"bad_payload_{fmt}.bitbin"
    b1 = bytearray(raw)
    b1[-64] ^= 0xFF
    bad_payload.write_bytes(b1)
    with pytest.raises(BitBinIntegrityError):
        verify_bitbin(bad_payload)
    with pytest.raises(BitBinIntegrityError):
        load_bitbin(bad_payload)

    # (b) Corrupt 1 byte in JSON header
    bad_hdr = tmp_path / f"bad_hdr_{fmt}.bitbin"
    b2 = bytearray(raw)
    b2[40] ^= 0x01
    bad_hdr.write_bytes(b2)
    with pytest.raises(BitBinIntegrityError):
        verify_bitbin(bad_hdr)

    # (c) Corrupt 1 byte in trailing SHA-256 digest
    bad_sha = tmp_path / f"bad_sha_{fmt}.bitbin"
    b3 = bytearray(raw)
    b3[-1] ^= 0x01
    bad_sha.write_bytes(b3)
    with pytest.raises(BitBinIntegrityError):
        verify_bitbin(bad_sha)


def test_bitbin_load_roundtrip_and_engine_greedy_streaming_parity(tmp_path: Path) -> None:
    torch.manual_seed(21)
    src_model = DummyKerbalLM(DummyModelConfig(vocab_size=128, d_model=32, max_seq_len=128))
    bitbin_path = tmp_path / "kerbal_t5.bitbin"
    export_bitbin(src_model, bitbin_path, fmt="T5_160", dense_dtype="float32")

    engine = KerbalEngine.from_bitbin(
        bitbin_path,
        model_cls=DummyKerbalLM,
        runtime_format="BP2_200",
        device="cpu",
        use_cuda_graph=False,
    )
    engine.cache_cls = DummyHybridCache
    assert not engine.used_cuda_graph
    assert getattr(engine.model, "_runtime_format") == "BP2_200"

    prompt = torch.randint(0, 128, (2, 11), dtype=torch.long)

    # Chunked prefill vs unchunked prefill logits parity.
    c1 = DummyHybridCache.allocate(None, 2, 64, torch.device("cpu"), torch.float32)
    c2 = DummyHybridCache.allocate(None, 2, 64, torch.device("cpu"), torch.float32)
    logits_full, _ = engine.prefill(prompt, cache=c1, chunk_size=64)
    logits_chunked, _ = engine.prefill(prompt, cache=c2, chunk_size=4)
    assert torch.allclose(logits_full, logits_chunked, atol=1e-5)

    # Greedy generate() vs streaming generate_tokens() parity vs naive stateless forward.
    cfg_greedy = GenerationConfig(max_new_tokens=12, temperature=0.0, prefill_chunk_size=4, use_cuda_graph=False)
    gen_out = engine.generate(prompt, gen_config=cfg_greedy)
    streamed = list(engine.generate_tokens(prompt, gen_config=cfg_greedy))
    stream_out = torch.cat([prompt] + streamed, dim=-1)
    assert torch.equal(gen_out, stream_out)

    naive = prompt.clone()
    with torch.no_grad():
        for _ in range(12):
            next_tok = engine.model(naive, cache=None)["logits"][:, -1, :].argmax(dim=-1, keepdim=True)
            naive = torch.cat([naive, next_tok], dim=-1)
    assert torch.equal(gen_out, naive)

    # Stochastic sampling with fixed seed is reproducible.
    cfg_samp = GenerationConfig(max_new_tokens=8, temperature=0.8, top_p=0.9, seed=77, use_cuda_graph=False)
    assert torch.equal(engine.generate(prompt, gen_config=cfg_samp), engine.generate(prompt, gen_config=cfg_samp))


def test_trainer_eval_bench_and_autoresearch_smoke(tmp_path: Path) -> None:
    shard_dir = tmp_path / "shards"
    build_synthetic_shards(shard_dir, max_tokens=2048, shard_size=512, val_ratio=0.25, seed=5)
    tok = FallbackTokenizer(vocab_size=32000)

    small_cfg = DummyModelConfig(vocab_size=32000, d_model=16, max_seq_len=64)
    model = DummyKerbalLM(small_cfg)
    train_loader = ShardDataLoader(shard_dir, split="train", batch_size=2, seq_len=16, seed=1)
    val_loader = ShardDataLoader(shard_dir, split="val", batch_size=2, seq_len=16, shuffle=False, seed=1)

    trainer = KerbalTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=PretrainConfig(
            output_dir=str(tmp_path / "run"),
            total_steps=3,
            warmup_steps=1,
            decay_steps=1,
            eval_interval=2,
            save_interval=2,
            log_interval=1,
            device="cpu",
            mixed_precision="fp32",
        ),
    )
    summary = trainer.train()
    assert summary["steps_completed"] == 3
    assert (tmp_path / "run" / "checkpoints" / "latest.pt").is_file()

    # Evaluation harness smoke checks
    ppl = evaluate_perplexity(model, shard_dir, batch_size=2, seq_len=16, max_batches=2, device="cpu")
    assert ppl["val_ppl"] > 0.0
    mc = evaluate_multiple_choice(
        model,
        tok,
        [MultipleChoiceItem(context="The sky is", choices=["blue", "banana"], label=0)],
        device="cpu",
    )
    assert mc["num_items"] == 1.0

    eng = KerbalEngine(model, tokenizer=tok, cache_cls=DummyHybridCache, device="cpu", use_cuda_graph=False)
    niah = evaluate_needle_in_haystack(
        eng, tok, context_lengths=(64,), depths=(0.5,), max_new_tokens=4, seed=1
    )
    assert niah["total"] == 1

    bench = benchmark_engine(
        eng,
        label="cpu_smoke",
        context_lengths=(16,),
        batch_size=1,
        decode_tokens=4,
        warmup_iters=0,
        measure_iters=1,
        vocab_size=32000,
    )
    assert len(bench) == 1 and bench[0].decode_tok_per_sec > 0.0

    # AutoResearch runner smoke check (2 trials)
    trials = generate_sweep_trials(mode="coordinate", max_trials=2, seed=3)

    def _make_loader(split: str):
        return lambda tc: ShardDataLoader(
            shard_dir, split=split, batch_size=2, seq_len=16, shuffle=(split == "train"), seed=tc.seed
        )

    runner = AutoResearchRunner(
        output_dir=tmp_path / "auto",
        model_factory=lambda _tc: DummyKerbalLM(small_cfg),
        train_loader_factory=_make_loader("train"),
        val_loader_factory=_make_loader("val"),
        base_train_config=PretrainConfig(
            total_steps=2, warmup_steps=1, decay_steps=1, eval_interval=2, save_interval=0, device="cpu", mixed_precision="fp32"
        ),
        trial_budget=BudgetConfig(max_steps=2),
    )
    ranked = runner.run(trials)
    assert len(ranked) == 2
    assert all(r.status == "ok" for r in ranked)
    assert (tmp_path / "auto" / "leaderboard.json").is_file()
    assert (tmp_path / "auto" / "leaderboard.md").is_file()
    train_loader.close()
    val_loader.close()
