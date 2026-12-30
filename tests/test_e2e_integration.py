"""Full end-to-end integration test across real Kerbal model, data, train, export, and eval."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from kerbal.config import ModelConfig
from kerbal.data.dataloader import ShardDataLoader
from kerbal.data.prepare_shards import (
    FallbackTokenizer,
    build_synthetic_shards,
    verify_shard_manifest,
)
from kerbal.eval.bench_e2e import benchmark_engine
from kerbal.eval.harness import evaluate_perplexity
from kerbal.infer.engine import GenerationConfig, KerbalEngine
from kerbal.infer.exporter import (
    BitBinIntegrityError,
    export_bitbin,
    verify_bitbin,
)
from kerbal.model.modeling_kerbal import KerbalForCausalLM
from kerbal.train.budget_guard import BudgetConfig
from kerbal.train.trainer import KerbalTrainer, PretrainConfig


def _tiny_model_config() -> ModelConfig:
    return ModelConfig(
        name="tiny-e2e",
        vocab_size=320,
        d_model=128,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        head_dim=32,
        deltanet_ratio=3,
        deltanet_chunk_size=16,
        ffn_hidden=256,
        max_seq_len=256,
        tie_word_embeddings=True,
        use_bitlinear=True,
        bitlinear_group_size=64,
        relu2_l1_weight=1e-5,
    )


def _stateless_greedy_decode(
    model: torch.nn.Module,
    prompt: torch.Tensor,
    max_new_tokens: int,
) -> torch.Tensor:
    generated = prompt.clone()
    with torch.no_grad():
        for _ in range(max_new_tokens):
            out = model(generated)
            logits = out["logits"] if isinstance(out, dict) else out
            next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated = torch.cat([generated, next_tok], dim=-1)
    return generated


def test_full_e2e_shard_train_export_verify_decode_eval(tmp_path: Path) -> None:
    torch.manual_seed(2026)
    cfg = _tiny_model_config()
    tok = FallbackTokenizer(vocab_size=cfg.vocab_size)
    shard_dir = tmp_path / "shards"
    out_dir = tmp_path / "run"

    # 1. Build and verify synthetic 50/35/15 code-heavy shards -> ShardDataLoader.
    mix = {"starcoder2": 0.50, "fineweb_edu": 0.35, "finemath": 0.15}
    build_synthetic_shards(
        shard_dir,
        max_tokens=4096,
        shard_size=2048,
        val_ratio=0.15,
        mix=mix,
        tokenizer=tok,
        seed=42,
    )
    manifest = verify_shard_manifest(shard_dir)
    assert manifest.total_tokens >= 4000
    assert set(manifest.target_mix.keys()) == {"starcoder2", "fineweb_edu", "finemath"}

    train_loader = ShardDataLoader(
        shard_dir, split="train", batch_size=2, seq_len=32, shuffle=True, seed=42
    )
    val_loader = ShardDataLoader(
        shard_dir, split="val", batch_size=2, seq_len=32, shuffle=False, seed=42
    )

    try:
        # 2. Train real KerbalForCausalLM with MuonAdamW + WSD + BudgetGuard.
        model = KerbalForCausalLM(cfg)
        train_cfg = PretrainConfig(
            output_dir=str(out_dir),
            total_steps=12,
            warmup_steps=2,
            decay_steps=4,
            qat_warmup_steps=2,
            muon_lr=0.02,
            adamw_lr=3e-3,
            l1_target_weight=1e-5,
            batch_size=2,
            seq_len=32,
            grad_accum_steps=1,
            mixed_precision="fp32",
            device="cpu",
            log_interval=1,
            eval_interval=6,
            save_interval=6,
            max_steps=12,
            seed=42,
        )
        trainer = KerbalTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            config=train_cfg,
            budget_config=BudgetConfig(max_steps=12, max_minutes=5.0),
            model_config_dict=cfg.to_dict(),
        )

        # Verify MuonAdamW partitioned 2D BitLinear weights into Muon and norms/embeds/gates into AdamW.
        assert len(trainer.optimizer.partition_names["muon"]) > 0
        assert any("embed_tokens" in n for n in trainer.optimizer.partition_names["adamw_nodecay"])
        assert any("norm" in n for n in trainer.optimizer.partition_names["adamw_nodecay"])
        assert any(
            "alpha_proj" in n or "beta_proj" in n
            for n in trainer.optimizer.partition_names["adamw_decay"]
            + trainer.optimizer.partition_names["adamw_nodecay"]
        )

        summary = trainer.train()
        assert summary["steps_completed"] == 12
        assert torch.isfinite(torch.tensor(summary["train_loss"]))

        metrics_path = out_dir / "metrics.jsonl"
        ckpt_path = out_dir / "checkpoints" / "latest.pt"
        assert metrics_path.is_file()
        assert ckpt_path.is_file()

        train_records = [
            json.loads(line)
            for line in metrics_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        train_losses = [r["loss"] for r in train_records if r.get("type") == "train"]
        assert len(train_losses) >= 2
        assert all(torch.isfinite(torch.tensor(v)) for v in train_losses)
        assert train_losses[-1] < train_losses[0], (
            f"Expected loss decrease during E2E training, got {train_losses[0]:.4f} -> {train_losses[-1]:.4f}"
        )

        # 3. Export both from live model and from .pt checkpoint -> SHA-256 verify -> tamper check.
        bitbin_live = out_dir / "model_live.bitbin"
        bitbin_ckpt = out_dir / "model_ckpt.bitbin"
        hdr_live = export_bitbin(model, bitbin_live, fmt="T5_160", dense_dtype="float32")
        hdr_ckpt = export_bitbin(ckpt_path, bitbin_ckpt, fmt="T5_160", dense_dtype="float32")
        assert hdr_live.storage_format == "T5_160"
        assert hdr_ckpt.storage_format == "T5_160"
        assert verify_bitbin(bitbin_live).sha256 == hdr_live.sha256
        assert verify_bitbin(bitbin_ckpt).sha256 == hdr_ckpt.sha256

        # 1-byte tamper must trigger BitBinIntegrityError.
        tampered = out_dir / "tampered.bitbin"
        raw = bytearray(bitbin_live.read_bytes())
        raw[len(raw) // 2] ^= 0xFF
        tampered.write_bytes(bytes(raw))
        with pytest.raises(BitBinIntegrityError):
            verify_bitbin(tampered)

        # 4. Reload into KerbalEngine (transcoded to BP2_200) and verify greedy decode parity.
        engine = KerbalEngine.from_bitbin(
            bitbin_ckpt,
            tokenizer=tok,
            runtime_format="BP2_200",
            device="cpu",
            use_cuda_graph=False,
        )
        prompt = torch.randint(0, cfg.vocab_size, (1, 18), dtype=torch.long)
        model.eval()
        with torch.no_grad():
            eager_logits = model(prompt)["logits"]
            packed_logits = engine.model(prompt)["logits"]
        assert torch.allclose(eager_logits, packed_logits, atol=5e-2, rtol=5e-2), (
            f"Eager vs packed .bitbin logit max diff: {(eager_logits - packed_logits).abs().max().item()}"
        )

        gen_cfg = GenerationConfig(max_new_tokens=16, temperature=0.0, use_cuda_graph=False)
        engine_ids = engine.generate(prompt, gen_config=gen_cfg)
        packed_eager_ids = _stateless_greedy_decode(engine.model, prompt, max_new_tokens=16)
        assert torch.equal(engine_ids, packed_eager_ids), (
            f"KerbalEngine cached decode diverged from stateless engine.model:\n"
            f"engine={engine_ids.tolist()}\neager={packed_eager_ids.tolist()}"
        )

        # First greedy token matches trained eager KerbalForCausalLM as well.
        eager_ids = _stateless_greedy_decode(model, prompt, max_new_tokens=1)
        assert int(engine_ids[0, prompt.size(1)].item()) == int(eager_ids[0, prompt.size(1)].item())

        # 5. Smoke-check eval perplexity and benchmark_engine integration.
        ppl = evaluate_perplexity(engine.model, val_loader, max_batches=2, device="cpu")
        assert ppl["val_loss"] > 0.0 and torch.isfinite(torch.tensor(ppl["val_loss"]))

        bench_rows = benchmark_engine(
            engine,
            label="e2e_cpu_smoke",
            context_lengths=(16,),
            batch_size=1,
            decode_tokens=4,
            warmup_iters=0,
            measure_iters=1,
        )
        assert len(bench_rows) == 1
        assert bench_rows[0].e2e_tok_per_sec > 0.0
    finally:
        train_loader.close()
        val_loader.close()
