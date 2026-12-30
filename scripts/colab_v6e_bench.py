"""Colab v6e-1 TPU (PyTorch/XLA) verification & throughput benchmark for Kerbal."""

from __future__ import annotations

import argparse
import json
import math
import platform
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from kerbal.config import load_config
from kerbal.infer.exporter import export_bitbin, load_bitbin
from kerbal.model.modeling_kerbal import KerbalForCausalLM
from kerbal.train.muon import MuonAdamW
from kerbal.train.trainer import _autocast_ctx
from kerbal.train.xla_utils import (
    has_xla,
    is_xla_device,
    resolve_device,
    state_dict_to_cpu,
    xla_sync,
)


def _sync_device(device: torch.device) -> None:
    if is_xla_device(device):
        xla_sync()
    elif device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()


def _probe_runtime(device: torch.device) -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": str(device),
        "has_xla": has_xla(),
        "cuda_available": torch.cuda.is_available(),
    }
    try:
        import torch_xla  # type: ignore[import-not-found]

        info["torch_xla"] = getattr(torch_xla, "__version__", "unknown")
    except ImportError:
        info["torch_xla"] = None
    return info


def benchmark_model_training(
    config_name: str,
    *,
    device: torch.device,
    batch_size: int,
    seq_len: int,
    warmup_steps: int,
    bench_steps: int,
    mixed_precision: str = "bf16",
    grad_checkpointing: bool = False,
    seed: int = 42,
) -> tuple[dict[str, Any], KerbalForCausalLM]:
    """Run synthetic training steps and measure compile time, steady-state tok/s, and loss drop."""
    torch.manual_seed(seed)
    model_cfg, _, _ = load_config(config_name)
    model = KerbalForCausalLM(model_cfg).to(device)
    model.set_gradient_checkpointing(grad_checkpointing)
    model.train()

    optimizer = MuonAdamW.from_model(model, muon_lr=0.02, adamw_lr=3e-4)

    # Fixed repeating synthetic batch so loss must drop cleanly and shapes stay strictly static.
    input_ids = torch.randint(0, model_cfg.vocab_size, (batch_size, seq_len), device=device)
    labels = torch.roll(input_ids, shifts=-1, dims=-1)

    def _train_step() -> torch.Tensor:
        optimizer.zero_grad(set_to_none=True)
        with _autocast_ctx(device, mixed_precision):
            out = model(input_ids, return_aux=True)
            logits = out["logits"]
            ce_loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)).float(),
                labels.reshape(-1),
                ignore_index=-100,
            )
            aux = out.get("aux_l1_loss")
            loss = ce_loss + (model_cfg.relu2_l1_weight * aux if aux is not None else 0.0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        _sync_device(device)
        return ce_loss.detach()

    # Step 0 measures XLA graph tracing + compilation time.
    t_compile_start = time.perf_counter()
    first_loss_t = _train_step()
    compile_sec = time.perf_counter() - t_compile_start
    first_loss = float(first_loss_t.item())

    for _ in range(max(0, warmup_steps - 1)):
        _train_step()

    losses: list[float] = [first_loss]
    t_bench_start = time.perf_counter()
    last_loss_t = first_loss_t
    for _ in range(bench_steps):
        last_loss_t = _train_step()
    bench_sec = max(1e-9, time.perf_counter() - t_bench_start)
    final_loss = float(last_loss_t.item())
    losses.append(final_loss)

    tokens_per_step = batch_size * seq_len
    step_ms = (bench_sec / max(1, bench_steps)) * 1000.0
    tok_per_sec = (tokens_per_step * bench_steps) / bench_sec

    metrics = {
        "config": config_name,
        "params": model.num_parameters(),
        "batch_size": batch_size,
        "seq_len": seq_len,
        "grad_checkpointing": grad_checkpointing,
        "mixed_precision": mixed_precision,
        "compile_seconds": round(compile_sec, 3),
        "steady_step_ms": round(step_ms, 2),
        "steady_tokens_per_sec": round(tok_per_sec, 1),
        "first_loss": round(first_loss, 4),
        "final_loss": round(final_loss, 4),
        "loss_dropped": bool(math.isfinite(final_loss) and final_loss < first_loss),
    }
    return metrics, model


def verify_cpu_checkpoint_and_bitbin_roundtrip(
    model: KerbalForCausalLM,
    device: torch.device,
) -> dict[str, Any]:
    """Save TPU/XLA weights via CPU state_dict, reload on CPU, and verify .bitbin export/load."""
    _sync_device(device)
    cpu_state = state_dict_to_cpu(model.state_dict())

    with tempfile.TemporaryDirectory(prefix="kerbal_v6e_roundtrip_") as tmp_dir:
        tmp = Path(tmp_dir)
        pt_path = tmp / "tpu_ckpt.pt"
        bitbin_path = tmp / "model.bitbin"
        torch.save({"model": cpu_state, "config": model.config.to_dict()}, pt_path)

        payload = torch.load(pt_path, map_location="cpu", weights_only=False)
        cpu_model = KerbalForCausalLM(payload["config"])
        cpu_model.load_state_dict(payload["model"])
        cpu_model.eval()

        export_bitbin(cpu_model, bitbin_path, fmt="T5_160")
        packed_model, _header = load_bitbin(bitbin_path, runtime_format="BP2_200")
        packed_model.eval()

        test_ids = torch.randint(0, cpu_model.config.vocab_size, (1, 16), dtype=torch.long)
        with torch.no_grad():
            ref_logits = cpu_model(test_ids)["logits"].float()
            packed_logits = packed_model(test_ids)["logits"].float()

        max_diff = float((ref_logits - packed_logits).abs().max().item())
        return {
            "pt_size_mb": round(pt_path.stat().st_size / (1024.0 * 1024.0), 2),
            "bitbin_size_mb": round(bitbin_path.stat().st_size / (1024.0 * 1024.0), 2),
            "max_logit_diff": round(max_diff, 6),
            "finite": bool(torch.isfinite(packed_logits).all().item()),
        }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="colab-v6e-bench",
        description="Verify and benchmark Kerbal QAT training on Google Colab v6e-1 TPU (PyTorch/XLA).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="xla",
        help="Target device: xla (default), auto, cuda, cpu.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="nano-150m",
        choices=("nano-150m", "mini-500m", "both"),
        help="Model preset(s) to benchmark.",
    )
    parser.add_argument("--batch-size", type=int, default=8, help="Micro-batch size (static).")
    parser.add_argument("--seq-len", type=int, default=2048, help="Sequence length (static).")
    parser.add_argument(
        "--mini-batch-size",
        type=int,
        default=4,
        help="Micro-batch size for mini-500m HBM fit check.",
    )
    parser.add_argument("--warmup-steps", type=int, default=2, help="Warmup/compile steps.")
    parser.add_argument("--bench-steps", type=int, default=5, help="Steady-state timed steps.")
    parser.add_argument(
        "--mixed-precision",
        type=str,
        default="bf16",
        choices=("bf16", "fp32"),
    )
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--skip-bitbin-check", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    device = resolve_device(args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    report: dict[str, Any] = {
        "runtime": _probe_runtime(device),
        "benchmarks": [],
        "bitbin_roundtrip": None,
    }

    last_model: KerbalForCausalLM | None = None
    if args.model in ("nano-150m", "both"):
        metrics, nano_model = benchmark_model_training(
            "nano-150m",
            device=device,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            warmup_steps=args.warmup_steps,
            bench_steps=args.bench_steps,
            mixed_precision=args.mixed_precision,
            grad_checkpointing=args.grad_checkpointing,
            seed=args.seed,
        )
        report["benchmarks"].append(metrics)
        last_model = nano_model

    if args.model in ("mini-500m", "both"):
        metrics, mini_model = benchmark_model_training(
            "mini-500m",
            device=device,
            batch_size=args.mini_batch_size,
            seq_len=args.seq_len,
            warmup_steps=max(1, args.warmup_steps),
            bench_steps=max(2, min(3, args.bench_steps)),
            mixed_precision=args.mixed_precision,
            grad_checkpointing=True,
            seed=args.seed,
        )
        report["benchmarks"].append(metrics)
        if last_model is None:
            last_model = mini_model

    if not args.skip_bitbin_check and last_model is not None:
        report["bitbin_roundtrip"] = verify_cpu_checkpoint_and_bitbin_roundtrip(last_model, device)

    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
