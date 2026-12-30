"""Single-cell Wave 2 GPU integration, smoke-train, and benchmark runner for Colab (G4/L4)."""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path
from typing import Any

import torch

from kerbal.config import ModelConfig, load_config
from kerbal.data.dataloader import ShardDataLoader
from kerbal.data.prepare_shards import FallbackTokenizer, build_synthetic_shards
from kerbal.eval.bench_e2e import compare_bitbin_vs_bf16
from kerbal.infer.engine import GenerationConfig, KerbalEngine
from kerbal.infer.exporter import export_bitbin, verify_bitbin
from kerbal.model.gated_deltanet import GatedDeltaNet
from kerbal.model.modeling_kerbal import KerbalForCausalLM
from kerbal.model.state import HybridCache
from kerbal.train.budget_guard import BudgetConfig, unassign_colab_runtime
from kerbal.train.trainer import KerbalTrainer, PretrainConfig


def _ensure_ninja() -> dict[str, Any]:
    """Ensure ``ninja`` is available on PATH so tritcore CUDA PTX JIT compiles out of the box."""
    existing = shutil.which("ninja")
    if existing is not None:
        return {"available": True, "path": existing, "installed_now": False, "error": None}
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "ninja"],
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        found = shutil.which("ninja")
        if proc.returncode == 0 and found is not None:
            return {"available": True, "path": found, "installed_now": True, "error": None}
        err = (proc.stderr or proc.stdout).strip() or f"pip exited with code {proc.returncode}"
        return {"available": found is not None, "path": found, "installed_now": False, "error": err}
    except Exception as exc:
        return {"available": False, "path": None, "installed_now": False, "error": str(exc)}


def _probe_environment() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "gpu_smi": None,
        "gpu_name": None,
        "gpu_vram_gb": None,
        "ninja": shutil.which("ninja"),
        "triton": None,
        "tritcore": None,
        "tritcore_cuda_ptx": False,
        "pynvml": False,
    }
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            text=True,
            stderr=subprocess.STDOUT,
            timeout=10,
        ).strip()
        info["gpu_smi"] = out
    except Exception as exc:
        info["gpu_smi"] = f"unavailable ({exc})"

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu_name"] = props.name
        info["gpu_vram_gb"] = round(props.total_memory / (1024.0**3), 2)

    try:
        import triton

        info["triton"] = getattr(triton, "__version__", "installed")
    except ImportError:
        info["triton"] = None

    try:
        import tritcore

        info["tritcore"] = getattr(tritcore, "__version__", "installed")
    except ImportError:
        info["tritcore"] = None

    try:
        from tritcore.kernels.cuda_ptx import has_cuda_ptx

        info["tritcore_cuda_ptx"] = bool(has_cuda_ptx())
    except Exception:
        info["tritcore_cuda_ptx"] = False

    try:
        import pynvml  # noqa: F401

        info["pynvml"] = True
    except ImportError:
        info["pynvml"] = False

    return info


def _run_pytest() -> dict[str, Any]:
    cmd = [sys.executable, "-m", "pytest", "-v", "tests/"]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    print(proc.stdout)
    if proc.stderr:
        print(proc.stderr, file=sys.stderr)
    return {
        "returncode": proc.returncode,
        "passed": proc.returncode == 0,
        "tail": proc.stdout.splitlines()[-15:],
    }


def _run_cuda_checks(model_cfg: ModelConfig, tmp_dir: Path) -> dict[str, Any]:
    results: dict[str, Any] = {}
    device = torch.device("cuda")

    # 1. GatedDeltaNet chunked vs recurrent parity on CUDA (FP32 and BF16).
    tiny_cfg = ModelConfig(
        name="cuda-parity-tiny",
        vocab_size=256,
        d_model=128,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        head_dim=32,
        deltanet_ratio=3,
        deltanet_chunk_size=32,
        ffn_hidden=256,
        max_seq_len=256,
        use_bitlinear=True,
        bitlinear_group_size=64,
    )
    torch.manual_seed(0)
    dn = GatedDeltaNet(tiny_cfg).to(device).eval()
    x_fp32 = torch.randn(2, 77, tiny_cfg.d_model, device=device, dtype=torch.float32)
    with torch.no_grad():
        oc, sc = dn.forward_chunked(x_fp32)
        or_, sr = dn.forward_recurrent(x_fp32)
    fp32_out_diff = float((oc - or_).abs().max().item())
    fp32_state_diff = float((sc - sr).abs().max().item())
    if fp32_out_diff > 1e-4 or fp32_state_diff > 1e-4:
        raise AssertionError(
            f"CUDA DeltaNet FP32 parity failed: out={fp32_out_diff:.2e}, state={fp32_state_diff:.2e}"
        )

    x_bf16 = x_fp32.to(torch.bfloat16)
    with torch.no_grad():
        oc_b, sc_b = dn.forward_chunked(x_bf16)
        or_b, sr_b = dn.forward_recurrent(x_bf16)
    bf16_out_diff = float((oc_b.float() - or_b.float()).abs().max().item())
    bf16_state_diff = float((sc_b.float() - sr_b.float()).abs().max().item())
    if bf16_out_diff > 1e-3 or bf16_state_diff > 1e-3:
        raise AssertionError(
            f"CUDA DeltaNet BF16 parity failed: out={bf16_out_diff:.2e}, state={bf16_state_diff:.2e}"
        )
    results["deltanet_cuda_parity"] = {
        "fp32_out_max_diff": fp32_out_diff,
        "fp32_state_max_diff": fp32_state_diff,
        "bf16_out_max_diff": bf16_out_diff,
        "bf16_state_max_diff": bf16_state_diff,
    }

    # 2. Tiny .bitbin export -> verify -> reload CUDA-Graph KerbalEngine parity.
    tiny_model = KerbalForCausalLM(tiny_cfg).to(device).eval()
    bitbin_path = tmp_dir / "tiny_cuda.bitbin"
    export_bitbin(tiny_model, bitbin_path, fmt="T5_160", dense_dtype="float32")
    hdr = verify_bitbin(bitbin_path)
    engine = KerbalEngine.from_bitbin(
        bitbin_path, runtime_format="BP2_200", device=device, use_cuda_graph=True
    )
    eager_engine = KerbalEngine.from_bitbin(
        bitbin_path, runtime_format="BP2_200", device=device, use_cuda_graph=False
    )
    prompt = torch.randint(0, tiny_cfg.vocab_size, (1, 24), device=device, dtype=torch.long)
    gen_cfg = GenerationConfig(max_new_tokens=16, temperature=0.0, use_cuda_graph=True)
    eager_cfg = GenerationConfig(max_new_tokens=16, temperature=0.0, use_cuda_graph=False)
    gen_ids = engine.generate(prompt, gen_config=gen_cfg)
    eager_cached_ids = eager_engine.generate(prompt, gen_config=eager_cfg)
    exact_match = bool(torch.equal(gen_ids, eager_cached_ids))

    # Also check FP32-cache CUDA-Graph decode against stateless FP32 eager forward.
    fp32_engine = KerbalEngine.from_bitbin(
        bitbin_path,
        runtime_format="BP2_200",
        device=device,
        dtype=torch.float32,
        use_cuda_graph=True,
    )
    gen_ids_fp32 = fp32_engine.generate(prompt, gen_config=gen_cfg)
    stateless_ids = prompt.clone()
    with torch.no_grad():
        for _ in range(16):
            logits = fp32_engine.model(stateless_ids)["logits"]
            stateless_ids = torch.cat(
                [stateless_ids, logits[:, -1, :].argmax(dim=-1, keepdim=True)], dim=-1
            )
    exact_match_stateless_fp32 = bool(torch.equal(gen_ids_fp32, stateless_ids))
    results["bitbin_cuda_graph_decode"] = {
        "sha256": hdr.sha256,
        "used_cuda_graph": engine.used_cuda_graph,
        "cuda_graph_fallback_reason": engine._cuda_graph_fallback_reason,
        "exact_match_vs_eager_packed": exact_match,
        "exact_match_vs_stateless_fp32": exact_match_stateless_fp32,
    }
    if not engine.used_cuda_graph or not exact_match or not exact_match_stateless_fp32:
        raise AssertionError(
            "CUDA-Graph .bitbin decode check failed: "
            f"used_cuda_graph={engine.used_cuda_graph}, "
            f"exact_match_vs_eager_packed={exact_match}, "
            f"exact_match_vs_stateless_fp32={exact_match_stateless_fp32}, "
            f"fallback={engine._cuda_graph_fallback_reason!r}"
        )

    # 3. 32k context HybridCache VRAM scaling on CUDA.
    c_2k = HybridCache.allocate(model_cfg, batch_size=1, max_seq_len=2048, device=device, dtype=torch.bfloat16)
    c_32k = HybridCache.allocate(model_cfg, batch_size=1, max_seq_len=32768, device=device, dtype=torch.bfloat16)
    full_gqa_32k_bytes = 2 * model_cfg.n_layers * model_cfg.n_kv_heads * 32768 * model_cfg.head_dim * 2
    dn_o1 = c_2k.deltanet_memory_bytes() == c_32k.deltanet_memory_bytes()
    gqa_4x_smaller = full_gqa_32k_bytes == 4 * c_32k.gqa_memory_bytes()
    if not (dn_o1 and gqa_4x_smaller):
        raise AssertionError("HybridCache 32k scaling invariant failed on CUDA.")
    results["hybrid_cache_32k_cuda"] = {
        "deltanet_mb_2k": round(c_2k.deltanet_memory_bytes() / (1024.0**2), 3),
        "deltanet_mb_32k": round(c_32k.deltanet_memory_bytes() / (1024.0**2), 3),
        "gqa_kv_mb_32k": round(c_32k.gqa_memory_bytes() / (1024.0**2), 3),
        "full_gqa_kv_mb_32k": round(full_gqa_32k_bytes / (1024.0**2), 3),
        "deltanet_o1": dn_o1,
        "gqa_4x_smaller": gqa_4x_smaller,
    }
    return results


def _resolve_context_lengths(raw_spec: str, device: torch.device) -> tuple[int, ...]:
    requested = [int(x.strip()) for x in raw_spec.split(",") if x.strip()]
    if device.type != "cuda" or not torch.cuda.is_available():
        return tuple(min(ctx, 128) for ctx in requested[:1]) or (128,)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024.0**3)
    if vram_gb < 12.0:
        return tuple(ctx for ctx in requested if ctx <= 8192) or (2048,)
    return tuple(requested)


def _run_smoke_train_and_bench(
    args: argparse.Namespace,
    model_cfg: ModelConfig,
    train_cfg: Any,
    device: torch.device,
    out_dir: Path,
) -> dict[str, Any]:
    shard_dir = out_dir / "synthetic_shards"
    tok = FallbackTokenizer(vocab_size=model_cfg.vocab_size)
    seq_len = 512 if device.type == "cuda" else 64
    batch_size = 2 if device.type == "cuda" else 1
    max_tokens = max(8192, batch_size * (seq_len + 1) * (args.smoke_max_steps + 4))

    build_synthetic_shards(
        shard_dir,
        max_tokens=max_tokens,
        shard_size=max_tokens,
        val_ratio=0.1,
        mix=train_cfg.data_mix,
        tokenizer=tok,
        seed=42,
    )
    train_loader = ShardDataLoader(
        shard_dir, split="train", batch_size=batch_size, seq_len=seq_len, shuffle=True, seed=42
    )
    val_loader = ShardDataLoader(
        shard_dir, split="val", batch_size=batch_size, seq_len=seq_len, shuffle=False, seed=42
    )

    try:
        model = KerbalForCausalLM(model_cfg)
        pre_cfg = PretrainConfig.from_train_config(
            train_cfg,
            output_dir=str(out_dir / "smoke_run"),
            total_steps=args.smoke_max_steps,
            warmup_steps=min(2, args.smoke_max_steps),
            decay_steps=min(2, args.smoke_max_steps),
            qat_warmup_steps=min(2, args.smoke_max_steps),
            batch_size=batch_size,
            seq_len=seq_len,
            grad_accum_steps=1,
            mixed_precision="bf16" if device.type == "cuda" else "fp32",
            device=str(device),
            log_interval=1,
            eval_interval=max(1, args.smoke_max_steps),
            save_interval=max(1, args.smoke_max_steps),
            max_steps=args.smoke_max_steps,
            max_minutes=args.smoke_minutes,
        )
        trainer = KerbalTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            config=pre_cfg,
            budget_config=BudgetConfig(
                max_steps=args.smoke_max_steps,
                max_minutes=args.smoke_minutes,
            ),
            model_config_dict=model_cfg.to_dict(),
        )
        smoke_summary = trainer.train()
    finally:
        train_loader.close()
        val_loader.close()

    # Export smoke-trained model to .bitbin (T5_160), verify, reload BP2_200, and benchmark vs BF16.
    bitbin_path = out_dir / f"{model_cfg.name}_smoke.bitbin"
    export_bitbin(model, bitbin_path, fmt="T5_160", dense_dtype="float16")
    header = verify_bitbin(bitbin_path)

    ctx_lengths = _resolve_context_lengths(args.context_lengths, device)
    bitbin_engine = KerbalEngine.from_bitbin(
        bitbin_path,
        runtime_format="BP2_200",
        device=device,
        use_cuda_graph=(device.type == "cuda"),
    )
    bf16_model = model.to(device).eval()
    bf16_engine = KerbalEngine(
        bf16_model,
        model_config=model_cfg,
        device=device,
        dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        use_cuda_graph=False,
    )
    bench_report = compare_bitbin_vs_bf16(
        bitbin_engine,
        bf16_engine,
        context_lengths=ctx_lengths,
        batch_size=1,
        decode_tokens=args.decode_tokens,
        warmup_iters=1 if device.type == "cuda" else 0,
        measure_iters=2 if device.type == "cuda" else 1,
    )
    print(bench_report["markdown"])

    return {
        "smoke_train": smoke_summary,
        "bitbin_sha256": header.sha256,
        "bitbin_total_bytes": header.total_bytes,
        "bench": bench_report,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="colab-wave2-verify",
        description="Run Kerbal Wave 2 GPU verification, smoke training, and e2e benchmarks.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/nano_150m.yaml",
        help="Path to YAML config or preset shorthand (e.g. nano-150m, mini-500m, base-1.5b).",
    )
    parser.add_argument("--out-dir", type=str, default="out/wave2_verify")
    parser.add_argument("--smoke-minutes", type=float, default=1.0)
    parser.add_argument("--smoke-max-steps", type=int, default=20)
    parser.add_argument("--context-lengths", type=str, default="2048,32768")
    parser.add_argument("--decode-tokens", type=int, default=32)
    parser.add_argument("--skip-pytest", action="store_true")
    parser.add_argument(
        "--no-install-ninja",
        action="store_true",
        help="Do not auto-install ninja via pip if missing on a CUDA runtime.",
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--unassign-on-exit", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "wave2_report.json"

    report: dict[str, Any] = {
        "status": "running",
        "config": args.config,
        "env": None,
        "pytest": None,
        "cuda_checks": None,
        "smoke_and_bench": None,
        "error": None,
    }
    exit_code = 0

    try:
        if torch.cuda.is_available() and not args.no_install_ninja and shutil.which("ninja") is None:
            ninja_setup = _ensure_ninja()
            print(f"=== Ninja setup: {json.dumps(ninja_setup, sort_keys=True)} ===")

        report["env"] = _probe_environment()
        print("=== Environment ===")
        print(json.dumps(report["env"], indent=2, sort_keys=True))

        if report["env"]["tritcore"] != "0.2.0":
            print(
                f"WARNING: expected tritcore==0.2.0, found {report['env']['tritcore']!r}",
                file=sys.stderr,
            )

        if not args.skip_pytest:
            print("=== Running pytest -v tests/ ===")
            report["pytest"] = _run_pytest()
            if not report["pytest"]["passed"]:
                raise RuntimeError("pytest suite failed; aborting remaining Wave 2 stages.")

        device = (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if args.device == "auto"
            else torch.device(args.device)
        )
        model_cfg, train_cfg, _infer_cfg = load_config(args.config)

        if device.type == "cuda" and torch.cuda.is_available():
            print("=== Running CUDA Verification Checks ===")
            with tempfile.TemporaryDirectory() as tmp:
                report["cuda_checks"] = _run_cuda_checks(model_cfg, Path(tmp))
            print(json.dumps(report["cuda_checks"], indent=2, sort_keys=True))

        print(f"=== Running {args.smoke_minutes:.1f}m Synthetic QAT Smoke Train + Bench ===")
        report["smoke_and_bench"] = _run_smoke_train_and_bench(
            args, model_cfg, train_cfg, device, out_dir
        )
        report["status"] = "passed"
    except Exception as exc:
        exit_code = 1
        report["status"] = "failed"
        report["error"] = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }
        print(f"ERROR: {exc}", file=sys.stderr)
    finally:
        report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"=== Wave 2 Report ({report['status']}) -> {report_path} ===")
        if args.unassign_on_exit:
            unassign_colab_runtime()

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
