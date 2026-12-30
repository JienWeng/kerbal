"""End-to-end throughput, VRAM, and energy (mJ/token) benchmark harness."""

from __future__ import annotations

import argparse
import json
import threading
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from kerbal.infer.engine import GenerationConfig, KerbalEngine


class PowerMonitor:
    """Optional NVML power/energy monitor returning watts and joules on CUDA."""

    def __init__(self, device_index: int = 0, poll_interval_s: float = 0.02) -> None:
        self.device_index = int(device_index)
        self.poll_interval_s = float(poll_interval_s)
        self._pynvml: Any | None = None
        self._handle: Any | None = None
        self._start_energy_mj: int | None = None
        self._end_energy_mj: int | None = None
        self._samples_w: list[float] = []
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._t0 = 0.0
        self._t1 = 0.0
        self.available = False
        self.total_joules: float | None = None
        self.avg_watts: float | None = None

    def _poll(self) -> None:
        while not self._stop_event.wait(self.poll_interval_s):
            try:
                mw = float(self._pynvml.nvmlDeviceGetPowerUsage(self._handle))
                self._samples_w.append(mw / 1000.0)
            except Exception:
                break

    def __enter__(self) -> PowerMonitor:
        self._t0 = time.monotonic()
        if not torch.cuda.is_available():
            return self
        try:
            import pynvml  # type: ignore[import-not-found]

            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
            self._pynvml = pynvml
            self._handle = handle
            self.available = True
            try:
                self._start_energy_mj = int(pynvml.nvmlDeviceGetTotalEnergyConsumption(handle))
            except Exception:
                self._start_energy_mj = None
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._poll, daemon=True)
            self._thread.start()
        except Exception:
            self.available = False
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> bool:
        self._t1 = time.monotonic()
        if not self.available:
            return False
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        try:
            if self._start_energy_mj is not None:
                self._end_energy_mj = int(self._pynvml.nvmlDeviceGetTotalEnergyConsumption(self._handle))
                delta_mj = self._end_energy_mj - self._start_energy_mj
                if delta_mj >= 0:
                    self.total_joules = delta_mj / 1000.0
        except Exception:
            pass

        elapsed = max(1e-9, self._t1 - self._t0)
        if self._samples_w:
            self.avg_watts = sum(self._samples_w) / float(len(self._samples_w))
            if self.total_joules is None:
                self.total_joules = self.avg_watts * elapsed
        elif self.total_joules is not None:
            self.avg_watts = self.total_joules / elapsed
        return False


@dataclass(frozen=True)
class BenchResult:
    """Single benchmark measurement row."""

    label: str
    context_len: int
    batch_size: int
    decode_tokens: int
    prefill_tok_per_sec: float
    decode_tok_per_sec: float
    e2e_tok_per_sec: float
    peak_vram_mb: float
    avg_watts: float | None
    mj_per_token: float | None
    used_cuda_graph: bool


def _sync(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


@torch.no_grad()
def benchmark_engine(
    engine: KerbalEngine,
    *,
    label: str,
    context_lengths: Sequence[int] = (2048, 32768),
    batch_size: int = 1,
    decode_tokens: int = 64,
    warmup_iters: int = 1,
    measure_iters: int = 3,
    vocab_size: int | None = None,
    seed: int = 0,
) -> list[BenchResult]:
    """Benchmark prefill, decode, e2e ``tok/s``, peak VRAM (MB), and ``mJ/token``."""
    if vocab_size is None:
        cfg = engine.model_config
        inferred = cfg.get("vocab_size") if isinstance(cfg, dict) else getattr(cfg, "vocab_size", None)
        eff_vocab = int(inferred) if inferred is not None else 32000
    else:
        eff_vocab = int(vocab_size)
    results: list[BenchResult] = []
    gen = torch.Generator(device="cpu").manual_seed(seed)

    for ctx_len in context_lengths:
        prompt = torch.randint(
            0, eff_vocab, (batch_size, int(ctx_len)), dtype=torch.long, generator=gen
        ).to(engine.device)

        # Warmup runs
        for _ in range(max(0, warmup_iters)):
            cache = engine._allocate_cache(batch_size, int(ctx_len) + decode_tokens)
            if cache is not None and hasattr(cache, "reset"):
                cache.reset()
            _logits, cache = engine.prefill(prompt, cache=cache)
            _sync(engine.device)

        if engine.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(engine.device)

        prefill_times: list[float] = []
        decode_times: list[float] = []
        e2e_times: list[float] = []
        watts_list: list[float] = []
        joules_total = 0.0
        has_energy = False

        dev_idx = engine.device.index or 0
        iters = max(1, measure_iters)
        for _ in range(iters):
            with PowerMonitor(device_index=dev_idx) as pm:
                t0 = time.perf_counter()
                cache = engine._allocate_cache(batch_size, int(ctx_len) + decode_tokens)
                if cache is not None and hasattr(cache, "reset"):
                    cache.reset()
                _logits, cache = engine.prefill(prompt, cache=cache)
                _sync(engine.device)
                t1 = time.perf_counter()

                gen_cfg = GenerationConfig(
                    max_new_tokens=decode_tokens,
                    temperature=0.0,
                    use_cuda_graph=engine.use_cuda_graph,
                )
                for _tok in engine.generate_tokens(prompt, gen_config=gen_cfg):
                    pass
                _sync(engine.device)
                t2 = time.perf_counter()

            # e2e_dt is total wall time including generation; decode_dt approximates decode-only portion.
            prefill_dt = max(1e-9, t1 - t0)
            full_gen_dt = max(1e-9, t2 - t1)
            decode_dt = max(1e-9, full_gen_dt - prefill_dt) if full_gen_dt > prefill_dt else full_gen_dt

            prefill_times.append(prefill_dt)
            decode_times.append(decode_dt)
            e2e_times.append(full_gen_dt)

            if pm.avg_watts is not None:
                watts_list.append(pm.avg_watts)
            if pm.total_joules is not None:
                joules_total += pm.total_joules
                has_energy = True

        avg_prefill_dt = sum(prefill_times) / float(iters)
        avg_decode_dt = sum(decode_times) / float(iters)
        avg_e2e_dt = sum(e2e_times) / float(iters)

        prompt_toks = float(batch_size * int(ctx_len))
        dec_toks = float(batch_size * int(decode_tokens))
        total_toks_all_iters = float(iters) * (prompt_toks + dec_toks)

        peak_vram_mb = (
            float(torch.cuda.max_memory_allocated(engine.device)) / (1024.0 * 1024.0)
            if engine.device.type == "cuda" and torch.cuda.is_available()
            else 0.0
        )
        avg_watts = (sum(watts_list) / float(len(watts_list))) if watts_list else None
        mj_per_tok = (
            (joules_total * 1000.0) / total_toks_all_iters
            if has_energy and total_toks_all_iters > 0
            else None
        )

        results.append(
            BenchResult(
                label=label,
                context_len=int(ctx_len),
                batch_size=int(batch_size),
                decode_tokens=int(decode_tokens),
                prefill_tok_per_sec=prompt_toks / avg_prefill_dt,
                decode_tok_per_sec=dec_toks / avg_decode_dt,
                e2e_tok_per_sec=(prompt_toks + dec_toks) / avg_e2e_dt,
                peak_vram_mb=peak_vram_mb,
                avg_watts=avg_watts,
                mj_per_token=mj_per_tok,
                used_cuda_graph=bool(engine.used_cuda_graph),
            )
        )
    return results


def compare_bitbin_vs_bf16(
    bitbin_engine: KerbalEngine,
    bf16_engine: KerbalEngine,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run head-to-head benchmark comparison between ``.bitbin`` and BF16 baseline."""
    bitbin_results = benchmark_engine(bitbin_engine, label="kerbal_bitbin", **kwargs)
    bf16_results = benchmark_engine(bf16_engine, label="bf16_baseline", **kwargs)
    all_results = bitbin_results + bf16_results
    return {
        "results": [asdict(r) for r in all_results],
        "markdown": format_bench_markdown(all_results),
    }


def format_bench_markdown(results: Sequence[BenchResult]) -> str:
    lines = [
        "| Label | Context | Batch | Decode Tok | Prefill tok/s | Decode tok/s | E2E tok/s | Peak VRAM (MB) | Watts | mJ/tok | CUDA Graph |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for r in results:
        watts_s = f"{r.avg_watts:.1f}" if r.avg_watts is not None else "n/a"
        mj_s = f"{r.mj_per_token:.2f}" if r.mj_per_token is not None else "n/a"
        lines.append(
            f"| {r.label} | {r.context_len} | {r.batch_size} | {r.decode_tokens} | "
            f"{r.prefill_tok_per_sec:.1f} | {r.decode_tok_per_sec:.1f} | {r.e2e_tok_per_sec:.1f} | "
            f"{r.peak_vram_mb:.1f} | {watts_s} | {mj_s} | {'yes' if r.used_cuda_graph else 'no'} |"
        )
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kerbal-bench",
        description="Benchmark Kerbal .bitbin (CUDA-Graph) vs BF16 baseline.",
    )
    parser.add_argument("--bitbin", type=str, required=True, help="Path to .bitbin checkpoint.")
    parser.add_argument("--bf16", type=str, default=None, help="Optional path to BF16 .pt baseline.")
    parser.add_argument("--context-lengths", type=str, default="2048,32768")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--decode-tokens", type=int, default=64)
    parser.add_argument("--warmup-iters", type=int, default=1)
    parser.add_argument("--measure-iters", type=int, default=3)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output", type=str, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    ctx_lengths = [int(x.strip()) for x in args.context_lengths.split(",") if x.strip()]
    bitbin_engine = KerbalEngine.from_bitbin(args.bitbin, device=device, use_cuda_graph=True)

    kwargs: dict[str, Any] = {
        "context_lengths": ctx_lengths,
        "batch_size": args.batch_size,
        "decode_tokens": args.decode_tokens,
        "warmup_iters": args.warmup_iters,
        "measure_iters": args.measure_iters,
    }
    if args.bf16:
        from kerbal.model.modeling_kerbal import KerbalForCausalLM  # type: ignore[import-not-found]

        payload = torch.load(args.bf16, map_location=device, weights_only=False)
        model_cfg = payload.get("model_config") if isinstance(payload, dict) else None
        bf16_model = KerbalForCausalLM(model_cfg)
        bf16_model.load_state_dict(
            payload["model"] if isinstance(payload, dict) and "model" in payload else payload
        )
        bf16_engine = KerbalEngine(bf16_model, model_config=model_cfg, device=device, use_cuda_graph=False)
        report = compare_bitbin_vs_bf16(bitbin_engine, bf16_engine, **kwargs)
        md = report["markdown"]
    else:
        results = benchmark_engine(bitbin_engine, label="kerbal_bitbin", **kwargs)
        md = format_bench_markdown(results)
        report = {"results": [asdict(r) for r in results], "markdown": md}

    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
