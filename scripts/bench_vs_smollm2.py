#!/usr/bin/env python3
"""Head-to-head benchmark: Kerbal nano-150M (.bitbin bf16/int8) vs HuggingFaceTB/SmolLM2-135M.

Measures on the exact same GPU (L4 / RTX 3050 / etc.):
- Disk size (MB)
- Peak VRAM (MB), Prefill tok/s, Decode tok/s, GPU Watts, and mJ/tok at 2K / 8K / 32K
- Held-out validation PPL on ``val_00000.bin`` (when ``--val-bin`` is provided)
- Zero-shot ``hellaswag`` / ``arc_easy`` / ``piqa`` via ``kerbal.eval.harness`` (when ``--run-evals``)
- Needle-in-a-Haystack retrieval at 2K / 8K / 32K
- Side-by-side sample Python & chat completions

Outputs a structured JSON report and clean Markdown tables.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from kerbal.data.prepare_shards import load_tokenizer
from kerbal.eval.bench_e2e import PowerMonitor, benchmark_engine
from kerbal.eval.harness import (
    MCTask,
    _build_haystack_prompt,
    evaluate_multiple_choice,
    evaluate_needle_in_haystack,
    load_mc_benchmark,
)
from kerbal.infer.cli import _build_chat_prompt, _resolve_eos_token_id
from kerbal.infer.engine import GenerationConfig, KerbalEngine

DEFAULT_SAMPLE_PROMPTS: list[dict[str, Any]] = [
    {
        "name": "python_fibonacci",
        "kind": "code",
        "messages": [
            {"role": "system", "content": "You are a concise Python coding assistant."},
            {"role": "user", "content": "Write a Python function `fib(n)` returning the nth Fibonacci number."},
        ],
    },
    {
        "name": "chat_explain_kv_cache",
        "kind": "chat",
        "messages": [
            {"role": "system", "content": "You are a concise technical assistant."},
            {"role": "user", "content": "In two sentences, why does a KV cache speed up LLM decoding?"},
        ],
    },
]

MC_TASKS: tuple[MCTask, ...] = ("hellaswag", "arc_easy", "piqa")


@dataclass
class ThroughputRow:
    """Throughput, VRAM, and energy row for a single (model, context_len) point."""

    model: str
    context_len: int
    decode_tokens: int
    prefill_tok_per_sec: float | None
    decode_tok_per_sec: float | None
    peak_vram_mb: float | None
    avg_watts: float | None
    mj_per_token: float | None
    used_cuda_graph: bool
    error: str | None = None


class _HFLogitsAdapter(nn.Module):
    """Wrap a Hugging Face CausalLM so ``kerbal.eval.harness`` gets ``{'logits': ...}``."""

    def __init__(self, hf_model: nn.Module) -> None:
        super().__init__()
        self.hf_model = hf_model

    def forward(self, input_ids: Tensor, cache: Any | None = None) -> dict[str, Tensor]:
        out = self.hf_model(input_ids=input_ids, use_cache=False)
        return {"logits": out.logits}


class _HFTokenizerAdapter:
    """Adapt a Hugging Face tokenizer to the ``encode``/``decode`` interface expected by harness."""

    def __init__(self, hf_tokenizer: Any) -> None:
        self._tok = hf_tokenizer
        self.bos_id = getattr(hf_tokenizer, "bos_token_id", 1) or 1
        self.eos_id = getattr(hf_tokenizer, "eos_token_id", 2) or 2

    def encode(self, text: str) -> list[int]:
        return [int(t) for t in self._tok.encode(text, add_special_tokens=False)]

    def decode(self, ids: Sequence[int]) -> str:
        return str(self._tok.decode(list(ids), skip_special_tokens=True))


def _sync(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _cleanup_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _parse_int_list(spec: str) -> list[int]:
    return [int(x.strip()) for x in spec.split(",") if x.strip()]


def _parse_float_list(spec: str) -> list[float]:
    return [float(x.strip()) for x in spec.split(",") if x.strip()]


def _gpu_info(device: torch.device) -> dict[str, Any]:
    if device.type == "cuda" and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(device)
        return {
            "device": str(device),
            "name": props.name,
            "total_vram_mb": round(props.total_memory / (1024.0 * 1024.0), 1),
            "cuda_version": torch.version.cuda,
        }
    return {"device": str(device), "name": "cpu", "total_vram_mb": 0.0, "cuda_version": None}


def _resolve_val_bin_path(val_bin: str | Path) -> Path:
    p = Path(val_bin)
    if p.is_file():
        return p
    if p.is_dir():
        candidates = sorted(p.glob("val_*.bin"))
        if candidates:
            return candidates[0]
    raise FileNotFoundError(f"Could not find validation .bin file at {val_bin!r}.")


@torch.no_grad()
def evaluate_val_bin_ppl_kerbal(
    model: nn.Module,
    val_bin_path: Path,
    *,
    seq_len: int = 512,
    max_batches: int = 16,
    device: torch.device,
) -> dict[str, float]:
    """Compute held-out validation loss and perplexity on a raw uint16 ``.bin`` shard."""
    tokens = np.memmap(val_bin_path, dtype=np.uint16, mode="r")
    stride = seq_len + 1
    total_seqs = min(max_batches, max(0, (len(tokens) - 1) // stride))
    if total_seqs == 0:
        return {"val_loss": float("nan"), "val_ppl": float("nan"), "num_tokens": 0.0}

    model.eval()
    total_nll = 0.0
    total_tokens = 0
    for i in range(total_seqs):
        start = i * stride
        chunk = torch.from_numpy(np.asarray(tokens[start : start + stride], dtype=np.int64)).unsqueeze(0).to(device)
        inp = chunk[:, :-1]
        tgt = chunk[:, 1:]
        try:
            out = model(inp, cache=None)
        except TypeError:
            out = model(inp)
        logits = out["logits"] if isinstance(out, dict) else out
        loss_sum = F.cross_entropy(
            logits.float().reshape(-1, logits.size(-1)),
            tgt.reshape(-1),
            reduction="sum",
        )
        total_nll += float(loss_sum.item())
        total_tokens += int(tgt.numel())

    mean_loss = total_nll / float(max(1, total_tokens))
    return {
        "val_loss": mean_loss,
        "val_ppl": math.exp(min(20.0, mean_loss)),
        "num_tokens": float(total_tokens),
    }


@torch.no_grad()
def evaluate_val_bin_ppl_hf(
    hf_model: nn.Module,
    hf_tokenizer: Any,
    kerbal_tokenizer: Any,
    val_bin_path: Path,
    *,
    seq_len: int = 512,
    max_batches: int = 16,
    device: torch.device,
) -> dict[str, float]:
    """Decode held-out ``val_00000.bin`` chunks with Kerbal's tokenizer and score on HF model."""
    tokens = np.memmap(val_bin_path, dtype=np.uint16, mode="r")
    stride = seq_len + 1
    total_seqs = min(max_batches, max(0, (len(tokens) - 1) // stride))
    if total_seqs == 0:
        return {"val_loss": float("nan"), "val_ppl": float("nan"), "num_tokens": 0.0}

    hf_model.eval()
    total_nll = 0.0
    total_tokens = 0
    for i in range(total_seqs):
        start = i * stride
        raw_ids = tokens[start : start + stride].tolist()
        text = kerbal_tokenizer.decode(raw_ids)
        hf_ids = hf_tokenizer.encode(text, add_special_tokens=False)
        if len(hf_ids) < 2:
            continue
        hf_ids = hf_ids[: seq_len + 1]
        chunk = torch.tensor([hf_ids], dtype=torch.long, device=device)
        inp = chunk[:, :-1]
        tgt = chunk[:, 1:]
        logits = hf_model(input_ids=inp, use_cache=False).logits
        loss_sum = F.cross_entropy(
            logits.float().reshape(-1, logits.size(-1)),
            tgt.reshape(-1),
            reduction="sum",
        )
        total_nll += float(loss_sum.item())
        total_tokens += int(tgt.numel())

    if total_tokens == 0:
        return {"val_loss": float("nan"), "val_ppl": float("nan"), "num_tokens": 0.0}
    mean_loss = total_nll / float(total_tokens)
    return {
        "val_loss": mean_loss,
        "val_ppl": math.exp(min(20.0, mean_loss)),
        "num_tokens": float(total_tokens),
    }


def _hf_disk_size_mb(model_id: str, hf_model: nn.Module) -> float:
    try:
        from huggingface_hub import snapshot_download

        local_dir = Path(snapshot_download(model_id, local_files_only=True))
        weight_files = list(local_dir.glob("*.safetensors")) + list(local_dir.glob("*.bin"))
        if weight_files:
            return sum(f.stat().st_size for f in weight_files) / (1024.0 * 1024.0)
    except Exception:
        pass
    total_bytes = sum(p.numel() * p.element_size() for p in hf_model.parameters())
    total_bytes += sum(b.numel() * b.element_size() for b in hf_model.buffers())
    return total_bytes / (1024.0 * 1024.0)


@torch.no_grad()
def benchmark_smollm2_throughput(
    hf_model: nn.Module,
    *,
    label: str,
    context_lengths: Sequence[int],
    decode_tokens: int,
    warmup_iters: int,
    measure_iters: int,
    device: torch.device,
    seed: int = 0,
) -> list[ThroughputRow]:
    """Measure prefill/decode tok/s, peak VRAM, GPU Watts, and mJ/tok for SmolLM2-135M."""
    vocab_size = int(getattr(hf_model.config, "vocab_size", 49152))
    rows: list[ThroughputRow] = []
    gen = torch.Generator(device="cpu").manual_seed(seed)
    dev_idx = device.index or 0

    for ctx_len in context_lengths:
        prompt = torch.randint(0, vocab_size, (1, int(ctx_len)), dtype=torch.long, generator=gen).to(device)
        try:
            for _ in range(max(0, warmup_iters)):
                out = hf_model(input_ids=prompt, use_cache=True)
                _ = out.logits[:, -1, :]
                _sync(device)

            if device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(device)

            prefill_times: list[float] = []
            decode_times: list[float] = []
            watts_list: list[float] = []
            joules_total = 0.0
            has_energy = False

            iters = max(1, measure_iters)
            for _ in range(iters):
                with PowerMonitor(device_index=dev_idx) as pm:
                    t0 = time.perf_counter()
                    out = hf_model(input_ids=prompt, use_cache=True)
                    past = out.past_key_values
                    next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                    _sync(device)
                    t1 = time.perf_counter()

                    for _step in range(max(0, decode_tokens - 1)):
                        out = hf_model(input_ids=next_tok, past_key_values=past, use_cache=True)
                        past = out.past_key_values
                        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                    _sync(device)
                    t2 = time.perf_counter()

                prefill_times.append(max(1e-9, t1 - t0))
                decode_times.append(max(1e-9, t2 - t1))
                if pm.avg_watts is not None:
                    watts_list.append(pm.avg_watts)
                if pm.total_joules is not None:
                    joules_total += pm.total_joules
                    has_energy = True

            avg_prefill = sum(prefill_times) / float(iters)
            avg_decode = sum(decode_times) / float(iters)
            total_toks_all = float(iters) * float(int(ctx_len) + int(decode_tokens))
            peak_vram_mb = (
                float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
                if device.type == "cuda" and torch.cuda.is_available()
                else 0.0
            )
            avg_watts = (sum(watts_list) / float(len(watts_list))) if watts_list else None
            mj_per_tok = (
                (joules_total * 1000.0) / total_toks_all if has_energy and total_toks_all > 0 else None
            )
            rows.append(
                ThroughputRow(
                    model=label,
                    context_len=int(ctx_len),
                    decode_tokens=int(decode_tokens),
                    prefill_tok_per_sec=float(ctx_len) / avg_prefill,
                    decode_tok_per_sec=float(decode_tokens) / avg_decode,
                    peak_vram_mb=peak_vram_mb,
                    avg_watts=avg_watts,
                    mj_per_token=mj_per_tok,
                    used_cuda_graph=False,
                )
            )
        except RuntimeError as exc:
            _cleanup_gpu()
            rows.append(
                ThroughputRow(
                    model=label,
                    context_len=int(ctx_len),
                    decode_tokens=int(decode_tokens),
                    prefill_tok_per_sec=None,
                    decode_tok_per_sec=None,
                    peak_vram_mb=None,
                    avg_watts=None,
                    mj_per_token=None,
                    used_cuda_graph=False,
                    error=str(exc),
                )
            )
    return rows


@torch.no_grad()
def evaluate_niah_smollm2(
    hf_model: nn.Module,
    hf_tokenizer: Any,
    *,
    context_lengths: Sequence[int],
    depths: Sequence[float],
    max_new_tokens: int = 16,
    device: torch.device,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Needle-in-a-Haystack retrieval on SmolLM2 with graceful OOM/max-context handling."""
    tok_adapter = _HFTokenizerAdapter(hf_tokenizer)
    rng = random.Random(seed)
    results: list[dict[str, Any]] = []
    hits = 0
    total = 0

    for ctx_len in context_lengths:
        for depth in depths:
            passkey = str(rng.randint(100000, 999999))
            prompt_ids = _build_haystack_prompt(tok_adapter, int(ctx_len), float(depth), passkey)
            inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)
            try:
                out = hf_model.generate(
                    inp,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=hf_tokenizer.eos_token_id,
                )
                new_ids = out[0, len(prompt_ids) :].tolist()
                reply = tok_adapter.decode(new_ids)
                matched = passkey in reply
                error = None
            except RuntimeError as exc:
                _cleanup_gpu()
                reply = ""
                matched = False
                error = str(exc)
            hits += int(matched)
            total += 1
            entry: dict[str, Any] = {
                "context_len": int(ctx_len),
                "depth": float(depth),
                "passkey": passkey,
                "reply": reply,
                "matched": bool(matched),
            }
            if error is not None:
                entry["error"] = error
            results.append(entry)

    return {
        "accuracy": (float(hits) / float(total)) if total > 0 else 0.0,
        "hits": hits,
        "total": total,
        "results": results,
    }


def _generate_kerbal_samples(engine: KerbalEngine, max_new_tokens: int = 96) -> dict[str, str]:
    eos_id = _resolve_eos_token_id(engine.tokenizer)
    gen_cfg = GenerationConfig(
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        eos_token_id=eos_id,
        use_cuda_graph=engine.use_cuda_graph,
    )
    outputs: dict[str, str] = {}
    for sample in DEFAULT_SAMPLE_PROMPTS:
        prompt = _build_chat_prompt(sample["messages"])
        pieces: list[str] = []
        for piece in engine.stream_text(prompt, gen_config=gen_cfg):
            if piece == "<|eos|>":
                break
            pieces.append(piece)
        outputs[str(sample["name"])] = "".join(pieces).strip()
    return outputs


@torch.no_grad()
def _generate_smollm2_samples(
    hf_model: nn.Module,
    hf_tokenizer: Any,
    device: torch.device,
    max_new_tokens: int = 96,
) -> dict[str, str]:
    outputs: dict[str, str] = {}
    for sample in DEFAULT_SAMPLE_PROMPTS:
        if hasattr(hf_tokenizer, "apply_chat_template") and getattr(hf_tokenizer, "chat_template", None):
            prompt = hf_tokenizer.apply_chat_template(
                sample["messages"],
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            prompt = _build_chat_prompt(sample["messages"])
        inp = hf_tokenizer(prompt, return_tensors="pt").to(device)
        out = hf_model.generate(
            **inp,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=hf_tokenizer.eos_token_id,
        )
        new_ids = out[0, inp["input_ids"].shape[1] :].tolist()
        outputs[str(sample["name"])] = str(hf_tokenizer.decode(new_ids, skip_special_tokens=True)).strip()
    return outputs


def _benchmark_kerbal_variant(
    label: str,
    bitbin_path: Path,
    *,
    tokenizer: Any,
    device: torch.device,
    context_lengths: Sequence[int],
    decode_tokens: int,
    warmup_iters: int,
    measure_iters: int,
    val_bin_path: Path | None,
    val_seq_len: int,
    val_max_batches: int,
    mc_datasets: dict[MCTask, list[Any]] | None,
    niah_lengths: Sequence[int] | None,
    niah_depths: Sequence[float],
    sample_max_tokens: int,
) -> dict[str, Any]:
    _cleanup_gpu()
    disk_mb = bitbin_path.stat().st_size / (1024.0 * 1024.0)
    engine = KerbalEngine.from_bitbin(
        bitbin_path,
        tokenizer=tokenizer,
        device=device,
        use_cuda_graph=True,
    )

    throughput_rows: list[ThroughputRow] = []
    for ctx_len in context_lengths:
        try:
            res = benchmark_engine(
                engine,
                label=label,
                context_lengths=[int(ctx_len)],
                batch_size=1,
                decode_tokens=decode_tokens,
                warmup_iters=warmup_iters,
                measure_iters=measure_iters,
            )[0]
            throughput_rows.append(
                ThroughputRow(
                    model=label,
                    context_len=res.context_len,
                    decode_tokens=res.decode_tokens,
                    prefill_tok_per_sec=res.prefill_tok_per_sec,
                    decode_tok_per_sec=res.decode_tok_per_sec,
                    peak_vram_mb=res.peak_vram_mb,
                    avg_watts=res.avg_watts,
                    mj_per_token=res.mj_per_token,
                    used_cuda_graph=res.used_cuda_graph,
                )
            )
        except RuntimeError as exc:
            _cleanup_gpu()
            throughput_rows.append(
                ThroughputRow(
                    model=label,
                    context_len=int(ctx_len),
                    decode_tokens=decode_tokens,
                    prefill_tok_per_sec=None,
                    decode_tok_per_sec=None,
                    peak_vram_mb=None,
                    avg_watts=None,
                    mj_per_token=None,
                    used_cuda_graph=False,
                    error=str(exc),
                )
            )

    val_ppl = None
    if val_bin_path is not None:
        val_ppl = evaluate_val_bin_ppl_kerbal(
            engine.model,
            val_bin_path,
            seq_len=val_seq_len,
            max_batches=val_max_batches,
            device=device,
        )

    evals: dict[str, Any] | None = None
    if mc_datasets is not None:
        evals = {}
        for task, items in mc_datasets.items():
            evals[task] = evaluate_multiple_choice(engine.model, tokenizer, items, device=device)

    niah = None
    if niah_lengths:
        niah = evaluate_needle_in_haystack(
            engine,
            tokenizer,
            context_lengths=niah_lengths,
            depths=niah_depths,
        )

    samples = _generate_kerbal_samples(engine, max_new_tokens=sample_max_tokens)

    del engine
    _cleanup_gpu()
    return {
        "label": label,
        "path": str(bitbin_path),
        "disk_size_mb": round(disk_mb, 2),
        "throughput": [asdict(r) for r in throughput_rows],
        "val_ppl": val_ppl,
        "evals": evals,
        "niah": niah,
        "samples": samples,
    }


def _benchmark_smollm2(
    model_id: str,
    *,
    kerbal_tokenizer: Any,
    device: torch.device,
    context_lengths: Sequence[int],
    decode_tokens: int,
    warmup_iters: int,
    measure_iters: int,
    val_bin_path: Path | None,
    val_seq_len: int,
    val_max_batches: int,
    mc_datasets: dict[MCTask, list[Any]] | None,
    niah_lengths: Sequence[int] | None,
    niah_depths: Sequence[float],
    sample_max_tokens: int,
) -> dict[str, Any]:
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Benchmarking SmolLM2-135M requires the 'transformers' package. "
            "Install it (`pip install transformers`) or pass --skip-smollm2."
        ) from exc

    _cleanup_gpu()
    dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    hf_tokenizer = AutoTokenizer.from_pretrained(model_id)
    hf_model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(device)
    hf_model.eval()
    disk_mb = _hf_disk_size_mb(model_id, hf_model)

    throughput_rows = benchmark_smollm2_throughput(
        hf_model,
        label="smollm2_135m",
        context_lengths=context_lengths,
        decode_tokens=decode_tokens,
        warmup_iters=warmup_iters,
        measure_iters=measure_iters,
        device=device,
    )

    val_ppl = None
    if val_bin_path is not None:
        val_ppl = evaluate_val_bin_ppl_hf(
            hf_model,
            hf_tokenizer,
            kerbal_tokenizer,
            val_bin_path,
            seq_len=val_seq_len,
            max_batches=val_max_batches,
            device=device,
        )

    evals: dict[str, Any] | None = None
    if mc_datasets is not None:
        adapter_model = _HFLogitsAdapter(hf_model)
        adapter_tok = _HFTokenizerAdapter(hf_tokenizer)
        evals = {}
        for task, items in mc_datasets.items():
            evals[task] = evaluate_multiple_choice(adapter_model, adapter_tok, items, device=device)

    niah = None
    if niah_lengths:
        niah = evaluate_niah_smollm2(
            hf_model,
            hf_tokenizer,
            context_lengths=niah_lengths,
            depths=niah_depths,
            device=device,
        )

    samples = _generate_smollm2_samples(hf_model, hf_tokenizer, device, max_new_tokens=sample_max_tokens)

    del hf_model
    _cleanup_gpu()
    return {
        "label": "smollm2_135m",
        "model_id": model_id,
        "disk_size_mb": round(disk_mb, 2),
        "throughput": [asdict(r) for r in throughput_rows],
        "val_ppl": val_ppl,
        "evals": evals,
        "niah": niah,
        "samples": samples,
    }


def _fmt_opt(val: float | None, fmt: str = ".1f") -> str:
    return format(val, fmt) if val is not None and not math.isnan(val) else "n/a"


def format_markdown_report(report: dict[str, Any]) -> str:
    """Format the structured benchmark JSON report as clean Markdown tables."""
    gpu = report.get("gpu", {})
    lines = [
        "# Kerbal nano-150M vs SmolLM2-135M Benchmark",
        "",
        f"- **Device**: `{gpu.get('name', 'unknown')}` (`{gpu.get('device', 'cpu')}`)",
        "",
        "## 1. Disk Size, Throughput, Peak VRAM & Energy",
        "",
        "| Model | Disk (MB) | Context | Prefill tok/s | Decode tok/s | Peak VRAM (MB) | Watts | mJ/tok | CUDA Graph | Status |",
        "|---|---:|---:|---:|---:|---:|---:|---:|:---:|---|",
    ]

    models: list[dict[str, Any]] = report.get("models", [])
    for m in models:
        disk_s = _fmt_opt(m.get("disk_size_mb"), ".2f")
        for row in m.get("throughput", []):
            status = "ok" if not row.get("error") else f"err: {str(row['error'])[:48]}"
            lines.append(
                f"| {row['model']} | {disk_s} | {row['context_len']} | "
                f"{_fmt_opt(row.get('prefill_tok_per_sec'))} | "
                f"{_fmt_opt(row.get('decode_tok_per_sec'))} | "
                f"{_fmt_opt(row.get('peak_vram_mb'))} | "
                f"{_fmt_opt(row.get('avg_watts'))} | "
                f"{_fmt_opt(row.get('mj_per_token'), '.2f')} | "
                f"{'yes' if row.get('used_cuda_graph') else 'no'} | {status} |"
            )

    has_quality = any(m.get("val_ppl") or m.get("evals") or m.get("niah") for m in models)
    if has_quality:
        lines.extend(
            [
                "",
                "## 2. Quality, Zero-Shot Evals & NIAH",
                "",
                "| Model | Val PPL | HellaSwag | ARC-Easy | PIQA | NIAH Acc |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for m in models:
            val_ppl = m.get("val_ppl", {}).get("val_ppl") if isinstance(m.get("val_ppl"), dict) else None
            ev = m.get("evals") or {}
            hs = ev.get("hellaswag", {}).get("acc_norm") if isinstance(ev.get("hellaswag"), dict) else None
            ae = ev.get("arc_easy", {}).get("acc_norm") if isinstance(ev.get("arc_easy"), dict) else None
            pq = ev.get("piqa", {}).get("acc_norm") if isinstance(ev.get("piqa"), dict) else None
            niah_acc = m.get("niah", {}).get("accuracy") if isinstance(m.get("niah"), dict) else None
            lines.append(
                f"| {m['label']} | {_fmt_opt(val_ppl, '.2f')} | {_fmt_opt(hs, '.3f')} | "
                f"{_fmt_opt(ae, '.3f')} | {_fmt_opt(pq, '.3f')} | {_fmt_opt(niah_acc, '.3f')} |"
            )

    if any(m.get("samples") for m in models):
        lines.extend(["", "## 3. Side-by-Side Sample Completions", ""])
        for sample in DEFAULT_SAMPLE_PROMPTS:
            sname = str(sample["name"])
            user_prompt = sample["messages"][-1]["content"]
            lines.append(f"### Prompt: `{sname}`")
            lines.append(f"> {user_prompt}")
            lines.append("")
            for m in models:
                reply = (m.get("samples") or {}).get(sname, "")
                lines.append(f"**{m['label']}**:")
                lines.append("```text")
                lines.append(reply)
                lines.append("```")
                lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bench_vs_smollm2.py",
        description="Head-to-head benchmark: Kerbal nano-150M (.bitbin bf16/int8) vs HuggingFaceTB/SmolLM2-135M.",
    )
    parser.add_argument("--kerbal-bf16", type=str, default=None, help="Path to Kerbal BF16-embedding .bitbin.")
    parser.add_argument("--kerbal-int8", type=str, default=None, help="Path to Kerbal INT8-embedding .bitbin.")
    parser.add_argument("--kerbal-tokenizer", type=str, default=None, help="Path to Kerbal tokenizer.json.")
    parser.add_argument(
        "--smollm2-id",
        type=str,
        default="HuggingFaceTB/SmolLM2-135M",
        help="Hugging Face model ID for SmolLM2 baseline.",
    )
    parser.add_argument("--skip-smollm2", action="store_true", help="Skip SmolLM2-135M baseline.")
    parser.add_argument("--context-lengths", type=str, default="2048,8192,32768")
    parser.add_argument("--decode-tokens", type=int, default=64)
    parser.add_argument("--warmup-iters", type=int, default=1)
    parser.add_argument("--measure-iters", type=int, default=3)
    parser.add_argument("--val-bin", type=str, default=None, help="Path to held-out val_00000.bin (or val dir).")
    parser.add_argument("--val-seq-len", type=int, default=512)
    parser.add_argument("--val-max-batches", type=int, default=16)
    parser.add_argument("--run-evals", action="store_true", help="Run zero-shot hellaswag, arc_easy, piqa.")
    parser.add_argument("--eval-max-samples", type=int, default=100)
    parser.add_argument("--niah-lengths", type=str, default="2048,8192,32768")
    parser.add_argument("--niah-depths", type=str, default="0.1,0.5,0.9")
    parser.add_argument("--skip-niah", action="store_true", help="Skip Needle-in-a-Haystack retrieval.")
    parser.add_argument("--sample-max-tokens", type=int, default=96)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output-json", type=str, default=None, help="Path to write JSON report.")
    parser.add_argument("--output-md", type=str, default=None, help="Path to write Markdown report.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if not args.kerbal_bf16 and not args.kerbal_int8 and args.skip_smollm2:
        parser.error("Provide at least one of --kerbal-bf16, --kerbal-int8, or omit --skip-smollm2.")

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    context_lengths = _parse_int_list(args.context_lengths)
    niah_lengths = None if args.skip_niah else _parse_int_list(args.niah_lengths)
    niah_depths = _parse_float_list(args.niah_depths)
    val_bin_path = _resolve_val_bin_path(args.val_bin) if args.val_bin else None
    kerbal_tokenizer = load_tokenizer(args.kerbal_tokenizer)

    mc_datasets: dict[MCTask, list[Any]] | None = None
    if args.run_evals:
        mc_datasets = {
            task: load_mc_benchmark(task, max_samples=args.eval_max_samples)
            for task in MC_TASKS
        }

    models_report: list[dict[str, Any]] = []
    for label, raw_path in (
        ("kerbal_nano150m_bf16", args.kerbal_bf16),
        ("kerbal_nano150m_int8", args.kerbal_int8),
    ):
        if raw_path:
            models_report.append(
                _benchmark_kerbal_variant(
                    label,
                    Path(raw_path),
                    tokenizer=kerbal_tokenizer,
                    device=device,
                    context_lengths=context_lengths,
                    decode_tokens=args.decode_tokens,
                    warmup_iters=args.warmup_iters,
                    measure_iters=args.measure_iters,
                    val_bin_path=val_bin_path,
                    val_seq_len=args.val_seq_len,
                    val_max_batches=args.val_max_batches,
                    mc_datasets=mc_datasets,
                    niah_lengths=niah_lengths,
                    niah_depths=niah_depths,
                    sample_max_tokens=args.sample_max_tokens,
                )
            )

    if not args.skip_smollm2:
        models_report.append(
            _benchmark_smollm2(
                args.smollm2_id,
                kerbal_tokenizer=kerbal_tokenizer,
                device=device,
                context_lengths=context_lengths,
                decode_tokens=args.decode_tokens,
                warmup_iters=args.warmup_iters,
                measure_iters=args.measure_iters,
                val_bin_path=val_bin_path,
                val_seq_len=args.val_seq_len,
                val_max_batches=args.val_max_batches,
                mc_datasets=mc_datasets,
                niah_lengths=niah_lengths,
                niah_depths=niah_depths,
                sample_max_tokens=args.sample_max_tokens,
            )
        )

    report: dict[str, Any] = {
        "gpu": _gpu_info(device),
        "context_lengths": context_lengths,
        "decode_tokens": args.decode_tokens,
        "models": models_report,
    }
    markdown = format_markdown_report(report)
    report["markdown"] = markdown

    if args.output_json:
        out_json = Path(args.output_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.output_md:
        out_md = Path(args.output_md)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(markdown, encoding="utf-8")

    print(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
