"""BF16 / FP32-master QAT pre-training loop with Muon+AdamW, WSD, and BudgetGuard."""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import math
import os
import random
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from kerbal.data.dataloader import ShardDataLoader
from kerbal.train.budget_guard import BudgetConfig, BudgetGuard, sync_to_drive
from kerbal.train.muon import MuonAdamW
from kerbal.train.scheduler import WSDScheduleConfig, WSDScheduler
from kerbal.train.xla_utils import (
    is_xla_device,
    resolve_device,
    state_dict_to_cpu,
    xla_sync,
)

logger = logging.getLogger(__name__)


def _quantize_ternary_absmean_local(w: Tensor, eps: float = 1e-5) -> Tensor:
    wf = w.detach().float()
    if wf.ndim == 2:
        gamma = wf.abs().mean(dim=-1, keepdim=True).clamp(min=eps)
    else:
        gamma = wf.abs().mean().clamp(min=eps)
    return (wf / gamma).round().clamp(-1.0, 1.0).to(torch.int8)


def _iter_tracked_linears(model: nn.Module) -> list[tuple[str, nn.Module]]:
    iter_fn = getattr(model, "iter_bitlinear_modules", None)
    if callable(iter_fn):
        mods = list(iter_fn())
        if mods:
            return mods
    found: list[tuple[str, nn.Module]] = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and "lm_head" not in name.lower():
            found.append((name, mod))
    return found


def _read_nvml_power_watts(device_index: int = 0) -> float | None:
    try:
        import pynvml  # type: ignore[import-not-found]

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        mw = float(pynvml.nvmlDeviceGetPowerUsage(handle))
        return mw / 1000.0
    except Exception:
        return None


class LiveVitals:
    """Tracks ternary dead-trit ratio, entropy, flip rate, sparsity, throughput, and VRAM/power."""

    def __init__(self, model: nn.Module, *, device: torch.device | None = None) -> None:
        self.model = model
        self.device = device
        self._prev_ternary: dict[str, Tensor] = {}
        self._tritcore_tracker: Any | None = None
        self._try_attach_tritcore(model)

    def _try_attach_tritcore(self, model: nn.Module) -> None:
        try:
            from tritcore.diagnostics import TernaryVitalsTracker  # type: ignore[import-not-found]
            from tritcore.nn.bitlinear import BitLinear  # type: ignore[import-not-found]

            if any(isinstance(m, BitLinear) for m in model.modules()):
                tracker = TernaryVitalsTracker()
                tracker.attach(model)
                self._tritcore_tracker = tracker
        except Exception:
            self._tritcore_tracker = None

    @torch.no_grad()
    def snapshot(
        self,
        *,
        step: int,
        tokens_per_sec: float = 0.0,
        relu2_sparsity: float | None = None,
    ) -> dict[str, Any]:
        dead_ratios: list[float] = []
        entropies: list[float] = []
        flip_rates: list[float] = []

        for name, mod in _iter_tracked_linears(self.model):
            w = getattr(mod, "weight", None)
            if not isinstance(w, Tensor) or w.numel() == 0:
                continue
            get_tw = getattr(mod, "get_ternary_weights", None)
            if callable(get_tw):
                w_q = get_tw()[0].detach().to(torch.int8).cpu()
            else:
                w_q = _quantize_ternary_absmean_local(w).cpu()

            total = float(w_q.numel())
            c_neg = float((w_q == -1).sum().item())
            c_zero = float((w_q == 0).sum().item())
            c_pos = float((w_q == 1).sum().item())
            dead_ratios.append(c_zero / total)

            entropy = 0.0
            for count in (c_neg, c_zero, c_pos):
                if count > 0.0:
                    p = count / total
                    entropy -= p * math.log2(p)
            entropies.append(entropy)

            prev = self._prev_ternary.get(name)
            if prev is not None and prev.shape == w_q.shape:
                flip_rates.append(float(w_q.ne(prev).float().mean().item()))
            self._prev_ternary[name] = w_q.clone()

        vram_mb = 0.0
        power_watts: float | None = None
        mj_per_token: float | None = None
        if self.device is not None and self.device.type == "cuda" and torch.cuda.is_available():
            vram_mb = float(torch.cuda.max_memory_allocated(self.device)) / (1024.0 * 1024.0)
            power_watts = _read_nvml_power_watts(self.device.index or 0)
            if power_watts is not None and tokens_per_sec > 0.0:
                mj_per_token = (power_watts * 1000.0) / tokens_per_sec

        metrics: dict[str, Any] = {
            "step": int(step),
            "dead_trit_ratio": float(np.mean(dead_ratios)) if dead_ratios else 0.0,
            "weight_entropy": float(np.mean(entropies)) if entropies else 0.0,
            "flip_rate": float(np.mean(flip_rates)) if flip_rates else 0.0,
            "relu2_sparsity": None if relu2_sparsity is None else float(relu2_sparsity),
            "tokens_per_sec": float(tokens_per_sec),
            "vram_mb": vram_mb,
            "power_watts": power_watts,
            "mj_per_token": mj_per_token,
        }

        if self._tritcore_tracker is not None:
            try:
                snap = self._tritcore_tracker.step()
                metrics["tritcore_mean_flip_rate"] = float(snap.mean_flip_rate)
                metrics["tritcore_mean_zero_pct"] = float(snap.mean_zero_weight_pct)
            except Exception:
                pass

        return metrics

    def close(self) -> None:
        if self._tritcore_tracker is not None:
            try:
                self._tritcore_tracker.detach()
            except Exception:
                pass
            self._tritcore_tracker = None


@dataclass
class PretrainConfig:
    """Training hyperparameters and runtime configuration for ``KerbalTrainer``."""

    output_dir: str = "out/pretrain"
    total_steps: int = 1000
    warmup_steps: int = 50
    decay_steps: int = 100
    min_lr_ratio: float = 0.0
    decay_type: str = "cosine"
    muon_lr: float = 0.02
    adamw_lr: float = 3e-4
    muon_momentum: float = 0.95
    muon_nesterov: bool = True
    muon_ns_steps: int = 5
    muon_ns_bf16: bool | None = None
    muon_weight_decay: float = 0.01
    adamw_betas: tuple[float, float] = (0.9, 0.95)
    adamw_eps: float = 1e-8
    adamw_weight_decay: float = 0.01
    qat_warmup_steps: int = 0
    l1_target_weight: float = 1e-4
    l1_warmup_start_step: int = 0
    l1_ramp_steps: int = 0
    batch_size: int = 8
    seq_len: int = 2048
    grad_accum_steps: int = 1
    grad_clip_norm: float = 1.0
    mixed_precision: str = "bf16"
    device: str = "auto"
    compile_model: bool = False
    compile_teacher: bool = False
    grad_checkpointing: bool = False
    lm_head_chunk_size: int | None = 1024
    log_interval: int = 10
    eval_interval: int = 100
    eval_max_batches: int = 16
    save_interval: int = 250
    seed: int = 42
    max_steps: int | None = None
    max_minutes: float | None = None
    max_cu: float | None = None
    cu_per_hour: float = 1.96
    colab_unassign_on_exit: bool = False
    drive_sync_dir: str | None = None
    cloud_sync_cmd: str | None = None
    anneal_manifest: str | None = None
    anneal_start_step: int | None = None
    anneal_seq_len: int | None = None
    teacher_checkpoint: str | None = None
    teacher_model: str | None = None
    distill_alpha: float = 0.5
    distill_temp: float = 2.0
    distill_topk: int | None = None
    data_mix: dict[str, float] = field(
        default_factory=lambda: {"starcoder2": 0.50, "fineweb_edu": 0.35, "finemath": 0.15}
    )

    @classmethod
    def from_train_config(cls, train_cfg: Any, **overrides: Any) -> PretrainConfig:
        """Build ``PretrainConfig`` from a sibling ``kerbal.config.TrainConfig`` instance."""
        values: dict[str, Any] = {}
        for fld in cls.__dataclass_fields__:
            if hasattr(train_cfg, fld):
                values[fld] = getattr(train_cfg, fld)
        field_aliases = {
            "micro_batch_size": ("batch_size",),
            "grad_clip": ("grad_clip_norm",),
            "weight_decay": ("muon_weight_decay", "adamw_weight_decay"),
            "relu2_l1_weight": ("l1_target_weight",),
            "out_dir": ("output_dir",),
            "checkpoint_every": ("save_interval",),
            "eval_every": ("eval_interval",),
            "max_steps": ("total_steps", "max_steps"),
        }
        for src_name, dst_names in field_aliases.items():
            if hasattr(train_cfg, src_name):
                val = getattr(train_cfg, src_name)
                for dst in dst_names:
                    values[dst] = val
        values.update(overrides)
        return cls(**values)


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: dict[str, Any]) -> None:
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch" in state:
        torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def _atomic_torch_save(payload: dict[str, Any], target_path: Path) -> Path:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, target_path)
    return target_path


def _extract_logits(output: Any) -> Tensor:
    if isinstance(output, Tensor):
        return output
    if isinstance(output, dict) and output.get("logits") is not None:
        return output["logits"]
    logits = getattr(output, "logits", None)
    if isinstance(logits, Tensor):
        return logits
    raise TypeError(f"Unsupported model forward output type for logits: {type(output).__name__}")


def _extract_aux(output: Any) -> tuple[Tensor | None, Tensor | float | None]:
    if not isinstance(output, dict):
        return None, None
    aux_l1 = output.get("aux_l1_loss")
    sparsity_val = output.get("sparsity")
    if isinstance(sparsity_val, Tensor):
        sparsity: Tensor | float | None = sparsity_val.detach()
    elif sparsity_val is None:
        sparsity = None
    else:
        sparsity = float(sparsity_val)
    return (aux_l1 if isinstance(aux_l1, Tensor) else None), sparsity


def _strip_orig_mod_prefix(state_dict: dict[str, Any]) -> dict[str, Any]:
    prefix = "_orig_mod."
    return {k.removeprefix(prefix): v for k, v in state_dict.items()}


def _infer_vocab_size(model: nn.Module) -> int | None:
    cfg = getattr(model, "config", None)
    vocab_size = getattr(cfg, "vocab_size", None)
    if isinstance(vocab_size, int):
        return vocab_size
    get_out = getattr(model, "get_output_embeddings", None)
    if callable(get_out):
        out_emb = get_out()
        weight = getattr(out_emb, "weight", None)
        if isinstance(weight, Tensor) and weight.ndim >= 2:
            return int(weight.shape[0])
    for attr in ("lm_head", "embed_tokens"):
        mod = getattr(model, attr, None)
        weight = getattr(mod, "weight", None)
        if isinstance(weight, Tensor) and weight.ndim >= 2:
            return int(weight.shape[0])
    return None


def _load_teacher_from_checkpoint(
    checkpoint_path: str | Path,
    *,
    fallback_model_config: dict[str, Any] | None = None,
) -> nn.Module:
    from kerbal.config import ModelConfig
    from kerbal.model.modeling_kerbal import KerbalForCausalLM

    path = Path(checkpoint_path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict) and "model" in payload:
        raw_state = payload["model"]
        raw_cfg = payload.get("model_config")
    elif isinstance(payload, dict):
        raw_state = payload
        raw_cfg = None
    else:
        raise TypeError(f"Unsupported teacher checkpoint payload in {path}: {type(payload).__name__}")

    if isinstance(raw_cfg, ModelConfig):
        model_cfg = raw_cfg
    elif isinstance(raw_cfg, dict) and raw_cfg:
        model_cfg = ModelConfig.from_dict(raw_cfg)
    elif fallback_model_config:
        model_cfg = ModelConfig.from_dict(fallback_model_config)
    else:
        raise ValueError(
            f"Teacher checkpoint {path} does not contain 'model_config' and no fallback model_config was provided."
        )

    teacher = KerbalForCausalLM(model_cfg)
    teacher.load_state_dict(_strip_orig_mod_prefix(raw_state))
    return teacher


def _load_teacher_from_hf(
    model_name_or_path: str,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> nn.Module:
    try:
        from transformers import AutoModelForCausalLM  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Loading a HuggingFace teacher via --teacher-model requires the 'transformers' "
            "package. Install 'transformers' or pass --teacher-checkpoint with a local Kerbal .pt checkpoint."
        ) from exc
    try:
        return AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            torch_dtype=dtype,
            attn_implementation="sdpa",
        )
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(model_name_or_path, torch_dtype=dtype)


def compute_distillation_loss(
    student_logits: Tensor,
    teacher_logits: Tensor,
    labels: Tensor,
    *,
    alpha: float = 0.5,
    temperature: float = 2.0,
    topk: int | None = None,
    ignore_index: int = -100,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute ``(1 - alpha) * CE + alpha * T^2 * KL`` with optional top-K teacher gathering.

    Returns ``(combined_loss, ce_loss, scaled_kl_loss)`` where ``scaled_kl_loss`` already
    includes the ``T**2`` factor.
    """
    if student_logits.size(-1) != teacher_logits.size(-1):
        raise ValueError(
            f"Teacher logit vocab dimension ({teacher_logits.size(-1)}) does not match "
            f"student logit vocab dimension ({student_logits.size(-1)}). Online teacher logit "
            "KL distillation requires matching tokenizer/vocabulary sizes."
        )
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"distill_alpha must be in [0.0, 1.0], got {alpha}")
    if temperature <= 0.0:
        raise ValueError(f"distill_temp must be positive, got {temperature}")
    if topk is not None and topk <= 0:
        raise ValueError(f"distill_topk must be positive or None, got {topk}")

    vocab_size = student_logits.size(-1)
    s_flat = student_logits.reshape(-1, vocab_size)
    t_flat = teacher_logits.detach().reshape(-1, vocab_size)
    y_flat = labels.reshape(-1)

    ce_loss = F.cross_entropy(s_flat.float(), y_flat, ignore_index=ignore_index)

    valid_mask = y_flat != ignore_index
    if not bool(valid_mask.any().item()):
        scaled_kl = s_flat.new_zeros((), dtype=torch.float32)
    else:
        if bool(valid_mask.all().item()):
            s_valid = s_flat
            t_valid = t_flat
        else:
            s_valid = s_flat[valid_mask]
            t_valid = t_flat[valid_mask]

        inv_t = 1.0 / float(temperature)
        t_sq = float(temperature) ** 2
        if topk is not None and topk < vocab_size:
            with torch.no_grad():
                t_top_vals, t_top_idx = torch.topk(t_valid.float(), k=int(topk), dim=-1)
                t_probs = F.softmax(t_top_vals * inv_t, dim=-1)
            s_top_vals = torch.gather(s_valid, dim=-1, index=t_top_idx).float()
            s_log_probs = F.log_softmax(s_top_vals * inv_t, dim=-1)
            kl_per_token = F.kl_div(s_log_probs, t_probs, reduction="none", log_target=False).sum(dim=-1)
            scaled_kl = kl_per_token.mean() * t_sq
        else:
            with torch.no_grad():
                t_probs = F.softmax(t_valid.float() * inv_t, dim=-1)
            s_log_probs = F.log_softmax(s_valid.float() * inv_t, dim=-1)
            scaled_kl = F.kl_div(s_log_probs, t_probs, reduction="batchmean", log_target=False) * t_sq

    combined = (1.0 - float(alpha)) * ce_loss + float(alpha) * scaled_kl
    return combined, ce_loss, scaled_kl


def _get_output_head(model: nn.Module) -> nn.Module | None:
    get_out = getattr(model, "get_output_embeddings", None)
    if callable(get_out):
        head = get_out()
        if isinstance(head, nn.Module) and isinstance(getattr(head, "weight", None), Tensor):
            return head
    lm_head = getattr(model, "lm_head", None)
    if isinstance(lm_head, nn.Module) and isinstance(getattr(lm_head, "weight", None), Tensor):
        return lm_head
    return None


def _extract_hidden_states(output: Any) -> Tensor:
    if isinstance(output, Tensor):
        return output
    if isinstance(output, dict):
        for key in ("hidden_states", "last_hidden_state"):
            val = output.get(key)
            if isinstance(val, Tensor):
                return val
    last_h = getattr(output, "last_hidden_state", None)
    if isinstance(last_h, Tensor):
        return last_h
    if isinstance(output, (tuple, list)) and output and isinstance(output[0], Tensor):
        return output[0]
    raise TypeError(
        f"Unsupported model forward output type for hidden states: {type(output).__name__}"
    )


def _resolve_teacher_backbone_and_head(
    teacher: nn.Module,
) -> tuple[nn.Module | None, nn.Module | None, str]:
    """Identify how to extract teacher hidden states without materializing full logits.

    Returns ``(runner_module, lm_head, mode)`` where ``mode`` is one of:
    - ``"kerbal_hidden"``: Kerbal-style model supporting ``forward(..., return_hidden_states=True)``
    - ``"hf_backbone"``: HF CausalLM with separate ``model``/``base_model`` and ``lm_head``
    - ``"logits"``: Fallback calling ``teacher(input_ids)`` and reading ``.logits``
    """
    head = _get_output_head(teacher)
    if head is None:
        return None, None, "logits"

    if callable(getattr(teacher, "forward_hidden", None)):
        return teacher, head, "kerbal_hidden"

    for attr in ("model", "base_model"):
        backbone = getattr(teacher, attr, None)
        if isinstance(backbone, nn.Module) and backbone is not teacher:
            return backbone, head, "hf_backbone"

    return None, None, "logits"


def _project_teacher_chunk(teacher_lm_head: nn.Module, hidden_chunk: Tensor) -> Tensor:
    weight = getattr(teacher_lm_head, "weight", None)
    h_in = (
        hidden_chunk
        if not isinstance(weight, Tensor) or hidden_chunk.dtype == weight.dtype
        else hidden_chunk.to(weight.dtype)
    )
    return teacher_lm_head(h_in)


def compute_chunked_lm_head_loss(
    hidden_states: Tensor,
    lm_head_weight: Tensor,
    labels: Tensor,
    *,
    lm_head_bias: Tensor | None = None,
    chunk_size: int = 1024,
    ignore_index: int = -100,
    teacher_hidden_states: Tensor | None = None,
    teacher_lm_head: nn.Module | None = None,
    teacher_logits: Tensor | None = None,
    distill_alpha: float = 0.0,
    distill_temp: float = 2.0,
    distill_topk: int | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute exact CE + optional (Top-K or full) KL loss in token chunks.

    Materializes only ``[chunk_size, vocab_size]`` logits at a time and uses
    activation checkpointing across chunks so peak logits VRAM stays
    ``O(chunk_size * vocab_size)`` in both forward and backward passes.

    Returns ``(combined_loss, ce_loss, scaled_kl_loss)`` matching
    ``compute_distillation_loss`` (with ``scaled_kl_loss == 0`` when no teacher
    is supplied).
    """
    if chunk_size <= 0:
        raise ValueError(f"lm_head_chunk_size must be positive, got {chunk_size}")
    if not (0.0 <= distill_alpha <= 1.0):
        raise ValueError(f"distill_alpha must be in [0.0, 1.0], got {distill_alpha}")
    if distill_temp <= 0.0:
        raise ValueError(f"distill_temp must be positive, got {distill_temp}")
    if distill_topk is not None and distill_topk <= 0:
        raise ValueError(f"distill_topk must be positive or None, got {distill_topk}")
    if teacher_hidden_states is not None and teacher_logits is not None:
        raise ValueError("Provide at most one of teacher_hidden_states or teacher_logits.")
    if teacher_hidden_states is not None and teacher_lm_head is None:
        raise ValueError("teacher_lm_head is required when teacher_hidden_states is provided.")

    vocab_size = int(lm_head_weight.shape[0])
    if teacher_logits is not None and teacher_logits.size(-1) != vocab_size:
        raise ValueError(
            f"Teacher logit vocab dimension ({teacher_logits.size(-1)}) does not match "
            f"student logit vocab dimension ({vocab_size}). Online teacher logit "
            "KL distillation requires matching tokenizer/vocabulary sizes."
        )
    if teacher_lm_head is not None:
        t_weight = getattr(teacher_lm_head, "weight", None)
        if isinstance(t_weight, Tensor) and t_weight.ndim >= 2 and int(t_weight.shape[0]) != vocab_size:
            raise ValueError(
                f"Teacher lm_head vocab dimension ({int(t_weight.shape[0])}) does not match "
                f"student logit vocab dimension ({vocab_size})."
            )

    h_flat = hidden_states.reshape(-1, hidden_states.size(-1))
    y_flat = labels.reshape(-1)
    n_tokens = int(h_flat.size(0))

    has_teacher = (teacher_hidden_states is not None) or (teacher_logits is not None)
    t_h_flat = (
        teacher_hidden_states.detach().reshape(-1, teacher_hidden_states.size(-1))
        if teacher_hidden_states is not None
        else None
    )
    t_l_flat = (
        teacher_logits.detach().reshape(-1, teacher_logits.size(-1))
        if teacher_logits is not None
        else None
    )

    valid_mask = y_flat != ignore_index
    num_valid = int(valid_mask.sum().item())
    if num_valid == 0:
        zero_detached = h_flat.new_zeros((), dtype=torch.float32)
        if torch.is_grad_enabled() and (
            h_flat.requires_grad
            or lm_head_weight.requires_grad
            or (lm_head_bias is not None and lm_head_bias.requires_grad)
        ):
            zero_diff = (h_flat.float().sum() * 0.0) + (lm_head_weight.float().sum() * 0.0)
            if lm_head_bias is not None:
                zero_diff = zero_diff + (lm_head_bias.float().sum() * 0.0)
            return zero_diff, zero_detached, zero_detached
        return zero_detached, zero_detached, zero_detached

    inv_valid = 1.0 / float(num_valid)
    alpha = float(distill_alpha) if has_teacher else 0.0
    inv_t = 1.0 / float(distill_temp)
    t_sq = float(distill_temp) ** 2
    use_topk = has_teacher and distill_topk is not None and int(distill_topk) < vocab_size

    grad_needed = torch.is_grad_enabled() and (
        h_flat.requires_grad
        or lm_head_weight.requires_grad
        or (lm_head_bias is not None and lm_head_bias.requires_grad)
    )
    use_ckpt = grad_needed and n_tokens > chunk_size
    is_t_hidden = t_h_flat is not None

    total_loss: Tensor | None = None
    total_ce = h_flat.new_zeros((), dtype=torch.float32)
    total_kl = h_flat.new_zeros((), dtype=torch.float32)

    for start in range(0, n_tokens, chunk_size):
        end = min(start + chunk_size, n_tokens)
        h_c = h_flat[start:end]
        y_c = y_flat[start:end]

        if not has_teacher:

            def _ce_chunk(
                hc: Tensor,
                w: Tensor,
                b: Tensor | None,
                yc: Tensor,
            ) -> Tensor:
                h_in = hc if hc.dtype == w.dtype else hc.to(w.dtype)
                logits_c = F.linear(h_in, w, b).float()
                ce_sum = F.cross_entropy(logits_c, yc, ignore_index=ignore_index, reduction="sum")
                return ce_sum * inv_valid

            if use_ckpt:
                ce_c = grad_checkpoint(
                    _ce_chunk, h_c, lm_head_weight, lm_head_bias, y_c, use_reentrant=False
                )
            else:
                ce_c = _ce_chunk(h_c, lm_head_weight, lm_head_bias, y_c)

            total_loss = ce_c if total_loss is None else total_loss + ce_c
            total_ce = total_ce + ce_c.detach()
        elif use_topk:
            assert distill_topk is not None
            with torch.no_grad():
                if t_h_flat is not None:
                    assert teacher_lm_head is not None
                    t_logits_c = _project_teacher_chunk(teacher_lm_head, t_h_flat[start:end])
                else:
                    assert t_l_flat is not None
                    t_logits_c = t_l_flat[start:end]
                t_top_vals, t_top_idx = torch.topk(
                    t_logits_c.float(), k=int(distill_topk), dim=-1
                )
                t_probs_c = F.softmax(t_top_vals * inv_t, dim=-1)
                del t_logits_c, t_top_vals

            def _ce_topk_kl_chunk(
                hc: Tensor,
                w: Tensor,
                b: Tensor | None,
                yc: Tensor,
                top_idx: Tensor,
                t_probs: Tensor,
            ) -> tuple[Tensor, Tensor, Tensor]:
                h_in = hc if hc.dtype == w.dtype else hc.to(w.dtype)
                s_logits_c = F.linear(h_in, w, b).float()
                ce_sum = F.cross_entropy(
                    s_logits_c, yc, ignore_index=ignore_index, reduction="sum"
                )
                s_top_vals = torch.gather(s_logits_c, dim=-1, index=top_idx)
                s_log_probs = F.log_softmax(s_top_vals * inv_t, dim=-1)
                kl_per_tok = F.kl_div(
                    s_log_probs, t_probs, reduction="none", log_target=False
                ).sum(dim=-1)
                valid_c = (yc != ignore_index).to(kl_per_tok.dtype)
                kl_sum = (kl_per_tok * valid_c).sum() * t_sq
                ce_scaled = ce_sum * inv_valid
                kl_scaled = kl_sum * inv_valid
                comb_scaled = (1.0 - alpha) * ce_scaled + alpha * kl_scaled
                return comb_scaled, ce_scaled.detach(), kl_scaled.detach()

            if use_ckpt:
                comb_c, ce_c_det, kl_c_det = grad_checkpoint(
                    _ce_topk_kl_chunk,
                    h_c,
                    lm_head_weight,
                    lm_head_bias,
                    y_c,
                    t_top_idx,
                    t_probs_c,
                    use_reentrant=False,
                )
            else:
                comb_c, ce_c_det, kl_c_det = _ce_topk_kl_chunk(
                    h_c, lm_head_weight, lm_head_bias, y_c, t_top_idx, t_probs_c
                )
            total_loss = comb_c if total_loss is None else total_loss + comb_c
            total_ce = total_ce + ce_c_det
            total_kl = total_kl + kl_c_det
        else:
            t_src_c = t_h_flat[start:end] if is_t_hidden else t_l_flat[start:end]  # type: ignore[index]

            def _ce_full_kl_chunk(
                hc: Tensor,
                w: Tensor,
                b: Tensor | None,
                yc: Tensor,
                t_src: Tensor,
            ) -> tuple[Tensor, Tensor, Tensor]:
                with torch.no_grad():
                    if is_t_hidden:
                        assert teacher_lm_head is not None
                        t_logits_c = _project_teacher_chunk(teacher_lm_head, t_src)
                    else:
                        t_logits_c = t_src
                    t_probs = F.softmax(t_logits_c.float() * inv_t, dim=-1)
                h_in = hc if hc.dtype == w.dtype else hc.to(w.dtype)
                s_logits_c = F.linear(h_in, w, b).float()
                ce_sum = F.cross_entropy(
                    s_logits_c, yc, ignore_index=ignore_index, reduction="sum"
                )
                s_log_probs = F.log_softmax(s_logits_c * inv_t, dim=-1)
                kl_per_tok = F.kl_div(
                    s_log_probs, t_probs, reduction="none", log_target=False
                ).sum(dim=-1)
                valid_c = (yc != ignore_index).to(kl_per_tok.dtype)
                kl_sum = (kl_per_tok * valid_c).sum() * t_sq
                ce_scaled = ce_sum * inv_valid
                kl_scaled = kl_sum * inv_valid
                comb_scaled = (1.0 - alpha) * ce_scaled + alpha * kl_scaled
                return comb_scaled, ce_scaled.detach(), kl_scaled.detach()

            if use_ckpt:
                comb_c, ce_c_det, kl_c_det = grad_checkpoint(
                    _ce_full_kl_chunk,
                    h_c,
                    lm_head_weight,
                    lm_head_bias,
                    y_c,
                    t_src_c,
                    use_reentrant=False,
                )
            else:
                comb_c, ce_c_det, kl_c_det = _ce_full_kl_chunk(
                    h_c, lm_head_weight, lm_head_bias, y_c, t_src_c
                )
            total_loss = comb_c if total_loss is None else total_loss + comb_c
            total_ce = total_ce + ce_c_det
            total_kl = total_kl + kl_c_det

    assert total_loss is not None
    return total_loss, total_ce, total_kl


def _extract_loss_and_aux(
    output: Any,
    labels: Tensor,
) -> tuple[Tensor, Tensor | None, Tensor | float | None]:
    if isinstance(output, dict):
        logits = output.get("logits")
        if logits is not None:
            # ShardDataLoader emits pre-shifted (t[:-1], t[1:]) pairs, so compute CE
            # directly on logits rather than relying on HF-style internal shifting.
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)).float(),
                labels.reshape(-1),
                ignore_index=-100,
            )
        else:
            loss = output.get("loss")
            if loss is None:
                raise ValueError("Model output dict must contain 'loss' or 'logits'.")
        aux_l1, sparsity = _extract_aux(output)
        return loss, aux_l1, sparsity
    if isinstance(output, Tensor):
        loss = F.cross_entropy(
            output.reshape(-1, output.size(-1)).float(),
            labels.reshape(-1),
            ignore_index=-100,
        )
        return loss, None, None
    raise TypeError(f"Unsupported model forward output type: {type(output).__name__}")


def _autocast_ctx(device: torch.device, mixed_precision: str) -> Any:
    if mixed_precision == "bf16" and device.type in ("cuda", "cpu", "xla"):
        return torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16)
    return contextlib.nullcontext()


class KerbalTrainer:
    """QAT pre-training trainer with atomic checkpointing and BudgetGuard."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: Any,
        config: PretrainConfig,
        *,
        val_loader: Any | None = None,
        anneal_loader: Any | None = None,
        teacher_model: nn.Module | None = None,
        optimizer: MuonAdamW | None = None,
        scheduler: WSDScheduler | None = None,
        budget_config: BudgetConfig | None = None,
        model_config_dict: dict[str, Any] | None = None,
        clock: Any | None = None,
    ) -> None:
        if not (0.0 <= config.distill_alpha <= 1.0):
            raise ValueError(f"distill_alpha must be in [0.0, 1.0], got {config.distill_alpha}")
        if config.distill_temp <= 0.0:
            raise ValueError(f"distill_temp must be positive, got {config.distill_temp}")
        if config.distill_topk is not None and config.distill_topk <= 0:
            raise ValueError(f"distill_topk must be positive or None, got {config.distill_topk}")
        if config.anneal_start_step is not None and config.anneal_start_step < 0:
            raise ValueError(
                f"anneal_start_step must be non-negative or None, got {config.anneal_start_step}"
            )
        if config.anneal_seq_len is not None and config.anneal_seq_len <= 0:
            raise ValueError(
                f"anneal_seq_len must be positive or None, got {config.anneal_seq_len}"
            )
        if config.lm_head_chunk_size is not None and config.lm_head_chunk_size <= 0:
            raise ValueError(
                f"lm_head_chunk_size must be positive or None, got {config.lm_head_chunk_size}"
            )

        self.config = config
        self.device = resolve_device(config.device)
        self._is_xla = is_xla_device(self.device)
        if self.device.type == "cuda":
            torch.set_float32_matmul_precision("high")
        set_global_seed(config.seed)

        self.model = model.to(self.device)
        set_gc = getattr(self.model, "set_gradient_checkpointing", None)
        if callable(set_gc):
            set_gc(bool(config.grad_checkpointing))
        if config.compile_model and self.device.type == "cuda":
            self._forward_model: nn.Module = torch.compile(self.model, dynamic=False)  # type: ignore[assignment]
        else:
            self._forward_model = self.model
        self._student_lm_head: nn.Module | None = _get_output_head(self.model)
        self._supports_chunked_lm_head: bool = (
            config.lm_head_chunk_size is not None
            and callable(getattr(self.model, "forward_hidden", None))
            and self._student_lm_head is not None
        )
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.model_config_dict = model_config_dict or {}

        base_batch_size = int(getattr(train_loader, "batch_size", config.batch_size))
        base_seq_len = int(getattr(train_loader, "seq_len", config.seq_len))
        base_grad_accum = int(config.grad_accum_steps)
        orig_tokens_per_step = base_batch_size * base_seq_len * base_grad_accum

        eff_anneal_seq_len = (
            int(config.anneal_seq_len) if config.anneal_seq_len is not None else base_seq_len
        )
        if eff_anneal_seq_len > base_seq_len:
            scale = float(eff_anneal_seq_len) / float(base_seq_len)
            anneal_batch_size = max(1, round(base_batch_size / scale))
            anneal_grad_accum = max(
                1,
                round(orig_tokens_per_step / float(anneal_batch_size * eff_anneal_seq_len)),
            )
        else:
            anneal_batch_size = base_batch_size
            anneal_grad_accum = base_grad_accum

        if anneal_loader is not None:
            self.anneal_loader: Any | None = anneal_loader
            loader_anneal_seq = int(getattr(anneal_loader, "seq_len", eff_anneal_seq_len))
            loader_anneal_bs = int(getattr(anneal_loader, "batch_size", anneal_batch_size))
            if loader_anneal_seq != base_seq_len or loader_anneal_bs != base_batch_size:
                self.anneal_grad_accum_steps = max(
                    1,
                    round(orig_tokens_per_step / float(loader_anneal_bs * loader_anneal_seq)),
                )
            else:
                self.anneal_grad_accum_steps = base_grad_accum
            self.anneal_batch_size = loader_anneal_bs
            self.anneal_seq_len = loader_anneal_seq
        elif config.anneal_manifest is not None:
            self.anneal_loader = ShardDataLoader(
                config.anneal_manifest,
                split="train",
                batch_size=anneal_batch_size,
                seq_len=eff_anneal_seq_len,
                seed=int(getattr(train_loader, "seed", config.seed)),
            )
            self.anneal_batch_size = anneal_batch_size
            self.anneal_seq_len = eff_anneal_seq_len
            self.anneal_grad_accum_steps = anneal_grad_accum
        else:
            self.anneal_loader = None
            self.anneal_batch_size = anneal_batch_size
            self.anneal_seq_len = eff_anneal_seq_len
            self.anneal_grad_accum_steps = anneal_grad_accum

        self.teacher_model: nn.Module | None = None
        if teacher_model is not None:
            resolved_teacher: nn.Module | None = teacher_model
        elif config.teacher_checkpoint is not None and config.teacher_model is not None:
            raise ValueError("Specify at most one of teacher_checkpoint or teacher_model.")
        elif config.teacher_checkpoint is not None:
            resolved_teacher = _load_teacher_from_checkpoint(
                config.teacher_checkpoint,
                fallback_model_config=self.model_config_dict,
            )
        elif config.teacher_model is not None:
            hf_dtype = torch.bfloat16 if config.mixed_precision == "bf16" else torch.float32
            resolved_teacher = _load_teacher_from_hf(config.teacher_model, dtype=hf_dtype)
        else:
            resolved_teacher = None

        if resolved_teacher is not None:
            student_vocab = _infer_vocab_size(self.model)
            teacher_vocab = _infer_vocab_size(resolved_teacher)
            if (
                student_vocab is not None
                and teacher_vocab is not None
                and teacher_vocab != student_vocab
            ):
                raise ValueError(
                    f"Teacher vocab_size ({teacher_vocab}) does not match student vocab_size "
                    f"({student_vocab}). Online teacher logit KL distillation requires matching "
                    "tokenizer/vocabulary sizes."
                )
            has_bitlinear_qat = any(
                bool(getattr(m, "use_bitlinear", False) and getattr(m, "qat_enabled", False))
                for m in resolved_teacher.modules()
            )
            if config.mixed_precision == "bf16" and not has_bitlinear_qat:
                resolved_teacher = resolved_teacher.to(device=self.device, dtype=torch.bfloat16)
            else:
                resolved_teacher = resolved_teacher.to(device=self.device)
            resolved_teacher.eval()
            resolved_teacher.requires_grad_(False)
            for p in resolved_teacher.parameters():
                p.grad = None
            self.teacher_model = resolved_teacher
            t_runner, t_head, t_mode = _resolve_teacher_backbone_and_head(resolved_teacher)
            self._teacher_mode: str = t_mode
            self._teacher_lm_head: nn.Module | None = t_head
            raw_t_runner: nn.Module = t_runner if t_runner is not None else resolved_teacher
            if config.compile_teacher and self.device.type == "cuda":
                self._teacher_runner: nn.Module | None = torch.compile(  # type: ignore[assignment]
                    raw_t_runner, dynamic=False
                )
            else:
                self._teacher_runner = raw_t_runner
        else:
            self._teacher_mode = "none"
            self._teacher_lm_head = None
            self._teacher_runner = None

        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.output_dir / "metrics.jsonl"

        self.optimizer = optimizer or MuonAdamW.from_model(
            self.model,
            muon_lr=config.muon_lr,
            adamw_lr=config.adamw_lr,
            muon_momentum=config.muon_momentum,
            muon_nesterov=config.muon_nesterov,
            muon_ns_steps=config.muon_ns_steps,
            muon_ns_bf16=config.muon_ns_bf16,
            muon_weight_decay=config.muon_weight_decay,
            adamw_betas=config.adamw_betas,
            adamw_eps=config.adamw_eps,
            adamw_weight_decay=config.adamw_weight_decay,
        )

        self.scheduler = scheduler or WSDScheduler(
            WSDScheduleConfig(
                total_steps=config.total_steps,
                warmup_steps=config.warmup_steps,
                decay_steps=config.decay_steps,
                min_lr_ratio=config.min_lr_ratio,
                decay_type="cosine" if config.decay_type not in ("cosine", "linear") else config.decay_type,  # type: ignore[arg-type]
                qat_warmup_steps=config.qat_warmup_steps,
                l1_target_weight=config.l1_target_weight,
                l1_warmup_start_step=config.l1_warmup_start_step,
                l1_ramp_steps=config.l1_ramp_steps,
            )
        )
        self.anneal_start_step = (
            int(config.anneal_start_step)
            if config.anneal_start_step is not None
            else int(self.scheduler.decay_start)
        )
        self._using_anneal_loader = False

        self.step = 0
        self.tokens_seen = 0
        self.best_val_loss = float("inf")
        self.last_train_loss: float | None = None
        self.last_sparsity: float | None = None
        self.vitals = LiveVitals(self.model, device=self.device)
        self._cloud_sync_proc: subprocess.Popen[Any] | None = None
        self._cloud_sync_cmd_active: str | None = None

        b_cfg = budget_config or BudgetConfig(
            max_steps=config.max_steps if config.max_steps is not None else config.total_steps,
            max_minutes=config.max_minutes,
            max_cu=config.max_cu,
            cu_per_hour=config.cu_per_hour,
            colab_unassign_on_exit=config.colab_unassign_on_exit,
            drive_sync_dir=config.drive_sync_dir,
        )

        def _on_budget_stop_save(reason: str) -> Path:
            self.wait_for_cloud_sync()
            saved = self.save_checkpoint(f"stop_step_{self.step}", reason=reason)
            self.wait_for_cloud_sync()
            return saved

        guard_kwargs: dict[str, Any] = {
            "on_save_checkpoint": _on_budget_stop_save,
        }
        if clock is not None:
            guard_kwargs["clock"] = clock
        self.budget_guard = BudgetGuard(b_cfg, **guard_kwargs)

    def _call_model(
        self,
        input_ids: Tensor,
        labels: Tensor,
        *,
        return_hidden_states: bool = False,
    ) -> Any:
        del labels
        if return_hidden_states:
            return self._forward_model(input_ids, return_aux=True, return_hidden_states=True)
        try:
            return self._forward_model(input_ids, return_aux=True)
        except TypeError:
            return self._forward_model(input_ids)

    @torch.no_grad()
    def _forward_teacher(self, input_ids: Tensor) -> tuple[Tensor | None, Tensor | None]:
        """Run frozen teacher and return ``(teacher_hidden_states, teacher_logits)``."""
        assert self.teacher_model is not None and self._teacher_runner is not None
        if self._teacher_mode == "kerbal_hidden":
            out = self._teacher_runner(input_ids, return_hidden_states=True)
            return _extract_hidden_states(out), None
        if self._teacher_mode == "hf_backbone":
            try:
                out = self._teacher_runner(input_ids=input_ids, use_cache=False)
            except TypeError:
                out = self._teacher_runner(input_ids)
            return _extract_hidden_states(out), None
        out = self._teacher_runner(input_ids)
        return None, _extract_logits(out)

    @torch.no_grad()
    def evaluate(self, val_loader: Any | None = None, max_batches: int | None = None) -> dict[str, float]:
        loader = self.val_loader if val_loader is None else val_loader
        if loader is None:
            return {"val_loss": float("nan"), "val_ppl": float("nan"), "num_batches": 0.0}

        limit = self.config.eval_max_batches if max_batches is None else max_batches
        was_training = self.model.training
        self.model.eval()
        if hasattr(loader, "reset"):
            loader.reset()

        total_loss = 0.0
        total_tokens = 0
        batches = 0
        try:
            for input_ids, labels in loader:
                if batches >= limit:
                    break
                input_ids = input_ids.to(self.device)
                labels = labels.to(self.device)
                with _autocast_ctx(self.device, self.config.mixed_precision):
                    if self._supports_chunked_lm_head:
                        assert (
                            self._student_lm_head is not None
                            and self.config.lm_head_chunk_size is not None
                        )
                        out = self._call_model(input_ids, labels, return_hidden_states=True)
                        student_hidden = _extract_hidden_states(out)
                        loss, _, _ = compute_chunked_lm_head_loss(
                            student_hidden,
                            self._student_lm_head.weight,  # type: ignore[arg-type]
                            labels,
                            lm_head_bias=getattr(self._student_lm_head, "bias", None),
                            chunk_size=self.config.lm_head_chunk_size,
                        )
                    else:
                        out = self._call_model(input_ids, labels)
                        loss, _aux, _sp = _extract_loss_and_aux(out, labels)
                valid = int((labels != -100).sum().item())
                if valid > 0:
                    total_loss += float(loss.detach().item()) * valid
                    total_tokens += valid
                batches += 1
        finally:
            if was_training:
                self.model.train()

        if total_tokens == 0:
            return {"val_loss": float("nan"), "val_ppl": float("nan"), "num_batches": float(batches)}
        mean_loss = total_loss / float(total_tokens)
        ppl = math.exp(min(20.0, mean_loss))
        return {
            "val_loss": mean_loss,
            "val_ppl": ppl,
            "num_batches": float(batches),
        }

    def save_checkpoint(self, tag: str = "latest", *, reason: str | None = None) -> Path:
        ckpt_dir = self.output_dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        path = ckpt_dir / f"{tag}.pt"

        model_state = self.model.state_dict()
        opt_state = self.optimizer.state_dict()
        if self._is_xla:
            xla_sync()
            model_state = state_dict_to_cpu(model_state)
            opt_state = state_dict_to_cpu(opt_state)

        payload: dict[str, Any] = {
            "step": self.step,
            "tokens_seen": self.tokens_seen,
            "best_val_loss": self.best_val_loss,
            "stop_reason": reason,
            "model": model_state,
            "optimizer": opt_state,
            "scheduler": self.scheduler.state_dict(),
            "dataloader": self.train_loader.state_dict() if hasattr(self.train_loader, "state_dict") else None,
            "anneal_dataloader": (
                self.anneal_loader.state_dict()
                if self.anneal_loader is not None and hasattr(self.anneal_loader, "state_dict")
                else None
            ),
            "anneal_active": bool(self._using_anneal_loader),
            "anneal_start_step": int(self.anneal_start_step),
            "model_config": self.model_config_dict,
            "train_config": asdict(self.config),
            "rng_state": _capture_rng_state(),
        }
        saved = _atomic_torch_save(payload, path)
        latest = _atomic_torch_save(payload, ckpt_dir / "latest.pt")
        if self.config.drive_sync_dir:
            sync_to_drive(latest, self.config.drive_sync_dir)
        if self.config.cloud_sync_cmd:
            self._trigger_cloud_sync(saved, tag=tag, step=self.step)
        return saved

    def _trigger_cloud_sync(self, ckpt_path: Path, *, tag: str, step: int) -> bool:
        """Launch ``cloud_sync_cmd`` asynchronously; at most one sync runs at a time."""
        template = self.config.cloud_sync_cmd
        if not template:
            return False

        if self._cloud_sync_proc is not None:
            rc = self._cloud_sync_proc.poll()
            if rc is None:
                logger.warning(
                    "Previous cloud sync process (pid=%s) still running; skipping overlapping sync for tag=%s step=%d.",
                    self._cloud_sync_proc.pid,
                    tag,
                    step,
                )
                return False
            if rc != 0:
                logger.warning(
                    "Previous cloud sync command exited with status %d: %s",
                    rc,
                    self._cloud_sync_cmd_active,
                )
            self._cloud_sync_proc = None
            self._cloud_sync_cmd_active = None

        cmd = (
            template.replace("{ckpt_path}", str(ckpt_path))
            .replace("{tag}", str(tag))
            .replace("{step}", str(int(step)))
        )

        try:
            self._cloud_sync_proc = subprocess.Popen(cmd, shell=True)
            self._cloud_sync_cmd_active = cmd
            return True
        except Exception as exc:
            logger.warning("Failed to launch cloud_sync_cmd %r: %s", cmd, exc)
            self._cloud_sync_proc = None
            self._cloud_sync_cmd_active = None
            return False

    def wait_for_cloud_sync(self, timeout: float | None = None) -> int | None:
        """Wait cleanly for any in-flight cloud sync process without raising."""
        proc = self._cloud_sync_proc
        if proc is None:
            return None
        try:
            rc = proc.wait(timeout=timeout)
            if rc != 0:
                logger.warning(
                    "Cloud sync command exited with status %d: %s",
                    rc,
                    self._cloud_sync_cmd_active,
                )
            return rc
        except Exception as exc:
            logger.warning(
                "Error waiting for cloud sync command %r: %s",
                self._cloud_sync_cmd_active,
                exc,
            )
            return None
        finally:
            if proc.poll() is not None:
                self._cloud_sync_proc = None
                self._cloud_sync_cmd_active = None

    def _try_load_dataloader_state(
        self,
        loader: Any,
        saved_state: dict[str, Any],
        name: str,
    ) -> bool:
        if not hasattr(loader, "load_state_dict"):
            return False
        cur_seq_len = getattr(loader, "seq_len", None)
        cur_batch_size = getattr(loader, "batch_size", None)
        saved_seq_len = saved_state.get("seq_len")
        saved_batch_size = saved_state.get("batch_size")
        if (
            cur_seq_len is not None
            and saved_seq_len is not None
            and int(saved_seq_len) != int(cur_seq_len)
        ):
            logger.warning(
                "Skipping %s state on checkpoint resume: saved seq_len=%s != current seq_len=%s.",
                name,
                saved_seq_len,
                cur_seq_len,
            )
            return False
        if (
            cur_batch_size is not None
            and saved_batch_size is not None
            and int(saved_batch_size) != int(cur_batch_size)
        ):
            logger.warning(
                "Skipping %s state on checkpoint resume: saved batch_size=%s != current batch_size=%s.",
                name,
                saved_batch_size,
                cur_batch_size,
            )
            return False
        try:
            loader.load_state_dict(saved_state)
            return True
        except ValueError as exc:
            logger.warning(
                "Skipping %s state on checkpoint resume due to incompatible state: %s",
                name,
                exc,
            )
            return False

    def load_checkpoint(self, path: str | Path) -> dict[str, Any]:
        payload = torch.load(Path(path), map_location=self.device, weights_only=False)
        self.model.load_state_dict(payload["model"])
        self.optimizer.load_state_dict(payload["optimizer"])
        if payload.get("scheduler") is not None:
            self.scheduler.load_state_dict(payload["scheduler"])
        if payload.get("dataloader") is not None:
            self._try_load_dataloader_state(self.train_loader, payload["dataloader"], "dataloader")
        if self.anneal_loader is not None and payload.get("anneal_dataloader") is not None:
            self._try_load_dataloader_state(
                self.anneal_loader, payload["anneal_dataloader"], "anneal_dataloader"
            )
        self.step = int(payload.get("step", 0))
        self.tokens_seen = int(payload.get("tokens_seen", 0))
        self.best_val_loss = float(payload.get("best_val_loss", float("inf")))
        self._using_anneal_loader = bool(
            self.anneal_loader is not None and self.step >= self.anneal_start_step
        )
        if payload.get("rng_state") is not None:
            _restore_rng_state(payload["rng_state"])
        return payload

    def _log_metrics(self, record: dict[str, Any]) -> None:
        with self.metrics_path.open("a") as fh:
            fh.write(json.dumps(record, sort_keys=True) + "\n")

    def train(self) -> dict[str, Any]:
        """Run QAT pre-training loop under ``BudgetGuard`` until completion or budget limit."""
        self.model.train()
        stop_reason = "completed"
        train_start = time.monotonic()
        last_val_metrics: dict[str, float] = {}

        with self.budget_guard:
            try:
                while True:
                    check = self.budget_guard.check(self.step)
                    if check.should_stop:
                        stop_reason = check.reason or "budget_exhausted"
                        self.budget_guard.trigger_graceful_stop(stop_reason)
                        break

                    sched_state = self.scheduler.apply(self.optimizer, self.step)
                    set_qat = getattr(self.model, "set_qat_factor", None)
                    if callable(set_qat):
                        set_qat(sched_state.qat_factor)

                    using_anneal = self.anneal_loader is not None and self.step >= self.anneal_start_step
                    self._using_anneal_loader = using_anneal
                    active_loader = self.anneal_loader if using_anneal else self.train_loader
                    active_grad_accum = (
                        self.anneal_grad_accum_steps if using_anneal else self.config.grad_accum_steps
                    )

                    self.optimizer.zero_grad(set_to_none=True)
                    step_start = time.monotonic()
                    accum_loss_t: Tensor | None = None
                    accum_ce_t: Tensor | None = None
                    accum_kl_t: Tensor | None = None
                    accum_tokens = 0
                    sparsity_sum_t: Tensor | None = None
                    sparsity_floats: list[float] = []
                    sparsity_tensor_count = 0

                    for _micro in range(active_grad_accum):
                        input_ids, labels = next(active_loader)
                        input_ids = input_ids.to(self.device)
                        labels = labels.to(self.device)
                        if self.teacher_model is not None:
                            if self._supports_chunked_lm_head:
                                assert (
                                    self._student_lm_head is not None
                                    and self.config.lm_head_chunk_size is not None
                                )
                                with _autocast_ctx(self.device, self.config.mixed_precision):
                                    teacher_hidden, teacher_logits = self._forward_teacher(input_ids)
                                    out = self._call_model(
                                        input_ids, labels, return_hidden_states=True
                                    )
                                    student_hidden = _extract_hidden_states(out)
                                    aux_l1, sp = _extract_aux(out)
                                    primary_loss, ce_loss, kl_loss = compute_chunked_lm_head_loss(
                                        student_hidden,
                                        self._student_lm_head.weight,  # type: ignore[arg-type]
                                        labels,
                                        lm_head_bias=getattr(self._student_lm_head, "bias", None),
                                        chunk_size=self.config.lm_head_chunk_size,
                                        teacher_hidden_states=teacher_hidden,
                                        teacher_lm_head=self._teacher_lm_head,
                                        teacher_logits=teacher_logits,
                                        distill_alpha=self.config.distill_alpha,
                                        distill_temp=self.config.distill_temp,
                                        distill_topk=self.config.distill_topk,
                                    )
                                    total_loss = primary_loss
                                    if aux_l1 is not None and sched_state.l1_weight > 0.0:
                                        total_loss = total_loss + sched_state.l1_weight * aux_l1
                                    scaled_loss = total_loss / float(active_grad_accum)
                                scaled_loss.backward()
                            else:
                                with (
                                    torch.no_grad(),
                                    _autocast_ctx(self.device, self.config.mixed_precision),
                                ):
                                    teacher_out = self.teacher_model(input_ids)
                                teacher_logits = _extract_logits(teacher_out)
                                with _autocast_ctx(self.device, self.config.mixed_precision):
                                    out = self._call_model(input_ids, labels)
                                    student_logits = _extract_logits(out)
                                    aux_l1, sp = _extract_aux(out)
                                    primary_loss, ce_loss, kl_loss = compute_distillation_loss(
                                        student_logits,
                                        teacher_logits,
                                        labels,
                                        alpha=self.config.distill_alpha,
                                        temperature=self.config.distill_temp,
                                        topk=self.config.distill_topk,
                                    )
                                    total_loss = primary_loss
                                    if aux_l1 is not None and sched_state.l1_weight > 0.0:
                                        total_loss = total_loss + sched_state.l1_weight * aux_l1
                                    scaled_loss = total_loss / float(active_grad_accum)
                                scaled_loss.backward()

                            loss_det = primary_loss.detach()
                            ce_det = ce_loss.detach()
                            kl_det = kl_loss.detach()
                            accum_loss_t = loss_det if accum_loss_t is None else accum_loss_t + loss_det
                            accum_ce_t = ce_det if accum_ce_t is None else accum_ce_t + ce_det
                            accum_kl_t = kl_det if accum_kl_t is None else accum_kl_t + kl_det
                        else:
                            with _autocast_ctx(self.device, self.config.mixed_precision):
                                if self._supports_chunked_lm_head:
                                    assert (
                                        self._student_lm_head is not None
                                        and self.config.lm_head_chunk_size is not None
                                    )
                                    out = self._call_model(
                                        input_ids, labels, return_hidden_states=True
                                    )
                                    student_hidden = _extract_hidden_states(out)
                                    aux_l1, sp = _extract_aux(out)
                                    ce_loss, _, _ = compute_chunked_lm_head_loss(
                                        student_hidden,
                                        self._student_lm_head.weight,  # type: ignore[arg-type]
                                        labels,
                                        lm_head_bias=getattr(self._student_lm_head, "bias", None),
                                        chunk_size=self.config.lm_head_chunk_size,
                                    )
                                else:
                                    out = self._call_model(input_ids, labels)
                                    ce_loss, aux_l1, sp = _extract_loss_and_aux(out, labels)
                                total_loss = ce_loss
                                if aux_l1 is not None and sched_state.l1_weight > 0.0:
                                    total_loss = total_loss + sched_state.l1_weight * aux_l1
                                scaled_loss = total_loss / float(active_grad_accum)
                            scaled_loss.backward()

                            ce_det = ce_loss.detach()
                            accum_loss_t = ce_det if accum_loss_t is None else accum_loss_t + ce_det
                        accum_tokens += int(labels.numel())
                        if isinstance(sp, Tensor):
                            sparsity_sum_t = sp if sparsity_sum_t is None else sparsity_sum_t + sp
                            sparsity_tensor_count += 1
                        elif sp is not None:
                            sparsity_floats.append(float(sp))

                    if self.config.grad_clip_norm > 0.0:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip_norm)

                    self.optimizer.step()
                    if self._is_xla:
                        xla_sync()
                    self.step += 1
                    self.tokens_seen += accum_tokens

                    should_log = (
                        self.step == 1
                        or (self.config.log_interval > 0 and self.step % self.config.log_interval == 0)
                    )
                    if should_log:
                        accum_loss = (
                            float(accum_loss_t.item()) / float(active_grad_accum)
                            if accum_loss_t is not None
                            else 0.0
                        )
                        if sparsity_sum_t is not None and sparsity_tensor_count > 0:
                            last_sp: float | None = float(sparsity_sum_t.item()) / float(
                                sparsity_tensor_count
                            )
                        elif sparsity_floats:
                            last_sp = float(np.mean(sparsity_floats))
                        else:
                            last_sp = None
                        self.last_train_loss = accum_loss
                        self.last_sparsity = last_sp
                        self._pending_loss_t = None
                        self._pending_sparsity_t = None

                        step_dt = max(1e-9, time.monotonic() - step_start)
                        tok_per_sec = float(accum_tokens) / step_dt
                        vitals = self.vitals.snapshot(
                            step=self.step,
                            tokens_per_sec=tok_per_sec,
                            relu2_sparsity=self.last_sparsity,
                        )
                        rec: dict[str, Any] = {
                            "type": "train",
                            "step": self.step,
                            "phase": sched_state.phase,
                            "anneal_active": using_anneal,
                            "seq_len": int(
                                getattr(
                                    active_loader,
                                    "seq_len",
                                    self.anneal_seq_len if using_anneal else self.config.seq_len,
                                )
                            ),
                            "micro_batch_size": int(
                                getattr(
                                    active_loader,
                                    "batch_size",
                                    self.anneal_batch_size if using_anneal else self.config.batch_size,
                                )
                            ),
                            "grad_accum_steps": int(active_grad_accum),
                            "step_tokens": int(accum_tokens),
                            "lr_mult": sched_state.lr_mult,
                            "qat_factor": sched_state.qat_factor,
                            "l1_weight": sched_state.l1_weight,
                            "loss": accum_loss,
                            "tokens_seen": self.tokens_seen,
                            **vitals,
                        }
                        if accum_ce_t is not None and accum_kl_t is not None:
                            rec["ce_loss"] = float(accum_ce_t.item()) / float(active_grad_accum)
                            rec["kl_loss"] = float(accum_kl_t.item()) / float(active_grad_accum)
                        self._log_metrics(rec)
                    else:
                        self._pending_loss_t = accum_loss_t
                        self._pending_grad_accum = active_grad_accum
                        self._pending_sparsity_t = sparsity_sum_t
                        self._pending_sparsity_count = sparsity_tensor_count
                        self._pending_sparsity_floats = sparsity_floats

                    if self.val_loader is not None and self.step % self.config.eval_interval == 0:
                        val_metrics = self.evaluate()
                        last_val_metrics = val_metrics
                        val_loss = val_metrics["val_loss"]
                        if not math.isnan(val_loss) and val_loss < self.best_val_loss:
                            self.best_val_loss = val_loss
                            self.save_checkpoint("best", reason="new_best_val")
                        self._log_metrics({"type": "val", "step": self.step, **val_metrics})

                    if self.config.save_interval > 0 and self.step % self.config.save_interval == 0:
                        self.save_checkpoint(f"step_{self.step:06d}", reason="periodic")
            finally:
                pending_loss = getattr(self, "_pending_loss_t", None)
                if pending_loss is not None:
                    pending_ga = int(getattr(self, "_pending_grad_accum", self.config.grad_accum_steps))
                    self.last_train_loss = float(pending_loss.item()) / float(pending_ga)
                    self._pending_loss_t = None
                pending_sp = getattr(self, "_pending_sparsity_t", None)
                pending_cnt = int(getattr(self, "_pending_sparsity_count", 0))
                if pending_sp is not None and pending_cnt > 0:
                    self.last_sparsity = float(pending_sp.item()) / float(pending_cnt)
                    self._pending_sparsity_t = None
                self.wait_for_cloud_sync()
                self.vitals.close()

        elapsed = max(1e-9, time.monotonic() - train_start)
        if not last_val_metrics and self.val_loader is not None:
            last_val_metrics = self.evaluate()
            if not math.isnan(last_val_metrics["val_loss"]) and last_val_metrics["val_loss"] < self.best_val_loss:
                self.best_val_loss = last_val_metrics["val_loss"]

        return {
            "stop_reason": stop_reason,
            "steps_completed": self.step,
            "tokens_seen": self.tokens_seen,
            "elapsed_seconds": elapsed,
            "estimated_cu": self.budget_guard.estimated_cu(elapsed),
            "tokens_per_sec": float(self.tokens_seen) / elapsed,
            "train_loss": self.last_train_loss,
            "val_loss": last_val_metrics.get("val_loss", float("nan")),
            "val_ppl": last_val_metrics.get("val_ppl", float("nan")),
            "best_val_loss": self.best_val_loss,
            "mean_sparsity": self.last_sparsity,
        }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kerbal-train",
        description="Run Kerbal Muon+AdamW WSD QAT pre-training with BudgetGuard.",
    )
    parser.add_argument("--config", type=str, default=None, help="Path to YAML/JSON config.")
    parser.add_argument("--data-dir", type=str, required=True, help="Directory with shard manifest.json.")
    parser.add_argument("--output-dir", type=str, default="out/pretrain", help="Output directory.")
    parser.add_argument("--total-steps", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--max-minutes", type=float, default=None)
    parser.add_argument("--max-cu", type=float, default=None)
    parser.add_argument("--cu-per-hour", type=float, default=1.96)
    parser.add_argument("--colab-unassign-on-exit", action="store_true")
    parser.add_argument("--drive-sync-dir", type=str, default=None)
    parser.add_argument(
        "--cloud-sync-cmd",
        type=str,
        default=None,
        help="Optional shell command template run asynchronously after checkpoint saves. Supports {ckpt_path}, {tag}, {step}.",
    )
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint path to resume from.")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, cuda, xla, cpu.")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile on CUDA.")
    parser.add_argument(
        "--compile-teacher",
        action="store_true",
        help="Enable torch.compile on the frozen teacher backbone on CUDA.",
    )
    parser.add_argument(
        "--lm-head-chunk-size",
        type=int,
        default=None,
        help="Token chunk size for memory-efficient chunked LM-head CE/KL loss (0 disables chunking; default: 1024).",
    )
    parser.add_argument(
        "--grad-checkpointing",
        action="store_true",
        help="Enable per-block activation checkpointing to reduce VRAM/HBM usage.",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--anneal-manifest",
        type=str,
        default=None,
        help="Optional shard directory or manifest.json to swap to during WSD annealing/decay.",
    )
    parser.add_argument(
        "--anneal-start-step",
        type=int,
        default=None,
        help="Step to swap to --anneal-manifest (defaults to WSD decay_start = total_steps - decay_steps).",
    )
    parser.add_argument(
        "--anneal-seq-len",
        type=int,
        default=None,
        help="Optional sequence length for WSD annealing (auto-scales micro-batch size to preserve tokens/step).",
    )
    parser.add_argument(
        "--teacher-checkpoint",
        type=str,
        default=None,
        help="Path to local Kerbal .pt checkpoint for frozen BF16 online logit distillation.",
    )
    parser.add_argument(
        "--teacher-model",
        type=str,
        default=None,
        help="HuggingFace CausalLM model ID/path for frozen BF16 online logit distillation.",
    )
    parser.add_argument(
        "--distill-alpha",
        type=float,
        default=None,
        help="KL distillation weight alpha in [0, 1] (default: 0.5).",
    )
    parser.add_argument(
        "--distill-temp",
        type=float,
        default=None,
        help="Distillation softmax temperature T > 0 (default: 2.0).",
    )
    parser.add_argument(
        "--distill-topk",
        type=int,
        default=None,
        help="Optional top-K teacher logits for memory-efficient KL distillation.",
    )
    return parser


def _load_model_and_config(config_path: str | None) -> tuple[nn.Module, dict[str, Any], PretrainConfig]:
    try:
        from kerbal.config import load_config  # type: ignore[import-not-found]
        from kerbal.model.modeling_kerbal import KerbalForCausalLM  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "kerbal-train CLI requires kerbal.config and kerbal.model.modeling_kerbal "
            "to be installed/merged on PYTHONPATH."
        ) from exc
    if config_path is None:
        raise ValueError("--config is required when running kerbal train CLI.")
    model_cfg, train_cfg, _infer_cfg = load_config(config_path)
    model = KerbalForCausalLM(model_cfg)
    pre_cfg = PretrainConfig.from_train_config(train_cfg)
    model_cfg_dict = asdict(model_cfg) if hasattr(model_cfg, "__dataclass_fields__") else {}
    return model, model_cfg_dict, pre_cfg


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    model, model_cfg_dict, pre_cfg = _load_model_and_config(args.config)

    pre_cfg.output_dir = args.output_dir
    if args.total_steps is not None:
        pre_cfg.total_steps = args.total_steps
    if args.max_steps is not None:
        pre_cfg.max_steps = args.max_steps
    if args.max_minutes is not None:
        pre_cfg.max_minutes = args.max_minutes
    if args.max_cu is not None:
        pre_cfg.max_cu = args.max_cu
    pre_cfg.cu_per_hour = args.cu_per_hour
    pre_cfg.colab_unassign_on_exit = args.colab_unassign_on_exit
    pre_cfg.drive_sync_dir = args.drive_sync_dir
    if args.cloud_sync_cmd is not None:
        pre_cfg.cloud_sync_cmd = args.cloud_sync_cmd
    pre_cfg.device = args.device
    if args.compile:
        pre_cfg.compile_model = True
    if args.compile_teacher:
        pre_cfg.compile_teacher = True
    if args.lm_head_chunk_size is not None:
        pre_cfg.lm_head_chunk_size = (
            None if args.lm_head_chunk_size == 0 else args.lm_head_chunk_size
        )
    if args.grad_checkpointing:
        pre_cfg.grad_checkpointing = True
    pre_cfg.batch_size = args.batch_size
    pre_cfg.seq_len = args.seq_len
    pre_cfg.seed = args.seed
    if args.anneal_manifest is not None:
        pre_cfg.anneal_manifest = args.anneal_manifest
    if args.anneal_start_step is not None:
        pre_cfg.anneal_start_step = args.anneal_start_step
    if args.anneal_seq_len is not None:
        pre_cfg.anneal_seq_len = args.anneal_seq_len
    if args.teacher_checkpoint is not None:
        pre_cfg.teacher_checkpoint = args.teacher_checkpoint
    if args.teacher_model is not None:
        pre_cfg.teacher_model = args.teacher_model
    if args.distill_alpha is not None:
        pre_cfg.distill_alpha = args.distill_alpha
    if args.distill_temp is not None:
        pre_cfg.distill_temp = args.distill_temp
    if args.distill_topk is not None:
        pre_cfg.distill_topk = args.distill_topk

    train_loader = ShardDataLoader(
        args.data_dir,
        split="train",
        batch_size=pre_cfg.batch_size,
        seq_len=pre_cfg.seq_len,
        seed=pre_cfg.seed,
    )
    val_loader = None
    try:
        val_loader = ShardDataLoader(
            args.data_dir,
            split="val",
            batch_size=pre_cfg.batch_size,
            seq_len=pre_cfg.seq_len,
            shuffle=False,
            seed=pre_cfg.seed,
        )
    except ValueError:
        val_loader = None

    trainer = KerbalTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=pre_cfg,
        model_config_dict=model_cfg_dict,
    )
    if args.resume:
        trainer.load_checkpoint(args.resume)

    summary = trainer.train()
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
