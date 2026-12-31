"""Reference-free SimPO (Simple Preference Optimization) trainer for Kerbal.

Implements the length-normalized, reference-free SimPO objective:

    L_SimPO = -log sigmoid(beta * (mean_logp(y_w | x) - mean_logp(y_l | x)) - gamma)
              + sft_weight * ce(y_w)

Because SimPO requires no frozen reference model, it incurs zero reference-model
VRAM overhead — ideal for 1.58-bit QAT alignment on single-GPU / Colab runtimes.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

from kerbal.data.prepare_shards import load_tokenizer
from kerbal.train.budget_guard import BudgetConfig, BudgetGuard, sync_to_drive
from kerbal.train.muon import MuonAdamW
from kerbal.train.scheduler import WSDScheduleConfig, WSDScheduler
from kerbal.train.sft import (
    IGNORE_INDEX,
    collate_sft_batch,
    format_chat_and_mask,
    normalize_messages,
)
from kerbal.train.trainer import _atomic_torch_save, _autocast_ctx, resolve_device, set_global_seed
from kerbal.train.xla_utils import is_xla_device, state_dict_to_cpu, xla_sync

DEFAULT_HF_PREF_DATASET = "HuggingFaceH4/ultrafeedback_binarized"


def _normalize_side(
    value: Any,
    *,
    prompt_messages: list[dict[str, str]],
) -> list[dict[str, str]]:
    """Normalize a chosen or rejected side into a list of role/content messages."""
    if isinstance(value, str):
        return [*prompt_messages, {"role": "assistant", "content": value}]
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        msgs = normalize_messages({"messages": value})
        if prompt_messages and (not msgs or msgs[0]["role"] == "assistant"):
            return [*prompt_messages, *msgs]
        return msgs
    raise ValueError(f"Unsupported preference response type: {type(value).__name__}")


def normalize_preference_record(
    record: Mapping[str, Any],
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Normalize a preference record into ``(chosen_messages, rejected_messages)``.

    Supports:
    - ``{"prompt": str | list[dict], "chosen": str | list[dict], "rejected": str | list[dict]}``
    - ``{"question": str, "chosen": str, "rejected": str}`` (e.g. Orca-DPO-Pairs)
    - ``{"chosen": list[dict], "rejected": list[dict]}`` (e.g. UltraFeedback / HelpSteer2)
    """
    if "chosen" not in record or "rejected" not in record:
        raise ValueError(
            f"Preference record must contain 'chosen' and 'rejected', got {sorted(record.keys())}"
        )

    prompt_messages: list[dict[str, str]] = []
    if record.get("system"):
        prompt_messages.append({"role": "system", "content": str(record["system"])})

    raw_prompt = record.get("prompt", record.get("question"))
    if raw_prompt is not None:
        if isinstance(raw_prompt, str):
            prompt_messages.append({"role": "user", "content": raw_prompt})
        elif isinstance(raw_prompt, Sequence) and not isinstance(raw_prompt, (str, bytes)):
            prompt_messages.extend(normalize_messages({"messages": raw_prompt}))
        else:
            raise ValueError(f"Unsupported preference prompt type: {type(raw_prompt).__name__}")

    chosen = _normalize_side(record["chosen"], prompt_messages=prompt_messages)
    rejected = _normalize_side(record["rejected"], prompt_messages=prompt_messages)
    return chosen, rejected


def iter_preference_records(
    source: str | Path,
    *,
    max_samples: int | None = None,
    split: str | None = None,
    hf_name: str | None = None,
) -> Iterator[tuple[list[dict[str, str]], list[dict[str, str]]]]:
    """Lazily stream preference pairs from local ``.jsonl``, shortcut, or HF dataset ID."""
    src_str = str(source)
    p = Path(src_str)
    yielded = 0

    if p.is_file():
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                yield normalize_preference_record(json.loads(line))
                yielded += 1
                if max_samples is not None and yielded >= max_samples:
                    return
        return

    dataset_map: dict[str, tuple[str, str | None, str]] = {
        "ultrafeedback": ("HuggingFaceH4/ultrafeedback_binarized", None, "train_prefs"),
        "orca-dpo": ("Intel/orca_dpo_pairs", None, "train"),
        "helpsteer2": ("nvidia/HelpSteer2", None, "train"),
    }
    key = src_str.lower()
    if key in dataset_map:
        hf_path, default_name, default_split = dataset_map[key]
        resolved_name = hf_name if hf_name is not None else default_name
        resolved_split = split if split is not None else default_split
    elif "/" in src_str:
        hf_path = src_str
        resolved_name = hf_name
        resolved_split = split if split is not None else "train"
    else:
        raise FileNotFoundError(
            f"Preference source {source!r} is neither an existing file, an HF repo ID, nor one of "
            f"{sorted(dataset_map)}."
        )

    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            f"Loading preference dataset {source!r} requires the 'datasets' package."
        ) from exc

    ds = load_dataset(hf_path, name=resolved_name, split=resolved_split, streaming=True)
    for row in ds:
        yield normalize_preference_record(row)
        yielded += 1
        if max_samples is not None and yielded >= max_samples:
            return


def load_preference_records(
    source: str | Path,
    *,
    max_samples: int | None = None,
    split: str | None = None,
    hf_name: str | None = None,
) -> list[tuple[list[dict[str, str]], list[dict[str, str]]]]:
    """Load preference pairs from local ``.jsonl``, shortcut, or HF dataset ID."""
    return list(
        iter_preference_records(source, max_samples=max_samples, split=split, hf_name=hf_name)
    )


class PreferenceDataset(Dataset[tuple[list[int], list[int], list[int], list[int]]]):
    """Tokenized preference dataset with strict assistant-only label masking."""

    def __init__(
        self,
        pairs: Sequence[tuple[Sequence[Mapping[str, str]], Sequence[Mapping[str, str]]]],
        tokenizer: Any,
        *,
        max_seq_len: int = 2048,
    ) -> None:
        self.samples: list[tuple[list[int], list[int], list[int], list[int]]] = []
        for chosen_msgs, rejected_msgs in pairs:
            c_in, c_lbl = format_chat_and_mask(chosen_msgs, tokenizer, max_seq_len=max_seq_len)
            r_in, r_lbl = format_chat_and_mask(rejected_msgs, tokenizer, max_seq_len=max_seq_len)
            self.samples.append((c_in, c_lbl, r_in, r_lbl))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[list[int], list[int], list[int], list[int]]:
        return self.samples[idx]


def collate_preference_batch(
    batch: Sequence[tuple[Sequence[int], Sequence[int], Sequence[int], Sequence[int]]],
    *,
    pad_id: int = 0,
    max_seq_len: int | None = None,
    pad_to_max_len: bool = False,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Pad chosen and rejected preference pairs into aligned batch tensors."""
    if not batch:
        raise ValueError("Cannot collate an empty preference batch.")
    chosen_pairs = [(c_in, c_lbl) for c_in, c_lbl, _r_in, _r_lbl in batch]
    rejected_pairs = [(r_in, r_lbl) for _c_in, _c_lbl, r_in, r_lbl in batch]
    chosen_input_ids, chosen_labels = collate_sft_batch(
        chosen_pairs,
        pad_id=pad_id,
        max_seq_len=max_seq_len,
        pad_to_max_len=pad_to_max_len,
    )
    rejected_input_ids, rejected_labels = collate_sft_batch(
        rejected_pairs,
        pad_id=pad_id,
        max_seq_len=max_seq_len,
        pad_to_max_len=pad_to_max_len,
    )
    return chosen_input_ids, chosen_labels, rejected_input_ids, rejected_labels


def sequence_mean_logp(
    logits: Tensor,
    labels: Tensor,
    *,
    ignore_index: int = IGNORE_INDEX,
) -> Tensor:
    """Compute length-normalized average log-probability over active (non-masked) tokens.

    Args:
        logits: Model logits of shape ``[B, T, V]``.
        labels: Target token IDs of shape ``[B, T]`` with prompt/pad positions set to ``-100``.
        ignore_index: Label value to ignore (default: ``-100``).

    Returns:
        Tensor of shape ``[B]`` containing ``mean_logp(y | x)`` for each sequence.
    """
    log_probs = F.log_softmax(logits.float(), dim=-1)
    mask = labels != ignore_index
    safe_labels = labels.clamp(min=0)
    token_logp = log_probs.gather(dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)
    token_logp = token_logp * mask.to(token_logp.dtype)
    lengths = mask.sum(dim=-1).clamp(min=1).to(token_logp.dtype)
    return token_logp.sum(dim=-1) / lengths


def compute_simpo_loss(
    chosen_logits: Tensor,
    chosen_labels: Tensor,
    rejected_logits: Tensor,
    rejected_labels: Tensor,
    *,
    beta: float = 2.0,
    gamma: float = 1.0,
    sft_weight: float = 0.0,
    ignore_index: int = IGNORE_INDEX,
) -> dict[str, Tensor]:
    """Compute reference-free SimPO loss and preference diagnostics.

    Formula:
        ``simpo_loss = -log sigmoid(beta * (mean_logp(y_w | x) - mean_logp(y_l | x)) - gamma)``
        ``total_loss = simpo_loss + sft_weight * ce(y_w)``
    """
    chosen_mean_logp = sequence_mean_logp(chosen_logits, chosen_labels, ignore_index=ignore_index)
    rejected_mean_logp = sequence_mean_logp(
        rejected_logits, rejected_labels, ignore_index=ignore_index
    )
    margin = chosen_mean_logp - rejected_mean_logp
    scaled_margin = float(beta) * margin - float(gamma)
    simpo_loss = (-F.logsigmoid(scaled_margin)).mean()
    sft_loss = (-chosen_mean_logp).mean()
    loss = simpo_loss + float(sft_weight) * sft_loss if sft_weight > 0.0 else simpo_loss
    reward_accuracy = (chosen_mean_logp > rejected_mean_logp).float().mean()
    return {
        "loss": loss,
        "simpo_loss": simpo_loss.detach(),
        "sft_loss": sft_loss.detach(),
        "chosen_mean_logp": chosen_mean_logp.detach().mean(),
        "rejected_mean_logp": rejected_mean_logp.detach().mean(),
        "margin": margin.detach().mean(),
        "reward_accuracy": reward_accuracy.detach(),
    }


@dataclass
class SimPOConfig:
    """Configuration for lightweight reference-free SimPO alignment."""

    output_dir: str = "out/simpo"
    beta: float = 2.0
    gamma: float = 1.0
    sft_weight: float = 0.0
    total_steps: int = 200
    warmup_steps: int = 20
    decay_steps: int = 40
    min_lr_ratio: float = 0.0
    decay_type: str = "cosine"
    muon_lr: float = 2e-3
    adamw_lr: float = 5e-5
    muon_momentum: float = 0.95
    muon_weight_decay: float = 0.01
    adamw_weight_decay: float = 0.01
    batch_size: int = 4
    max_seq_len: int = 2048
    grad_accum_steps: int = 1
    grad_clip_norm: float = 1.0
    mixed_precision: str = "bf16"
    device: str = "auto"
    compile_model: bool = False
    grad_checkpointing: bool = False
    seed: int = 42
    max_steps: int | None = None
    max_minutes: float | None = None
    max_cu: float | None = None
    cu_per_hour: float = 1.96
    colab_unassign_on_exit: bool = False
    drive_sync_dir: str | None = None


class SimPOTrainer:
    """Reference-free SimPO trainer with ``MuonAdamW``, WSD schedule, and ``BudgetGuard``."""

    def __init__(
        self,
        model: nn.Module,
        dataset: PreferenceDataset,
        config: SimPOConfig,
        *,
        pad_id: int = 0,
        optimizer: MuonAdamW | None = None,
        scheduler: WSDScheduler | None = None,
        budget_config: BudgetConfig | None = None,
        clock: Any | None = None,
    ) -> None:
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
            self._forward_model: nn.Module = torch.compile(self.model)  # type: ignore[assignment]
        else:
            self._forward_model = self.model

        self.dataset = dataset
        self.pad_id = int(pad_id)
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.optimizer = optimizer or MuonAdamW.from_model(
            self.model,
            muon_lr=config.muon_lr,
            adamw_lr=config.adamw_lr,
            muon_momentum=config.muon_momentum,
            muon_weight_decay=config.muon_weight_decay,
            adamw_weight_decay=config.adamw_weight_decay,
        )
        self.scheduler = scheduler or WSDScheduler(
            WSDScheduleConfig(
                total_steps=config.total_steps,
                warmup_steps=config.warmup_steps,
                decay_steps=config.decay_steps,
                min_lr_ratio=config.min_lr_ratio,
                decay_type="cosine" if config.decay_type not in ("cosine", "linear") else config.decay_type,  # type: ignore[arg-type]
                qat_warmup_steps=0,
                l1_target_weight=0.0,
            )
        )
        self.step = 0
        self.loss_history: list[float] = []
        self.margin_history: list[float] = []
        self.accuracy_history: list[float] = []

        b_cfg = budget_config or BudgetConfig(
            max_steps=config.max_steps if config.max_steps is not None else config.total_steps,
            max_minutes=config.max_minutes,
            max_cu=config.max_cu,
            cu_per_hour=config.cu_per_hour,
            colab_unassign_on_exit=config.colab_unassign_on_exit,
            drive_sync_dir=config.drive_sync_dir,
        )
        guard_kwargs: dict[str, Any] = {
            "on_save_checkpoint": lambda reason: self.save_checkpoint(
                f"simpo_stop_{self.step}", reason=reason
            ),
        }
        if clock is not None:
            guard_kwargs["clock"] = clock
        self.budget_guard = BudgetGuard(b_cfg, **guard_kwargs)

    def _forward_logits(self, input_ids: Tensor) -> Tensor:
        out = self._forward_model(input_ids)
        if isinstance(out, dict):
            logits = out.get("logits")
            if logits is None:
                raise ValueError("Model output dict must contain 'logits' for SimPO.")
            return logits
        return out

    def save_checkpoint(self, tag: str = "simpo_latest", *, reason: str | None = None) -> Path:
        ckpt_dir = self.output_dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        if self._is_xla:
            xla_sync()
        model_state = state_dict_to_cpu(self.model.state_dict())
        opt_state = state_dict_to_cpu(self.optimizer.state_dict())
        payload = {
            "step": self.step,
            "stop_reason": reason,
            "model": model_state,
            "optimizer": opt_state,
            "scheduler": self.scheduler.state_dict(),
            "simpo_config": asdict(self.config),
        }
        saved = _atomic_torch_save(payload, ckpt_dir / f"{tag}.pt")
        latest = _atomic_torch_save(payload, ckpt_dir / "latest.pt")
        if self.config.drive_sync_dir:
            sync_to_drive(latest, self.config.drive_sync_dir)
        return saved

    def load_checkpoint(self, path: str | Path) -> dict[str, Any]:
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        if isinstance(payload, dict) and "model" in payload:
            self.model.load_state_dict(payload["model"])
            if "optimizer" in payload:
                self.optimizer.load_state_dict(payload["optimizer"])
            if "scheduler" in payload and hasattr(self.scheduler, "load_state_dict"):
                self.scheduler.load_state_dict(payload["scheduler"])
            self.step = int(payload.get("step", 0))
            return payload
        self.model.load_state_dict(payload)
        return {"step": self.step}

    def train(self) -> dict[str, Any]:
        """Run reference-free SimPO alignment under ``BudgetGuard``."""
        eff_batch_size = min(self.config.batch_size, max(1, len(self.dataset)))
        loader = DataLoader(
            self.dataset,
            batch_size=eff_batch_size,
            shuffle=True,
            drop_last=self._is_xla and len(self.dataset) >= eff_batch_size,
            collate_fn=lambda b: collate_preference_batch(
                b,
                pad_id=self.pad_id,
                max_seq_len=self.config.max_seq_len,
                pad_to_max_len=self._is_xla,
            ),
        )
        data_iter = iter(loader)

        self.model.train()
        start = time.monotonic()
        stop_reason = "completed"
        with self.budget_guard:
            while True:
                chk = self.budget_guard.check(self.step)
                if chk.should_stop:
                    stop_reason = chk.reason or "budget_exhausted"
                    self.budget_guard.trigger_graceful_stop(stop_reason)
                    break

                self.scheduler.apply(self.optimizer, self.step)
                self.optimizer.zero_grad(set_to_none=True)
                step_loss_acc = 0.0
                step_margin_acc = 0.0
                step_acc_acc = 0.0
                micro_steps = 0

                for _ in range(self.config.grad_accum_steps):
                    try:
                        c_in, c_lbl, r_in, r_lbl = next(data_iter)
                    except StopIteration:
                        data_iter = iter(loader)
                        c_in, c_lbl, r_in, r_lbl = next(data_iter)

                    c_in = c_in.to(self.device)
                    c_lbl = c_lbl.to(self.device)
                    r_in = r_in.to(self.device)
                    r_lbl = r_lbl.to(self.device)

                    with _autocast_ctx(self.device, self.config.mixed_precision):
                        chosen_logits = self._forward_logits(c_in)
                        rejected_logits = self._forward_logits(r_in)
                        metrics = compute_simpo_loss(
                            chosen_logits,
                            c_lbl,
                            rejected_logits,
                            r_lbl,
                            beta=self.config.beta,
                            gamma=self.config.gamma,
                            sft_weight=self.config.sft_weight,
                        )
                        (metrics["loss"] / float(self.config.grad_accum_steps)).backward()

                    step_loss_acc += float(metrics["loss"].detach().item())
                    step_margin_acc += float(metrics["margin"].item())
                    step_acc_acc += float(metrics["reward_accuracy"].item())
                    micro_steps += 1

                if self.config.grad_clip_norm > 0.0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.config.grad_clip_norm
                    )
                self.optimizer.step()
                if self._is_xla:
                    xla_sync()
                self.step += 1

                denom = float(max(1, micro_steps))
                self.loss_history.append(step_loss_acc / denom)
                self.margin_history.append(step_margin_acc / denom)
                self.accuracy_history.append(step_acc_acc / denom)

        elapsed = max(1e-9, time.monotonic() - start)
        return {
            "stop_reason": stop_reason,
            "steps_completed": self.step,
            "final_loss": self.loss_history[-1] if self.loss_history else math.nan,
            "final_margin": self.margin_history[-1] if self.margin_history else math.nan,
            "final_reward_accuracy": (
                self.accuracy_history[-1] if self.accuracy_history else math.nan
            ),
            "elapsed_seconds": elapsed,
            "estimated_cu": self.budget_guard.estimated_cu(elapsed),
        }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kerbal-simpo",
        description="Run lightweight reference-free SimPO preference alignment for Kerbal.",
    )
    parser.add_argument("--config", type=str, required=True, help="Model/train config path.")
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Local JSONL, shortcut ('ultrafeedback', 'orca-dpo', 'helpsteer2'), or HF dataset ID.",
    )
    parser.add_argument(
        "--hf-dataset",
        type=str,
        default=DEFAULT_HF_PREF_DATASET,
        help=f"HF preference dataset ID used when --dataset is omitted (default: {DEFAULT_HF_PREF_DATASET}).",
    )
    parser.add_argument("--split", type=str, default=None, help="Dataset split override.")
    parser.add_argument("--hf-config", type=str, default=None, help="Optional HF dataset subset.")
    parser.add_argument("--checkpoint", type=str, default=None, help="SFT/pretrained .pt checkpoint.")
    parser.add_argument("--tokenizer", type=str, default=None, help="Tokenizer path.")
    parser.add_argument("--output-dir", type=str, default="out/simpo")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--beta", type=float, default=2.0, help="SimPO inverse temperature beta.")
    parser.add_argument("--gamma", type=float, default=1.0, help="SimPO target reward margin gamma.")
    parser.add_argument(
        "--sft-weight",
        type=float,
        default=0.0,
        help="Optional SFT NLL regularization weight on chosen responses.",
    )
    parser.add_argument("--total-steps", type=int, default=200)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--max-minutes", type=float, default=None)
    parser.add_argument("--max-cu", type=float, default=None)
    parser.add_argument("--cu-per-hour", type=float, default=1.96)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--muon-lr", type=float, default=2e-3)
    parser.add_argument("--adamw-lr", type=float, default=5e-5)
    parser.add_argument("--colab-unassign-on-exit", action="store_true")
    parser.add_argument("--drive-sync-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, cuda, xla, cpu.")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile on CUDA.")
    parser.add_argument(
        "--grad-checkpointing",
        action="store_true",
        help="Enable per-block activation checkpointing to reduce VRAM/HBM usage.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        from kerbal.config import load_config  # type: ignore[import-not-found]
        from kerbal.model.modeling_kerbal import KerbalForCausalLM  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "kerbal-simpo CLI requires kerbal.config and kerbal.model.modeling_kerbal."
        ) from exc

    model_cfg, _train_cfg, _infer_cfg = load_config(args.config)
    model = KerbalForCausalLM(model_cfg)
    if args.checkpoint:
        payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(
            payload["model"] if isinstance(payload, dict) and "model" in payload else payload
        )

    tokenizer = load_tokenizer(args.tokenizer, vocab_size=int(getattr(model_cfg, "vocab_size", 32000)))
    source = args.dataset if args.dataset is not None else args.hf_dataset
    pairs = load_preference_records(
        source,
        max_samples=args.max_samples,
        split=args.split,
        hf_name=args.hf_config,
    )
    dataset = PreferenceDataset(pairs, tokenizer, max_seq_len=args.max_seq_len)
    simpo_cfg = SimPOConfig(
        output_dir=args.output_dir,
        beta=args.beta,
        gamma=args.gamma,
        sft_weight=args.sft_weight,
        total_steps=args.total_steps,
        batch_size=args.batch_size,
        max_seq_len=args.max_seq_len,
        grad_accum_steps=args.grad_accum_steps,
        muon_lr=args.muon_lr,
        adamw_lr=args.adamw_lr,
        max_steps=args.max_steps,
        max_minutes=args.max_minutes,
        max_cu=args.max_cu,
        cu_per_hour=args.cu_per_hour,
        colab_unassign_on_exit=args.colab_unassign_on_exit,
        drive_sync_dir=args.drive_sync_dir,
        device=args.device,
        compile_model=args.compile,
        grad_checkpointing=args.grad_checkpointing,
        seed=args.seed,
    )
    trainer = SimPOTrainer(model, dataset, simpo_cfg, pad_id=int(getattr(tokenizer, "pad_id", 0)))
    summary = trainer.train()
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
