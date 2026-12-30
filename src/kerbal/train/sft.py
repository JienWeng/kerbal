"""Supervised fine-tuning (SFT) trainer with strict assistant-only loss masking."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Mapping, Sequence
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
from kerbal.train.trainer import _atomic_torch_save, _autocast_ctx, resolve_device, set_global_seed
from kerbal.train.xla_utils import is_xla_device, state_dict_to_cpu, xla_sync

ROLE_PREFIXES: dict[str, str] = {
    "system": "<|system|>\n",
    "user": "<|user|>\n",
    "assistant": "<|assistant|>\n",
}
TURN_END_MARKER = "<|eos|>\n"
IGNORE_INDEX = -100
DEFAULT_HF_SFT_DATASET = "HuggingFaceTB/smol-smoltalk"


def normalize_messages(record: Mapping[str, Any]) -> list[dict[str, str]]:
    """Normalize SmolTalk, Tulu-3, ShareGPT, or prompt/response records to chat turns."""
    out: list[dict[str, str]] = []
    if "messages" in record and isinstance(record["messages"], Sequence):
        for msg in record["messages"]:
            if not isinstance(msg, Mapping):
                continue
            role = str(msg.get("role", "")).strip().lower()
            if role in ("human", "instruction"):
                role = "user"
            elif role in ("gpt", "bot", "model"):
                role = "assistant"
            if role not in ("system", "user", "assistant"):
                continue
            content = str(msg.get("content", ""))
            out.append({"role": role, "content": content})
        return out

    if "conversations" in record and isinstance(record["conversations"], Sequence):
        for msg in record["conversations"]:
            if not isinstance(msg, Mapping):
                continue
            raw_role = str(msg.get("from", msg.get("role", ""))).strip().lower()
            if raw_role in ("human", "user"):
                role = "user"
            elif raw_role in ("gpt", "assistant", "model"):
                role = "assistant"
            elif raw_role == "system":
                role = "system"
            else:
                continue
            content = str(msg.get("value", msg.get("content", "")))
            out.append({"role": role, "content": content})
        return out

    if "prompt" in record and "response" in record:
        if record.get("system"):
            out.append({"role": "system", "content": str(record["system"])})
        out.append({"role": "user", "content": str(record["prompt"])})
        out.append({"role": "assistant", "content": str(record["response"])})
        return out

    raise ValueError(f"Unsupported SFT record schema keys: {sorted(record.keys())}")


def format_chat_and_mask(
    messages: Sequence[Mapping[str, str]],
    tokenizer: Any,
    *,
    max_seq_len: int = 2048,
    append_end_token: bool = True,
) -> tuple[list[int], list[int]]:
    """Format chat turns and mask loss strictly to ``<|assistant|>`` reply tokens.

    System turns, user turns, and ``<|assistant|>\\n`` headers are masked to
    ``-100`` BEFORE applying the causal LM shift ``input_ids = tokens[:-1]``,
    ``labels = tokens[1:]``. Thus the final token of ``<|assistant|>\\n``
    predicts the first assistant reply token.
    """
    if max_seq_len <= 0:
        raise ValueError(f"max_seq_len must be positive, got {max_seq_len}")

    tokens: list[int] = []
    is_assistant: list[bool] = []

    bos_id = getattr(tokenizer, "bos_id", None)
    if bos_id is not None:
        tokens.append(int(bos_id))
        is_assistant.append(False)

    for msg in messages:
        role = str(msg["role"]).strip().lower()
        content = str(msg.get("content", ""))
        prefix = ROLE_PREFIXES.get(role)
        if prefix is None:
            continue

        prefix_ids = [int(t) for t in tokenizer.encode(prefix)]
        content_ids = [int(t) for t in tokenizer.encode(content)]
        end_ids = [int(t) for t in tokenizer.encode(TURN_END_MARKER)] if append_end_token else []

        if role == "assistant":
            tokens.extend(prefix_ids)
            is_assistant.extend([False] * len(prefix_ids))
            tokens.extend(content_ids)
            is_assistant.extend([True] * len(content_ids))
            if end_ids:
                tokens.extend(end_ids)
                is_assistant.extend([True] * len(end_ids))
        else:
            tokens.extend(prefix_ids)
            is_assistant.extend([False] * len(prefix_ids))
            tokens.extend(content_ids)
            is_assistant.extend([False] * len(content_ids))
            if end_ids:
                tokens.extend(end_ids)
                is_assistant.extend([False] * len(end_ids))

    limit = max_seq_len + 1
    if len(tokens) > limit:
        tokens = tokens[:limit]
        is_assistant = is_assistant[:limit]

    if len(tokens) < 2:
        raise ValueError("Formatted conversation produced fewer than 2 tokens.")

    input_ids = tokens[:-1]
    labels = [
        tok if mask else IGNORE_INDEX
        for tok, mask in zip(tokens[1:], is_assistant[1:])
    ]
    return input_ids, labels


def load_sft_records(
    source: str | Path,
    *,
    max_samples: int | None = None,
    split: str = "train",
    hf_name: str | None = None,
) -> list[list[dict[str, str]]]:
    """Load chat records from local ``.jsonl``, shortcut name, or Hugging Face dataset ID."""
    src_str = str(source)
    p = Path(src_str)
    records: list[list[dict[str, str]]] = []

    if p.is_file():
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                records.append(normalize_messages(obj))
                if max_samples is not None and len(records) >= max_samples:
                    break
        return records

    dataset_map: dict[str, tuple[str, str | None]] = {
        "smol-smoltalk": ("HuggingFaceTB/smol-smoltalk", None),
        "smoltalk": ("HuggingFaceTB/smoltalk", "all"),
        "tulu3": ("allenai/tulu-3-sft-mixture", None),
    }
    key = src_str.lower()
    if key in dataset_map:
        hf_path, default_name = dataset_map[key]
        resolved_name = hf_name if hf_name is not None else default_name
    elif "/" in src_str:
        hf_path = src_str
        resolved_name = hf_name
    else:
        raise FileNotFoundError(
            f"SFT source {source!r} is neither an existing file, an HF repo ID, nor one of "
            f"{sorted(dataset_map)}."
        )

    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            f"Loading SFT dataset {source!r} requires the 'datasets' package."
        ) from exc

    ds = load_dataset(hf_path, name=resolved_name, split=split, streaming=True)
    for row in ds:
        records.append(normalize_messages(row))
        if max_samples is not None and len(records) >= max_samples:
            break
    return records


class SFTDataset(Dataset[tuple[list[int], list[int]]]):
    """In-memory tokenized chat SFT dataset with assistant-only loss masking."""

    def __init__(
        self,
        conversations: Sequence[Sequence[Mapping[str, str]]],
        tokenizer: Any,
        *,
        max_seq_len: int = 2048,
    ) -> None:
        self.samples: list[tuple[list[int], list[int]]] = []
        for conv in conversations:
            input_ids, labels = format_chat_and_mask(conv, tokenizer, max_seq_len=max_seq_len)
            self.samples.append((input_ids, labels))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[list[int], list[int]]:
        return self.samples[idx]


def collate_sft_batch(
    batch: Sequence[tuple[Sequence[int], Sequence[int]]],
    *,
    pad_id: int = 0,
    max_seq_len: int | None = None,
    pad_to_max_len: bool = False,
) -> tuple[Tensor, Tensor]:
    """Pad variable-length SFT examples (`input_ids` with ``pad_id``, `labels` with ``-100``)."""
    if not batch:
        raise ValueError("Cannot collate an empty SFT batch.")
    if pad_to_max_len and max_seq_len is not None:
        target_len = int(max_seq_len)
    else:
        target_len = max(len(x) for x, _y in batch)
        if max_seq_len is not None:
            target_len = min(target_len, int(max_seq_len))

    bsz = len(batch)
    input_ids = torch.full((bsz, target_len), int(pad_id), dtype=torch.long)
    labels = torch.full((bsz, target_len), IGNORE_INDEX, dtype=torch.long)

    for i, (inp, lbl) in enumerate(batch):
        length = min(len(inp), target_len)
        input_ids[i, :length] = torch.tensor(inp[:length], dtype=torch.long)
        labels[i, :length] = torch.tensor(lbl[:length], dtype=torch.long)
    return input_ids, labels


@dataclass
class SFTConfig:
    """Configuration for Kerbal chat/code instruction SFT."""

    output_dir: str = "out/sft"
    total_steps: int = 200
    warmup_steps: int = 20
    decay_steps: int = 40
    min_lr_ratio: float = 0.0
    decay_type: str = "cosine"
    muon_lr: float = 5e-3
    adamw_lr: float = 1e-4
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


class SFTTrainer:
    """Assistant-masked SFT trainer sharing ``MuonAdamW``, ``WSDScheduler``, and ``BudgetGuard``."""

    def __init__(
        self,
        model: nn.Module,
        dataset: SFTDataset,
        config: SFTConfig,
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

        b_cfg = budget_config or BudgetConfig(
            max_steps=config.max_steps if config.max_steps is not None else config.total_steps,
            max_minutes=config.max_minutes,
            max_cu=config.max_cu,
            cu_per_hour=config.cu_per_hour,
            colab_unassign_on_exit=config.colab_unassign_on_exit,
            drive_sync_dir=config.drive_sync_dir,
        )
        guard_kwargs: dict[str, Any] = {
            "on_save_checkpoint": lambda reason: self.save_checkpoint(f"sft_stop_{self.step}", reason=reason),
        }
        if clock is not None:
            guard_kwargs["clock"] = clock
        self.budget_guard = BudgetGuard(b_cfg, **guard_kwargs)

    def _masked_loss(self, input_ids: Tensor, labels: Tensor) -> Tensor:
        try:
            out = self._forward_model(input_ids, labels=labels)
        except TypeError:
            out = self._forward_model(input_ids)

        if isinstance(out, dict):
            logits = out.get("logits")
            if logits is not None:
                return F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)).float(),
                    labels.reshape(-1),
                    ignore_index=IGNORE_INDEX,
                )
            loss = out.get("loss")
            if loss is not None:
                return loss
            raise ValueError("Model output dict must contain 'logits' or 'loss'.")
        return F.cross_entropy(
            out.reshape(-1, out.size(-1)).float(),
            labels.reshape(-1),
            ignore_index=IGNORE_INDEX,
        )

    def save_checkpoint(self, tag: str = "sft_latest", *, reason: str | None = None) -> Path:
        ckpt_dir = self.output_dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        model_state = self.model.state_dict()
        opt_state = self.optimizer.state_dict()
        if self._is_xla:
            xla_sync()
            model_state = state_dict_to_cpu(model_state)
            opt_state = state_dict_to_cpu(opt_state)
        payload = {
            "step": self.step,
            "stop_reason": reason,
            "model": model_state,
            "optimizer": opt_state,
            "scheduler": self.scheduler.state_dict(),
            "sft_config": asdict(self.config),
        }
        saved = _atomic_torch_save(payload, ckpt_dir / f"{tag}.pt")
        latest = _atomic_torch_save(payload, ckpt_dir / "latest.pt")
        if self.config.drive_sync_dir:
            sync_to_drive(latest, self.config.drive_sync_dir)
        return saved

    def train(self) -> dict[str, Any]:
        """Run assistant-masked SFT under ``BudgetGuard``."""
        eff_batch_size = min(self.config.batch_size, max(1, len(self.dataset)))
        loader = DataLoader(
            self.dataset,
            batch_size=eff_batch_size,
            shuffle=True,
            drop_last=self._is_xla and len(self.dataset) >= eff_batch_size,
            collate_fn=lambda b: collate_sft_batch(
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
                step_loss_t: Tensor | None = None
                for _ in range(self.config.grad_accum_steps):
                    try:
                        input_ids, labels = next(data_iter)
                    except StopIteration:
                        data_iter = iter(loader)
                        input_ids, labels = next(data_iter)

                    input_ids = input_ids.to(self.device)
                    labels = labels.to(self.device)
                    if not self._is_xla and not bool((labels != IGNORE_INDEX).any().item()):
                        continue
                    with _autocast_ctx(self.device, self.config.mixed_precision):
                        loss = self._masked_loss(input_ids, labels)
                        (loss / float(self.config.grad_accum_steps)).backward()
                    loss_det = loss.detach()
                    step_loss_t = loss_det if step_loss_t is None else step_loss_t + loss_det

                if self.config.grad_clip_norm > 0.0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip_norm)
                self.optimizer.step()
                if self._is_xla:
                    xla_sync()
                self.step += 1
                step_loss = (
                    float(step_loss_t.item()) / float(self.config.grad_accum_steps)
                    if step_loss_t is not None
                    else 0.0
                )
                self.loss_history.append(step_loss)

        elapsed = max(1e-9, time.monotonic() - start)
        final_loss = self.loss_history[-1] if self.loss_history else math.nan
        return {
            "stop_reason": stop_reason,
            "steps_completed": self.step,
            "final_loss": final_loss,
            "elapsed_seconds": elapsed,
            "estimated_cu": self.budget_guard.estimated_cu(elapsed),
        }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kerbal-sft",
        description="Run assistant-masked chat/code instruction SFT for Kerbal.",
    )
    parser.add_argument("--config", type=str, required=True, help="Model/train config path.")
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Local JSONL, shortcut ('smol-smoltalk', 'smoltalk', 'tulu3'), or HF dataset ID.",
    )
    parser.add_argument(
        "--hf-dataset",
        type=str,
        default=DEFAULT_HF_SFT_DATASET,
        help=f"Hugging Face SFT dataset repo ID used when --dataset is omitted (default: {DEFAULT_HF_SFT_DATASET}).",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        help="Dataset split for Hugging Face SFT datasets (default: train).",
    )
    parser.add_argument(
        "--hf-config",
        type=str,
        default=None,
        help="Optional Hugging Face dataset subset/config name.",
    )
    parser.add_argument("--checkpoint", type=str, default=None, help="Pretrained .pt checkpoint to load.")
    parser.add_argument("--tokenizer", type=str, default=None, help="Tokenizer path.")
    parser.add_argument("--output-dir", type=str, default="out/sft")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--total-steps", type=int, default=200)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--max-minutes", type=float, default=None)
    parser.add_argument("--max-cu", type=float, default=None)
    parser.add_argument("--cu-per-hour", type=float, default=1.96)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-seq-len", type=int, default=2048)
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
            "kerbal-sft CLI requires kerbal.config and kerbal.model.modeling_kerbal."
        ) from exc

    model_cfg, _train_cfg, _infer_cfg = load_config(args.config)
    model = KerbalForCausalLM(model_cfg)
    if args.checkpoint:
        payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(payload["model"] if isinstance(payload, dict) and "model" in payload else payload)

    tokenizer = load_tokenizer(args.tokenizer, vocab_size=int(getattr(model_cfg, "vocab_size", 32000)))
    source = args.dataset if args.dataset is not None else args.hf_dataset
    records = load_sft_records(
        source,
        max_samples=args.max_samples,
        split=args.split,
        hf_name=args.hf_config,
    )
    dataset = SFTDataset(records, tokenizer, max_seq_len=args.max_seq_len)
    sft_cfg = SFTConfig(
        output_dir=args.output_dir,
        total_steps=args.total_steps,
        batch_size=args.batch_size,
        max_seq_len=args.max_seq_len,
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
    trainer = SFTTrainer(model, dataset, sft_cfg, pad_id=int(getattr(tokenizer, "pad_id", 0)))
    summary = trainer.train()
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
